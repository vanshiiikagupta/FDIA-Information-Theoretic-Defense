"""
Comparative evaluation of four detectors on a balanced, labelled benchmark:

    baseline_residual   any bus beyond 3 sigma (traditional residual test)
    pcs_only            static Physical Consistency Score (Member 1 idea)
    crypto_only         any fingerprint mismatch (Member 2)
    hybrid              adaptive hybrid (this module's detector)

Metrics: accuracy, precision, recall, F1, false-alarm rate (FP / (FP + TN))
and mean execution time per snapshot. Detectors that use fingerprints include
verification time. Also reports recall by attack type and channel, and how
much the mitigation step reduces voltage error.

All data are synthetic (see simulation.py); results do not establish
real-world performance.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from .crypto_adapter import Fingerprinter
from .hybrid_detector import HybridDetector
from .mitigation import Mitigator
from .simulation import (
    ATTACK_TYPES,
    BUS_IDS,
    CHANNELS,
    TelemetrySimulator,
    Snapshot,
    make_record,
)


# ---------------------------------------------------------------------- #
# Shared helpers (also used by the service layer)
# ---------------------------------------------------------------------- #
def verify_snapshot(snapshot: Snapshot, fingerprinter: Fingerprinter) -> List[bool]:
    """Per-bus mismatch flags (True = fingerprint failed)."""
    return [
        not fingerprinter.verify(rec, fp)
        for rec, fp in zip(snapshot.records(), snapshot.fingerprints)
    ]


def build_detector(seed: int = 11, n_calibration: int = 600) -> HybridDetector:
    """Calibrate a detector on normal-only telemetry from its own seed."""
    sim = TelemetrySimulator(seed=seed)
    normal = np.array(
        [sim.generate(i, attack=False, with_fingerprints=False).received_voltage
         for i in range(n_calibration)]
    )
    detector = HybridDetector()
    detector.calibrate(normal)
    return detector


def measure_leakage(
    fingerprinter: Fingerprinter, seed: int = 21, n_snapshots: int = 100
) -> Optional[Dict]:
    """
    Run Member 2's leakage analysis on normal telemetry.

    Member 2's mutual-information estimate is a plug-in estimate over a
    20 x 64 contingency table. With finite samples it is positively biased
    even when the variables are independent (expected bias is about
    (Kx-1)(Ky-1) / (2 N ln 2) bits), so the raw ILRS overstates leakage.
    This function reports the raw ILRS, that noise floor, and
    ``effective_ilrs`` = max(0, raw - floor), which is what the adaptive
    detector uses. Per-sensor metrics from Member 2 are returned unchanged.

    Returns ``None`` if Member 2's code is unavailable.
    """
    if not fingerprinter.leakage_available:
        return None

    sim = TelemetrySimulator(seed=seed)
    rows = []
    for i in range(n_snapshots):
        snap = sim.generate(i, attack=False, with_fingerprints=False)
        for rec in snap.records():
            rows.append(rec)
    df = pd.DataFrame(rows, columns=["bus_id", "voltage", "active_power", "reactive_power"])

    per_sensor = fingerprinter.analyze_leakage(df)

    n = len(df)
    # Alphabet sizes match Member 2's SENSOR_BINS=20 and HASH_BUCKETS=64.
    floor_bits = (20 - 1) * (64 - 1) / (2.0 * n * np.log(2))
    theoretical = min(m["theoretical_bound"] for m in per_sensor.values())
    floor_ilrs = float(100.0 * floor_bits / theoretical) if theoretical > 0 else 0.0
    raw_ilrs = max(m["ilrs"] for m in per_sensor.values())

    return {
        "records_analyzed": n,
        "per_sensor": per_sensor,
        "raw_ilrs": raw_ilrs,
        "noise_floor_ilrs": floor_ilrs,
        "effective_ilrs": max(0.0, raw_ilrs - floor_ilrs),
        "all_bounds_valid": all(m["bound_valid"] for m in per_sensor.values()),
    }


def _metrics(y: np.ndarray, p: np.ndarray, times_ms: List[float]) -> Dict:
    tp = int(np.sum((y == 1) & (p == 1)))
    tn = int(np.sum((y == 0) & (p == 0)))
    fp = int(np.sum((y == 0) & (p == 1)))
    fn = int(np.sum((y == 1) & (p == 0)))

    def ratio(a, b):
        return float(a / b) if b else 0.0

    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    return {
        "accuracy": ratio(tp + tn, len(y)),
        "precision": precision,
        "recall": recall,
        "f1_score": ratio(2 * precision * recall, precision + recall),
        "false_alarm_rate": ratio(fp, fp + tn),
        "mean_time_ms": float(np.mean(times_ms)),
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


# ---------------------------------------------------------------------- #
def run_evaluation(
    n_scenarios: int = 600,
    seed: int = 2024,
    fingerprinter: Optional[Fingerprinter] = None,
    ilrs: float = 0.0,
) -> Dict:
    """Run the benchmark. ``n_scenarios`` is split 50/50 normal/attacked."""
    if n_scenarios < 20 or n_scenarios > 5000:
        raise ValueError("n_scenarios must be between 20 and 5000")

    fingerprinter = fingerprinter or Fingerprinter()
    detector = build_detector(seed=seed + 1)
    detector.reset_state()
    mitigator = Mitigator(BUS_IDS, detector.reference.mean)

    sim = TelemetrySimulator(seed=seed, fingerprinter=fingerprinter)
    labels = np.array([1] * (n_scenarios // 2) + [0] * (n_scenarios - n_scenarios // 2))
    np.random.default_rng(seed).shuffle(labels)

    names = ["baseline_residual", "pcs_only", "crypto_only", "hybrid"]
    preds = {n: [] for n in names}
    times = {n: [] for n in names}
    rmse_before: List[float] = []
    rmse_after: List[float] = []
    actions: Dict[str, int] = {}
    snapshots: List[Snapshot] = []

    def timed(name: str, fn: Callable[[], bool]):
        t0 = time.perf_counter()
        out = fn()
        times[name].append((time.perf_counter() - t0) * 1000.0)
        preds[name].append(int(out))

    for i, label in enumerate(labels):
        snap = sim.generate(i, attack=bool(label))
        snapshots.append(snap)
        v = snap.received_voltage

        timed("baseline_residual", lambda: detector.residual_only(v))
        timed("pcs_only", lambda: detector.pcs_only(v))
        timed("crypto_only", lambda: any(verify_snapshot(snap, fingerprinter)))

        result_holder = {}

        def hybrid():
            mism = verify_snapshot(snap, fingerprinter)
            res = detector.assess(v, mism, ilrs=ilrs)
            result_holder["r"] = res
            return res.predicted_attack

        timed("hybrid", hybrid)

        res = result_holder["r"]
        outcome = mitigator.mitigate(v, res)
        actions[outcome.action] = actions.get(outcome.action, 0) + 1
        if label == 1 and res.predicted_attack:
            truth = snap.true_voltage
            rmse_before.append(float(np.sqrt(np.mean((v - truth) ** 2))))
            rmse_after.append(
                float(np.sqrt(np.mean((np.array(outcome.cleaned_voltage) - truth) ** 2)))
            )

    y = labels.astype(int)
    detectors = {n: _metrics(y, np.array(preds[n]), times[n]) for n in names}

    # Recall by attack type and by channel
    def recall_for(name: str, select: Callable[[Snapshot], bool]) -> Optional[Dict]:
        idx = [i for i, s in enumerate(snapshots) if s.label == 1 and select(s)]
        if not idx:
            return None
        hit = sum(preds[name][i] for i in idx)
        return {"detected": int(hit), "total": len(idx), "recall": hit / len(idx)}

    by_type = {t: {n: recall_for(n, lambda s, t=t: s.attack_type == t) for n in names}
               for t in ATTACK_TYPES}
    by_channel = {c: {n: recall_for(n, lambda s, c=c: s.channel == c) for n in names}
                  for c in CHANNELS}
    by_type_channel = {
        f"{t}/{c}": {n: recall_for(n, lambda s, t=t, c=c: s.attack_type == t and s.channel == c)
                     for n in names}
        for t in ATTACK_TYPES for c in CHANNELS
    }

    mitigation = {
        "attacks_mitigated": len(rmse_before),
        "mean_rmse_before": float(np.mean(rmse_before)) if rmse_before else None,
        "mean_rmse_after": float(np.mean(rmse_after)) if rmse_after else None,
        "actions": actions,
    }
    if rmse_before:
        mitigation["rmse_reduction_pct"] = float(
            100.0 * (1 - np.mean(rmse_after) / np.mean(rmse_before))
        )

    return {
        "config": {
            "n_scenarios": n_scenarios,
            "attacked": int(y.sum()),
            "normal": int(len(y) - y.sum()),
            "seed": seed,
            "ilrs_used": ilrs,
            "pcs_base_threshold": detector.base_threshold,
            "crypto_backend": fingerprinter.backend,
            "data": "synthetic",
        },
        "detectors": detectors,
        "recall_by_attack_type": by_type,
        "recall_by_channel": by_channel,
        "recall_by_type_and_channel": by_type_channel,
        "mitigation": mitigation,
    }
