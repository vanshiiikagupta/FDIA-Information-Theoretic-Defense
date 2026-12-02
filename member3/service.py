"""
Orchestration layer: owns the calibrated detector, simulator, mitigator and
history. The FastAPI app in main.py is a thin wrapper around this class, so
all behaviour can be tested without a web server.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Deque, Dict, List, Optional

import numpy as np

from .crypto_adapter import Fingerprinter
from .evaluation import build_detector, measure_leakage, run_evaluation, verify_snapshot
from .mitigation import Mitigator
from .simulation import (
    ATTACK_TYPES,
    BRANCHES,
    BUS_IDS,
    CHANNELS,
    REFERENCE_P,
    REFERENCE_Q,
    REFERENCE_VOLTAGE,
    TelemetrySimulator,
)

LEAKAGE_REFRESH_STEPS = 50


class HybridSystem:
    def __init__(self, seed: int = 7, attack_probability: float = 0.3,
                 fingerprinter: Optional[Fingerprinter] = None):
        self.seed = seed
        self.fingerprinter = fingerprinter or Fingerprinter()
        self.attack_probability = attack_probability
        self._lock = threading.Lock()
        self._eval_cache: Dict[tuple, Dict] = {}
        self.reset()

    # ------------------------------------------------------------------ #
    def reset(self):
        self.detector = build_detector(seed=self.seed + 100)
        self.mitigator = Mitigator(BUS_IDS, self.detector.reference.mean)
        self.simulator = TelemetrySimulator(
            seed=self.seed,
            fingerprinter=self.fingerprinter,
            attack_probability=self.attack_probability,
        )
        self.history: Deque[Dict] = deque(maxlen=500)
        self.counter = 0
        self.live = {name: {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
                     for name in ("baseline_residual", "pcs_only", "crypto_only", "hybrid")}
        self.leakage = measure_leakage(self.fingerprinter, seed=self.seed + 200)
        self.ilrs = self.leakage["effective_ilrs"] if self.leakage else 0.0

    # ------------------------------------------------------------------ #
    @staticmethod
    def topology() -> Dict:
        return {
            "buses": [
                {"bus_id": b, "reference_voltage": float(REFERENCE_VOLTAGE[i]),
                 "reference_p": float(REFERENCE_P[i]), "reference_q": float(REFERENCE_Q[i])}
                for i, b in enumerate(BUS_IDS)
            ],
            "branches": [{"from": a, "to": b} for a, b in BRANCHES],
            "note": "IEEE 14-bus topology; reference values are approximate base-case figures.",
        }

    def config(self) -> Dict:
        return {
            "crypto_backend": self.fingerprinter.backend,
            "leakage_available": self.fingerprinter.leakage_available,
            "attack_probability": self.attack_probability,
            "attack_types": list(ATTACK_TYPES),
            "channels": list(CHANNELS),
            "pcs_base_threshold": self.detector.base_threshold,
            "ilrs": self.ilrs,
            "steps_processed": self.counter,
        }

    # ------------------------------------------------------------------ #
    def _record_live(self, name: str, predicted: bool, label: int):
        if label:
            key = "tp" if predicted else "fn"
        else:
            key = "fp" if predicted else "tn"
        self.live[name][key] += 1

    def live_metrics(self) -> Dict:
        out = {}
        for name, c in self.live.items():
            tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            far = fp / (fp + tn) if fp + tn else 0.0
            out[name] = {**c, "precision": precision, "recall": recall,
                         "f1_score": f1, "false_alarm_rate": far}
        return out

    # ------------------------------------------------------------------ #
    def step(self, force_attack: Optional[bool] = None, attack_type: Optional[str] = None,
             channel: Optional[str] = None) -> Dict:
        """Generate the next snapshot and run the full hybrid pipeline on it."""
        if attack_type is not None and attack_type not in ATTACK_TYPES:
            raise ValueError(f"attack_type must be one of {ATTACK_TYPES}")
        if channel is not None and channel not in CHANNELS:
            raise ValueError(f"channel must be one of {CHANNELS}")

        with self._lock:
            t0 = time.perf_counter()
            snap = self.simulator.generate(
                self.counter, attack=force_attack, attack_type=attack_type, channel=channel
            )
            v = snap.received_voltage
            mismatch = verify_snapshot(snap, self.fingerprinter)

            pcs_only = self.detector.pcs_only(v)
            residual = self.detector.residual_only(v)
            crypto_only = any(mismatch)

            result = self.detector.assess(v, mismatch, ilrs=self.ilrs)
            outcome = self.mitigator.mitigate(v, result)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            for name, pred in (("baseline_residual", residual), ("pcs_only", pcs_only),
                               ("crypto_only", crypto_only), ("hybrid", result.predicted_attack)):
                self._record_live(name, pred, snap.label)

            buses = []
            for i, b in enumerate(BUS_IDS):
                buses.append({
                    "bus_id": b,
                    "received_voltage": float(v[i]),
                    "cleaned_voltage": outcome.cleaned_voltage[i],
                    "reference_voltage": float(self.detector.reference.mean[i]),
                    "z_score": result.z_scores[i],
                    "active_power": float(snap.active_power[i]),
                    "reactive_power": float(snap.reactive_power[i]),
                    "crypto_ok": not mismatch[i],
                    "suspicious": i in result.suspicious,
                    "isolated": b in outcome.isolated_buses,
                })

            payload = {
                "sample_id": snap.sample_id,
                "timestamp": time.time(),
                "buses": buses,
                "detection": {
                    "pcs": result.pcs,
                    "base_threshold": result.base_threshold,
                    "effective_threshold": result.effective_threshold,
                    "pcs_risk": result.pcs_risk,
                    "crypto_risk": result.crypto_risk,
                    "risk": result.risk,
                    "level": result.level,
                    "predicted_attack": result.predicted_attack,
                    "localisation": result.localisation,
                    "reasons": result.reasons,
                    "leakage_factor": result.leakage_factor,
                    "vigilance": result.vigilance,
                    "crypto_mismatch_count": int(sum(mismatch)),
                },
                "mitigation": outcome.to_dict(),
                "baselines": {"baseline_residual": residual, "pcs_only": pcs_only,
                              "crypto_only": crypto_only},
                "ground_truth": {  # available because this is a simulation
                    "label": snap.label,
                    "attack_type": snap.attack_type,
                    "channel": snap.channel,
                    "attacked_buses": snap.attacked_buses,
                },
                "processing_ms": elapsed_ms,
            }

            self.history.append({
                "sample_id": snap.sample_id,
                "timestamp": payload["timestamp"],
                "pcs": result.pcs,
                "effective_threshold": result.effective_threshold,
                "risk": result.risk,
                "level": result.level,
                "predicted_attack": result.predicted_attack,
                "label": snap.label,
                "action": outcome.action,
                "crypto_mismatch_count": payload["detection"]["crypto_mismatch_count"],
                "attack_type": snap.attack_type,
                "channel": snap.channel,
            })
            self.counter += 1

            if self.leakage and self.counter % LEAKAGE_REFRESH_STEPS == 0:
                refreshed = measure_leakage(self.fingerprinter, seed=self.seed + 200 + self.counter, n_snapshots=100)
                if refreshed:
                    self.leakage = refreshed
                    self.ilrs = refreshed["effective_ilrs"]

            return payload

    # ------------------------------------------------------------------ #
    def analyze(self, measurements: List[Dict], fingerprints: Optional[Dict[str, Dict]] = None) -> Dict:
        """
        Analyse an externally supplied snapshot.

        ``measurements``: one record per bus with bus_id, voltage,
        active_power, reactive_power. ``fingerprints`` (optional): trusted
        fingerprints keyed by bus_id as issued by the sensor gateway. Without
        them the system runs in physics-only mode.
        """
        by_bus = {}
        for m in measurements:
            b = int(m["bus_id"])
            if b in by_bus:
                raise ValueError(f"duplicate bus_id {b}")
            by_bus[b] = m
        missing = [b for b in BUS_IDS if b not in by_bus]
        extra = [b for b in by_bus if b not in BUS_IDS]
        if missing or extra:
            raise ValueError(f"need exactly buses {BUS_IDS[0]}-{BUS_IDS[-1]} "
                             f"(missing: {missing}, unexpected: {extra})")

        voltage = np.array([float(by_bus[b]["voltage"]) for b in BUS_IDS])
        if not np.all(np.isfinite(voltage)):
            raise ValueError("voltages must be finite")

        mismatch = None
        if fingerprints:
            from .simulation import make_record
            mismatch = []
            for b in BUS_IDS:
                m = by_bus[b]
                fp = fingerprints.get(str(b)) or fingerprints.get(b)
                rec = make_record(b, m["voltage"], m.get("active_power", 0.0), m.get("reactive_power", 0.0))
                mismatch.append(True if fp is None else not self.fingerprinter.verify(rec, fp))

        with self._lock:
            result = self.detector.assess(voltage, mismatch, ilrs=self.ilrs, update_state=False)
            outcome = self.mitigator.mitigate(voltage, result)

        return {"detection": result.to_dict(), "mitigation": outcome.to_dict(),
                "bus_ids": BUS_IDS}

    # ------------------------------------------------------------------ #
    def get_history(self, limit: int = 100) -> List[Dict]:
        limit = max(1, min(limit, 500))
        return list(self.history)[-limit:]

    def get_leakage(self) -> Dict:
        if not self.leakage:
            return {"available": False,
                    "reason": "Member 2 leakage module not found; hybrid detector runs without ILRS."}
        return {"available": True, "current_ilrs": self.ilrs, **self.leakage}

    def get_evaluation(self, n_scenarios: int = 600) -> Dict:
        key = (n_scenarios, round(self.ilrs, 4))
        if key not in self._eval_cache:
            self._eval_cache[key] = run_evaluation(
                n_scenarios=n_scenarios, seed=2024,
                fingerprinter=self.fingerprinter, ilrs=self.ilrs,
            )
        return self._eval_cache[key]
