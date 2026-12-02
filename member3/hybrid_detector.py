"""
Adaptive Hybrid FDIA detector.

Combines three evidence sources:

1. Physical consistency (Member 1): a Physical Consistency Score (PCS) that
   measures how far the received voltages are from the calibrated reference
   operating point, ``PCS = sqrt(mean(z^2))``, with the alarm threshold set
   at a high quantile of PCS on normal calibration data.
2. Cryptographic verification (Member 2): per-bus fingerprint mismatches.
   A mismatch means the data changed after the trusted sensor fingerprinted
   it.
3. Information-theoretic risk (Member 2): the Information Leakage Risk Score
   (ILRS, 0-100). When fingerprints leak more about telemetry, an attacker
   learns more, so the detector lowers its PCS threshold (more sensitive).

Decision logic (documented so it can be defended in a report)
-------------------------------------------------------------
    leakage_factor      = clip(effective ILRS / 100, 0, 1)
    vigilance           = EWMA of recent attack decisions (0-1)
    effective_threshold = base_threshold
                          * (1 - leak_alpha * leakage_factor)
                          * (1 - vigilance_alpha * vigilance)

    pcs_risk    = clip(PCS / effective_threshold, 0, 2) / 2      # 0.5 at threshold
    crypto_risk = 0 (no mismatch) | 0.9 (one bus) | 1.0 (two or more buses)
    risk        = max(pcs_risk, crypto_risk)
    risk        = 1.0 when both sources fire (corroboration)

    attack predicted when risk >= 0.5, i.e. any fingerprint mismatch or
    PCS above the effective threshold.

    level: NORMAL < 0.45 <= WARNING < 0.5 <= ALERT < 0.95 <= CRITICAL

Known limit: a stealthy bias injected at a compromised sensor (valid
fingerprint) that stays below the PCS threshold is not detectable by this
design.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List, Optional, Sequence

import numpy as np


@dataclass
class DetectorConfig:
    quantile: float = 0.99          # calibration quantile for the PCS threshold
    z_localise: float = 3.0         # |z| above this marks a bus as suspicious
    leak_alpha: float = 0.25        # max threshold reduction from leakage
    vigilance_alpha: float = 0.10   # max threshold reduction from recent alerts
    vigilance_ewma: float = 0.10    # EWMA smoothing of the alert history
    warning_risk: float = 0.45
    attack_risk: float = 0.50
    critical_risk: float = 0.95


@dataclass
class DetectionResult:
    pcs: float
    base_threshold: float
    effective_threshold: float
    z_scores: List[float]
    crypto_available: bool
    crypto_mismatch: List[bool]
    pcs_risk: float
    crypto_risk: float
    risk: float
    level: str
    predicted_attack: bool
    suspicious: List[int]            # bus *indices* (0-based)
    localisation: str                # "crypto" | "physics" | "low-confidence" | "none"
    leakage_factor: float
    vigilance: float
    reasons: List[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


class PhysicalReference:
    """Per-bus voltage reference learned from normal telemetry."""

    def __init__(self):
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None

    def fit(self, voltages: np.ndarray) -> "PhysicalReference":
        voltages = np.asarray(voltages, dtype=float)
        if voltages.ndim != 2 or voltages.shape[0] < 10:
            raise ValueError("need a 2-D array with at least 10 normal snapshots")
        self.mean = voltages.mean(axis=0)
        self.std = np.maximum(voltages.std(axis=0, ddof=1), 1e-6)
        return self

    def z(self, voltage: np.ndarray) -> np.ndarray:
        return (np.asarray(voltage, dtype=float) - self.mean) / self.std

    def pcs(self, voltage: np.ndarray) -> float:
        return float(np.sqrt(np.mean(self.z(voltage) ** 2)))


class HybridDetector:
    def __init__(self, config: Optional[DetectorConfig] = None):
        self.config = config or DetectorConfig()
        self.reference = PhysicalReference()
        self.base_threshold: Optional[float] = None
        self.vigilance = 0.0

    # ------------------------------------------------------------------ #
    @property
    def calibrated(self) -> bool:
        return self.base_threshold is not None

    def calibrate(self, normal_voltages: np.ndarray) -> float:
        """
        Fit the reference on 60 % of the normal snapshots and set the PCS
        threshold from the held-out 40 %, so the threshold is not tuned on
        the same data that defined the reference.
        """
        normal_voltages = np.asarray(normal_voltages, dtype=float)
        if normal_voltages.shape[0] < 50:
            raise ValueError("need at least 50 normal snapshots to calibrate")

        split = int(0.6 * normal_voltages.shape[0])
        self.reference.fit(normal_voltages[:split])
        held_out = np.array([self.reference.pcs(v) for v in normal_voltages[split:]])
        self.base_threshold = float(np.quantile(held_out, self.config.quantile))
        self.vigilance = 0.0
        return self.base_threshold

    def reset_state(self):
        self.vigilance = 0.0

    # ------------------------------------------------------------------ #
    def pcs_only(self, voltage: np.ndarray) -> bool:
        """Static PCS detector (no adaptation) for comparison."""
        self._require_ready()
        return self.reference.pcs(voltage) > self.base_threshold

    def residual_only(self, voltage: np.ndarray, threshold: float = 3.0) -> bool:
        """Traditional residual test: any bus beyond ``threshold`` sigma."""
        self._require_ready()
        return bool(np.any(np.abs(self.reference.z(voltage)) > threshold))

    # ------------------------------------------------------------------ #
    def assess(
        self,
        voltage: Sequence[float],
        crypto_mismatch: Optional[Sequence[bool]] = None,
        ilrs: float = 0.0,
        update_state: bool = True,
    ) -> DetectionResult:
        self._require_ready()
        cfg = self.config

        voltage = np.asarray(voltage, dtype=float)
        n = len(self.reference.mean)
        if voltage.shape != (n,):
            raise ValueError(f"expected {n} bus voltages, got shape {voltage.shape}")
        if not np.all(np.isfinite(voltage)):
            raise ValueError("voltages must be finite numbers")

        # --- physical evidence -----------------------------------------
        z = self.reference.z(voltage)
        pcs = float(np.sqrt(np.mean(z ** 2)))

        leakage_factor = float(np.clip((ilrs or 0.0) / 100.0, 0.0, 1.0))
        threshold = (
            self.base_threshold
            * (1.0 - cfg.leak_alpha * leakage_factor)
            * (1.0 - cfg.vigilance_alpha * self.vigilance)
        )
        pcs_risk = float(np.clip(pcs / threshold, 0.0, 2.0) / 2.0)
        pcs_fires = pcs > threshold

        # --- cryptographic evidence ------------------------------------
        crypto_available = crypto_mismatch is not None
        mismatch = [bool(x) for x in crypto_mismatch] if crypto_available else [False] * n
        if crypto_available and len(mismatch) != n:
            raise ValueError("crypto_mismatch must have one entry per bus")
        n_bad = sum(mismatch)
        crypto_risk = 0.0 if n_bad == 0 else (0.9 if n_bad == 1 else 1.0)

        # --- fusion ----------------------------------------------------
        risk = max(pcs_risk, crypto_risk)
        if n_bad > 0 and pcs_fires:
            risk = 1.0  # two independent sources agree

        predicted = risk >= cfg.attack_risk
        if risk >= cfg.critical_risk:
            level = "CRITICAL"
        elif risk >= cfg.attack_risk:
            level = "ALERT"
        elif risk >= cfg.warning_risk:
            level = "WARNING"
        else:
            level = "NORMAL"

        # --- localisation ----------------------------------------------
        suspicious: List[int] = []
        localisation = "none"
        if predicted:
            crypto_idx = [i for i, m in enumerate(mismatch) if m]
            physics_idx = [i for i in range(n) if abs(z[i]) > cfg.z_localise]
            suspicious = sorted(set(crypto_idx) | set(physics_idx))
            if crypto_idx:
                localisation = "crypto"
            elif physics_idx:
                localisation = "physics"
            else:  # PCS fired without one clearly bad bus: flag the worst one
                suspicious = [int(np.argmax(np.abs(z)))]
                localisation = "low-confidence"

        # --- explanation -----------------------------------------------
        reasons: List[str] = []
        if n_bad:
            reasons.append(f"{n_bad} bus fingerprint(s) failed verification")
        if pcs_fires:
            reasons.append(
                f"PCS {pcs:.2f} above adaptive threshold {threshold:.2f}"
            )
        if not crypto_available:
            reasons.append("no fingerprints supplied: physics-only mode")
        if leakage_factor > 0:
            reasons.append(f"leakage risk lowered threshold by {cfg.leak_alpha * leakage_factor:.1%}")

        if update_state:
            a = cfg.vigilance_ewma
            self.vigilance = (1 - a) * self.vigilance + a * float(predicted)

        return DetectionResult(
            pcs=pcs,
            base_threshold=float(self.base_threshold),
            effective_threshold=float(threshold),
            z_scores=[float(x) for x in z],
            crypto_available=crypto_available,
            crypto_mismatch=mismatch,
            pcs_risk=pcs_risk,
            crypto_risk=crypto_risk,
            risk=float(risk),
            level=level,
            predicted_attack=bool(predicted),
            suspicious=suspicious,
            localisation=localisation,
            leakage_factor=leakage_factor,
            vigilance=float(self.vigilance),
            reasons=reasons,
        )

    # ------------------------------------------------------------------ #
    def _require_ready(self):
        if not self.calibrated:
            raise RuntimeError("detector is not calibrated; call calibrate() first")
