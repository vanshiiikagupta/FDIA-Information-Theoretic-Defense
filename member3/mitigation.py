"""
Risk-based mitigation: isolate suspicious measurements and fall back safely.

Actions
-------
ACCEPT                 Snapshot trusted; values pass through unchanged.
MONITOR                Elevated but below the attack threshold; values pass
                       through, operator is informed.
ISOLATE_AND_SUBSTITUTE Suspicious buses are removed and replaced with their
                       last-known-good (LKG) value; other buses pass through.
SAFE_FALLBACK          Too many buses are suspicious (or the evidence is too
                       broad) to trust any of the snapshot: every bus is
                       replaced with its LKG value and the operator is asked
                       to verify manually.

Last-known-good values are an exponentially weighted average of measurements
that were accepted. Limitation: an undetected stealthy attack can slowly
pull the LKG values, so substituted values are only as good as past
detections.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field
from typing import List, Sequence

import numpy as np

from .hybrid_detector import DetectionResult


@dataclass
class MitigationOutcome:
    action: str
    isolated_buses: List[int]
    cleaned_voltage: List[float]
    operator_review: bool
    message: str
    fallback_source: str = "none"

    def to_dict(self):
        return asdict(self)


class Mitigator:
    def __init__(
        self,
        bus_ids: Sequence[int],
        initial_voltage: Sequence[float],
        ema: float = 0.3,
        safe_mode_fraction: float = 0.25,
    ):
        if not 0 < ema <= 1:
            raise ValueError("ema must be in (0, 1]")
        self.bus_ids = list(bus_ids)
        self.last_known_good = np.asarray(initial_voltage, dtype=float).copy()
        self.ema = ema
        self.safe_mode_fraction = safe_mode_fraction

    def _learn(self, voltage: np.ndarray, mask: np.ndarray):
        """Update LKG from the buses where ``mask`` is True."""
        blended = (1 - self.ema) * self.last_known_good + self.ema * voltage
        self.last_known_good = np.where(mask, blended, self.last_known_good)

    def mitigate(self, voltage: Sequence[float], result: DetectionResult) -> MitigationOutcome:
        voltage = np.asarray(voltage, dtype=float)
        n = len(self.bus_ids)

        if not result.predicted_attack:
            self._learn(voltage, np.ones(n, dtype=bool))
            if result.level == "WARNING":
                return MitigationOutcome(
                    "MONITOR", [], voltage.tolist(), False,
                    "Readings are slightly unusual; continuing with extra monitoring.",
                )
            return MitigationOutcome(
                "ACCEPT", [], voltage.tolist(), False, "Telemetry accepted.",
            )

        suspicious = list(result.suspicious)
        limit = max(2, math.ceil(self.safe_mode_fraction * n))

        if len(suspicious) >= limit:
            cleaned = self.last_known_good.copy()
            return MitigationOutcome(
                "SAFE_FALLBACK",
                [self.bus_ids[i] for i in range(n)],
                cleaned.tolist(),
                True,
                f"{len(suspicious)} of {n} buses suspicious: using last-known-good "
                "values for all buses; manual verification required.",
                fallback_source="last_known_good",
            )

        cleaned = voltage.copy()
        for i in suspicious:
            cleaned[i] = self.last_known_good[i]

        trusted = np.ones(n, dtype=bool)
        trusted[suspicious] = False
        self._learn(voltage, trusted)

        isolated = [self.bus_ids[i] for i in suspicious]
        review = result.level == "CRITICAL" or result.localisation == "low-confidence"
        return MitigationOutcome(
            "ISOLATE_AND_SUBSTITUTE",
            isolated,
            cleaned.tolist(),
            review,
            f"Isolated bus {', '.join(map(str, isolated))}; substituted last-known-good value"
            + ("s" if len(isolated) > 1 else "") + ".",
            fallback_source="last_known_good",
        )
