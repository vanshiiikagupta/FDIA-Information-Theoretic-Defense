"""
Telemetry and attack simulator used by the integration layer.

It models an IEEE 14-bus system at the measurement level (same idea as
Member 1: a fixed reference operating point plus Gaussian sensor noise) and
adds the part Member 3 needs for a hybrid defence: a *trusted fingerprint*
generated at the sensor, and two attack channels.

Attack channels
---------------
in_transit          Data are altered after the sensor fingerprinted them, so
                    the cryptographic check fails.
compromised_sensor  The sensor itself reports false values and fingerprints
                    them, so the cryptographic check passes and only the
                    physical consistency check can notice.

Limitations: voltages are a fixed operating point plus noise (no load
variation or power-flow re-solve), and power values are approximate IEEE
14-bus base-case net injections.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

BUS_IDS: List[int] = list(range(1, 15))

# Approximate IEEE 14-bus base-case voltage magnitudes (p.u.)
REFERENCE_VOLTAGE = np.array(
    [1.060, 1.045, 1.010, 1.018, 1.020, 1.070, 1.062,
     1.090, 1.056, 1.051, 1.057, 1.055, 1.050, 1.036]
)
# Approximate net injections: generation minus load (MW / MVAr)
REFERENCE_P = np.array(
    [232.4, 18.3, -94.2, -47.8, -7.6, -11.2, 0.0,
     0.0, -29.5, -9.0, -3.5, -6.1, -13.5, -14.9]
)
REFERENCE_Q = np.array(
    [-16.9, 29.7, 4.4, 3.9, -1.6, 4.7, 0.0,
     17.4, -16.6, -5.8, -1.8, -1.6, -5.8, -5.0]
)

VOLTAGE_NOISE = 0.01   # same sensor noise as Member 1
P_NOISE = 0.5
Q_NOISE = 0.3

BRANCHES = [
    (1, 2), (1, 5), (2, 3), (2, 4), (2, 5), (3, 4), (4, 5),
    (4, 7), (4, 9), (5, 6), (6, 11), (6, 12), (6, 13),
    (7, 8), (7, 9), (9, 10), (9, 14), (10, 11), (12, 13), (13, 14),
]

ATTACK_TYPES = ("random_spike", "stealth_bias", "multi_bus")
CHANNELS = ("in_transit", "compromised_sensor")

DEFAULT_TYPE_MIX = {"random_spike": 0.4, "stealth_bias": 0.3, "multi_bus": 0.3}
DEFAULT_CHANNEL_MIX = {"in_transit": 0.6, "compromised_sensor": 0.4}


def make_record(bus_id: int, voltage: float, p: float, q: float) -> Dict[str, float]:
    """Canonical telemetry record (same fields Member 2 fingerprints)."""
    return {
        "bus_id": int(bus_id),
        "voltage": round(float(voltage), 6),
        "active_power": round(float(p), 4),
        "reactive_power": round(float(q), 4),
    }


@dataclass
class Snapshot:
    sample_id: int
    true_voltage: np.ndarray
    received_voltage: np.ndarray
    active_power: np.ndarray
    reactive_power: np.ndarray
    label: int = 0
    attack_type: Optional[str] = None
    channel: Optional[str] = None
    attacked_buses: List[int] = field(default_factory=list)
    deltas: Dict[int, float] = field(default_factory=dict)
    fingerprints: Optional[List[dict]] = None

    def records(self) -> List[Dict[str, float]]:
        """Records exactly as the control centre received them."""
        return [
            make_record(b, v, p, q)
            for b, v, p, q in zip(
                BUS_IDS, self.received_voltage, self.active_power, self.reactive_power
            )
        ]


class TelemetrySimulator:
    def __init__(
        self,
        seed: int = 7,
        fingerprinter=None,
        attack_probability: float = 0.3,
        type_mix: Optional[Dict[str, float]] = None,
        channel_mix: Optional[Dict[str, float]] = None,
    ):
        if not 0.0 <= attack_probability <= 1.0:
            raise ValueError("attack_probability must be between 0 and 1")
        self.rng = np.random.default_rng(seed)
        self.fingerprinter = fingerprinter
        self.attack_probability = attack_probability
        self.type_mix = type_mix or DEFAULT_TYPE_MIX
        self.channel_mix = channel_mix or DEFAULT_CHANNEL_MIX

    # ------------------------------------------------------------------ #
    def _choose(self, mix: Dict[str, float]) -> str:
        names = list(mix)
        probs = np.array([mix[n] for n in names], dtype=float)
        return str(self.rng.choice(names, p=probs / probs.sum()))

    def _attack_vector(self, attack_type: str, n_buses: int):
        sign = self.rng.choice([-1.0, 1.0])
        if attack_type == "random_spike":      # Member 1 style, one bus
            count, lo, hi = 1, 0.03, 0.08
        elif attack_type == "stealth_bias":    # small, hard to see
            count, lo, hi = int(self.rng.integers(1, 3)), 0.015, 0.025
        elif attack_type == "multi_bus":       # coordinated, several buses
            count, lo, hi = int(self.rng.integers(3, 6)), 0.02, 0.05
        else:
            raise ValueError(f"unknown attack_type: {attack_type}")

        idx = self.rng.choice(n_buses, size=count, replace=False)
        deltas = sign * self.rng.uniform(lo, hi, size=count)
        return [int(i) for i in idx], deltas

    # ------------------------------------------------------------------ #
    def generate(
        self,
        sample_id: int,
        attack: Optional[bool] = None,
        attack_type: Optional[str] = None,
        channel: Optional[str] = None,
        with_fingerprints: bool = True,
    ) -> Snapshot:
        n = len(BUS_IDS)
        v_meas = REFERENCE_VOLTAGE + self.rng.normal(0, VOLTAGE_NOISE, n)
        p_meas = REFERENCE_P + self.rng.normal(0, P_NOISE, n)
        q_meas = REFERENCE_Q + self.rng.normal(0, Q_NOISE, n)

        if attack is None:
            attack = bool(self.rng.random() < self.attack_probability)

        snap = Snapshot(
            sample_id=sample_id,
            true_voltage=REFERENCE_VOLTAGE.copy(),
            received_voltage=v_meas.copy(),
            active_power=p_meas,
            reactive_power=q_meas,
        )

        sensor_voltage = v_meas.copy()   # what the sensor reports
        received = v_meas.copy()         # what the control centre receives

        if attack:
            attack_type = attack_type or self._choose(self.type_mix)
            channel = channel or self._choose(self.channel_mix)
            if channel not in CHANNELS:
                raise ValueError(f"unknown channel: {channel}")
            idx, deltas = self._attack_vector(attack_type, n)

            for i, d in zip(idx, deltas):
                received[i] += d
                if channel == "compromised_sensor":
                    sensor_voltage[i] += d   # sensor itself lies

            snap.label = 1
            snap.attack_type = attack_type
            snap.channel = channel
            snap.attacked_buses = [BUS_IDS[i] for i in idx]
            snap.deltas = {BUS_IDS[i]: float(d) for i, d in zip(idx, deltas)}

        snap.received_voltage = received

        if with_fingerprints and self.fingerprinter is not None:
            snap.fingerprints = [
                self.fingerprinter.fingerprint(make_record(b, v, p, q))
                for b, v, p, q in zip(BUS_IDS, sensor_voltage, p_meas, q_meas)
            ]
        return snap
