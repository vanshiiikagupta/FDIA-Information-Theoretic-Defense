"""
Bridge between Member 3 (integration) and Member 2 (cryptography).

Member 2's modules use bare imports (``from universal_hash import ...``), so
the ``member2`` folder is placed on ``sys.path`` only while importing them.

If Member 2's code cannot be found, a small stdlib-only fallback keeps the
system running (HMAC-SHA256 fingerprints, no leakage analysis) and
``Fingerprinter.backend`` reports ``"fallback"`` so the dashboard can say so.
"""

from __future__ import annotations

import hashlib
import hmac
import importlib
import json
import os
import secrets
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


def _member2_dir() -> Path:
    override = os.environ.get("FDIA_MEMBER2_DIR")
    return Path(override) if override else REPO_ROOT / "member2"


def _import_member2(directory: Path):
    """Import Member 2 modules; return (hash_verification, leakage_bound) or None."""
    if not (directory / "hash_verification.py").exists():
        return None

    sys.path.insert(0, str(directory))
    try:
        hash_verification = importlib.import_module("hash_verification")
        try:
            leakage_bound = importlib.import_module("leakage_bound")
        except Exception:  # leakage analysis is optional
            leakage_bound = None
        return hash_verification, leakage_bound
    except Exception:
        return None
    finally:
        try:
            sys.path.remove(str(directory))
        except ValueError:
            pass


class Fingerprinter:
    """Create and verify trusted telemetry fingerprints."""

    def __init__(self, member2_dir: Optional[Path] = None, force_fallback: bool = False):
        self._hv = None
        self._lb = None

        if not force_fallback:
            loaded = _import_member2(member2_dir or _member2_dir())
            if loaded is not None:
                self._hv, self._lb = loaded

        self.backend = "member2" if self._hv is not None else "fallback"
        self._fallback_key = secrets.token_bytes(32)

    # ------------------------------------------------------------------ #
    @property
    def leakage_available(self) -> bool:
        return self._lb is not None

    @staticmethod
    def _canonical(record: Dict[str, Any]) -> bytes:
        return json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def fingerprint(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Fingerprint produced on the trusted sensor/RTU side."""
        if self._hv is not None:
            return self._hv.generate_fingerprint(record)

        digest = hmac.new(
            self._fallback_key, self._canonical(record), hashlib.sha256
        ).hexdigest()
        return {"universal_hash": None, "secure_fingerprint": digest}

    def verify(self, record: Dict[str, Any], fingerprint: Dict[str, Any]) -> bool:
        """True when the record matches its trusted fingerprint."""
        if fingerprint is None or "secure_fingerprint" not in fingerprint:
            return False
        if self._hv is not None:
            return bool(self._hv.verify_sensor_data(record, fingerprint))

        expected = hmac.new(
            self._fallback_key, self._canonical(record), hashlib.sha256
        ).hexdigest()
        return hmac.compare_digest(expected, str(fingerprint["secure_fingerprint"]))

    # ------------------------------------------------------------------ #
    def analyze_leakage(self, df) -> Optional[Dict[str, Dict[str, float]]]:
        """
        Member 2's information-leakage analysis (entropy, mutual information,
        bounds, ILRS) per sensor variable. ``None`` when unavailable.

        ``df`` needs columns: bus_id, voltage, active_power, reactive_power.
        """
        if self._lb is None:
            return None
        raw = self._lb.analyze_information_leakage(df)

        def to_py(value):
            # numpy scalars are not JSON-safe
            return bool(value) if isinstance(value, (bool, np.bool_)) else float(value)

        return {
            sensor: {k: to_py(v) for k, v in metrics.items()}
            for sensor, metrics in raw.items()
        }
