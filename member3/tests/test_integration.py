"""
Integration tests for Member 3's hybrid framework.

Run from the repository root:  python -m pytest member3/tests -v

The HTTP tests are skipped automatically when fastapi/httpx are not installed.
"""

import copy

import numpy as np
import pytest

from member3.crypto_adapter import Fingerprinter
from member3.evaluation import build_detector, measure_leakage, run_evaluation, verify_snapshot
from member3.hybrid_detector import DetectorConfig, HybridDetector
from member3.mitigation import Mitigator
from member3.service import HybridSystem
from member3.simulation import BUS_IDS, REFERENCE_VOLTAGE, TelemetrySimulator, make_record


@pytest.fixture(scope="module")
def fingerprinter():
    return Fingerprinter()


@pytest.fixture(scope="module")
def detector():
    return build_detector(seed=5)


# ---------------------------------------------------------------- simulation
def test_simulator_is_reproducible(fingerprinter):
    a = TelemetrySimulator(seed=1).generate(0, attack=True, attack_type="random_spike",
                                            channel="in_transit", with_fingerprints=False)
    b = TelemetrySimulator(seed=1).generate(0, attack=True, attack_type="random_spike",
                                            channel="in_transit", with_fingerprints=False)
    assert np.allclose(a.received_voltage, b.received_voltage)
    assert a.attacked_buses == b.attacked_buses


def test_normal_snapshot_is_unlabelled(fingerprinter):
    snap = TelemetrySimulator(seed=2, fingerprinter=fingerprinter).generate(0, attack=False)
    assert snap.label == 0 and snap.attacked_buses == []
    assert len(snap.fingerprints) == len(BUS_IDS)


def test_invalid_simulator_inputs():
    with pytest.raises(ValueError):
        TelemetrySimulator(attack_probability=1.5)
    with pytest.raises(ValueError):
        TelemetrySimulator().generate(0, attack=True, attack_type="nope")
    with pytest.raises(ValueError):
        TelemetrySimulator().generate(0, attack=True, channel="nope")


# -------------------------------------------------------------------- crypto
def test_untampered_snapshot_verifies(fingerprinter):
    snap = TelemetrySimulator(seed=3, fingerprinter=fingerprinter).generate(0, attack=False)
    assert not any(verify_snapshot(snap, fingerprinter))


def test_in_transit_tampering_fails_verification(fingerprinter):
    snap = TelemetrySimulator(seed=4, fingerprinter=fingerprinter).generate(
        0, attack=True, attack_type="random_spike", channel="in_transit")
    flags = verify_snapshot(snap, fingerprinter)
    flagged_ids = {BUS_IDS[i] for i, f in enumerate(flags) if f}
    assert flagged_ids == set(snap.attacked_buses)


def test_compromised_sensor_passes_verification(fingerprinter):
    snap = TelemetrySimulator(seed=4, fingerprinter=fingerprinter).generate(
        0, attack=True, attack_type="random_spike", channel="compromised_sensor")
    assert snap.label == 1
    assert not any(verify_snapshot(snap, fingerprinter))


# ------------------------------------------------------------------ detector
def test_detector_requires_calibration():
    with pytest.raises(RuntimeError):
        HybridDetector().assess(REFERENCE_VOLTAGE)
    with pytest.raises(ValueError):
        HybridDetector().calibrate(np.ones((10, 14)))


def test_detector_rejects_bad_input(detector):
    with pytest.raises(ValueError):
        detector.assess(np.ones(5))
    bad = REFERENCE_VOLTAGE.copy()
    bad[0] = np.nan
    with pytest.raises(ValueError):
        detector.assess(bad)
    with pytest.raises(ValueError):
        detector.assess(REFERENCE_VOLTAGE, crypto_mismatch=[False] * 3)


def test_reference_profile_is_normal(detector):
    detector.reset_state()
    res = detector.assess(detector.reference.mean, [False] * 14, update_state=False)
    assert not res.predicted_attack and res.level == "NORMAL"


def test_large_spike_detected_by_physics_without_fingerprints(detector):
    detector.reset_state()
    v = detector.reference.mean.copy()
    v[6] += 0.08
    res = detector.assess(v, None, update_state=False)
    assert res.predicted_attack
    assert not res.crypto_available
    assert res.suspicious == [6] and res.localisation == "physics"


def test_crypto_mismatch_alone_triggers_alert(detector):
    detector.reset_state()
    mismatch = [False] * 14
    mismatch[2] = True
    res = detector.assess(detector.reference.mean, mismatch, update_state=False)
    assert res.predicted_attack and res.suspicious == [2] and res.localisation == "crypto"


def test_corroboration_is_critical(detector):
    detector.reset_state()
    v = detector.reference.mean.copy()
    v[3] += 0.08
    mismatch = [False] * 14
    mismatch[3] = True
    res = detector.assess(v, mismatch, update_state=False)
    assert res.level == "CRITICAL" and res.risk == 1.0


def test_leakage_lowers_threshold(detector):
    detector.reset_state()
    v = detector.reference.mean
    low = detector.assess(v, None, ilrs=0.0, update_state=False).effective_threshold
    high = detector.assess(v, None, ilrs=80.0, update_state=False).effective_threshold
    assert high < low


def test_vigilance_adapts_and_is_bounded(detector):
    detector.reset_state()
    v = detector.reference.mean.copy()
    v[0] += 0.08
    for _ in range(60):
        detector.assess(v, None)
    assert 0.9 < detector.vigilance <= 1.0
    floor = detector.base_threshold * (1 - DetectorConfig().vigilance_alpha)
    assert detector.assess(v, None, update_state=False).effective_threshold >= floor - 1e-9
    detector.reset_state()


# ---------------------------------------------------------------- mitigation
def test_mitigation_accepts_normal_data(detector):
    detector.reset_state()
    m = Mitigator(BUS_IDS, detector.reference.mean)
    v = detector.reference.mean.copy()
    out = m.mitigate(v, detector.assess(v, [False] * 14, update_state=False))
    assert out.action == "ACCEPT" and out.cleaned_voltage == v.tolist()


def test_mitigation_isolates_single_bus(detector):
    detector.reset_state()
    m = Mitigator(BUS_IDS, detector.reference.mean)
    v = detector.reference.mean.copy()
    v[6] += 0.08
    out = m.mitigate(v, detector.assess(v, None, update_state=False))
    assert out.action == "ISOLATE_AND_SUBSTITUTE" and out.isolated_buses == [BUS_IDS[6]]
    assert abs(out.cleaned_voltage[6] - detector.reference.mean[6]) < 1e-9
    assert out.cleaned_voltage[0] == v[0]


def test_mitigation_safe_fallback_when_many_buses_suspicious(detector):
    detector.reset_state()
    m = Mitigator(BUS_IDS, detector.reference.mean)
    v = detector.reference.mean.copy()
    v[:6] += 0.06
    out = m.mitigate(v, detector.assess(v, None, update_state=False))
    assert out.action == "SAFE_FALLBACK" and out.operator_review
    assert np.allclose(out.cleaned_voltage, detector.reference.mean)


# ----------------------------------------------------------------- leakage
def test_leakage_analysis_uses_member2_and_reports_floor(fingerprinter):
    if not fingerprinter.leakage_available:
        pytest.skip("Member 2 leakage module not available")
    info = measure_leakage(fingerprinter, n_snapshots=60)
    assert info["all_bounds_valid"]
    assert info["noise_floor_ilrs"] > 0
    assert 0 <= info["effective_ilrs"] <= info["raw_ilrs"]


# -------------------------------------------------------------- evaluation
@pytest.fixture(scope="module")
def evaluation(fingerprinter):
    return run_evaluation(n_scenarios=400, seed=99, fingerprinter=fingerprinter)


def test_evaluation_structure_and_balance(evaluation):
    assert evaluation["config"]["attacked"] == 200 and evaluation["config"]["normal"] == 200
    assert set(evaluation["detectors"]) == {
        "baseline_residual", "pcs_only", "crypto_only", "hybrid"}
    for m in evaluation["detectors"].values():
        for key in ("accuracy", "precision", "recall", "f1_score",
                    "false_alarm_rate", "mean_time_ms"):
            assert 0.0 <= m[key] or key == "mean_time_ms"


def test_hybrid_beats_single_source_detectors(evaluation):
    d = evaluation["detectors"]
    assert d["hybrid"]["recall"] > d["pcs_only"]["recall"]
    assert d["hybrid"]["recall"] > d["crypto_only"]["recall"]
    assert d["hybrid"]["f1_score"] > d["baseline_residual"]["f1_score"]
    assert d["hybrid"]["false_alarm_rate"] <= 0.05


def test_crypto_catches_all_in_transit_but_no_compromised_sensor(evaluation):
    ch = evaluation["recall_by_channel"]
    assert ch["in_transit"]["crypto_only"]["recall"] == 1.0
    assert ch["in_transit"]["hybrid"]["recall"] == 1.0
    assert ch["compromised_sensor"]["crypto_only"]["recall"] == 0.0


def test_mitigation_reduces_voltage_error(evaluation):
    m = evaluation["mitigation"]
    assert m["mean_rmse_after"] < m["mean_rmse_before"]


def test_evaluation_rejects_bad_size():
    with pytest.raises(ValueError):
        run_evaluation(n_scenarios=5)


# ----------------------------------------------------------------- service
@pytest.fixture()
def system(fingerprinter):
    return HybridSystem(seed=3, fingerprinter=fingerprinter)


def test_service_step_shape(system):
    out = system.step(force_attack=True, attack_type="random_spike", channel="in_transit")
    assert len(out["buses"]) == 14
    assert out["detection"]["predicted_attack"] is True
    assert out["ground_truth"]["label"] == 1
    assert out["mitigation"]["action"] in {"ISOLATE_AND_SUBSTITUTE", "SAFE_FALLBACK"}
    assert system.live_metrics()["hybrid"]["tp"] == 1


def test_service_history_and_reset(system):
    for _ in range(5):
        system.step()
    assert len(system.get_history(3)) == 3
    system.reset()
    assert system.counter == 0 and len(system.get_history()) == 0


def test_service_rejects_unknown_attack_type(system):
    with pytest.raises(ValueError):
        system.step(force_attack=True, attack_type="bogus")


def test_analyze_physics_only_and_validation(system):
    v = system.detector.reference.mean
    rows = [{"bus_id": b, "voltage": float(v[i]), "active_power": 0.0, "reactive_power": 0.0}
            for i, b in enumerate(BUS_IDS)]
    out = system.analyze(rows)
    assert out["detection"]["crypto_available"] is False
    assert out["detection"]["predicted_attack"] is False

    with pytest.raises(ValueError):
        system.analyze(rows[:-1])
    with pytest.raises(ValueError):
        system.analyze(rows + [copy.deepcopy(rows[0])])


def test_analyze_with_fingerprints_detects_tampering(system, fingerprinter):
    sim = TelemetrySimulator(seed=8, fingerprinter=fingerprinter)
    snap = sim.generate(0, attack=False)
    fps = {str(b): fp for b, fp in zip(BUS_IDS, snap.fingerprints)}
    rows = [dict(r) for r in snap.records()]

    clean = system.analyze(rows, fps)
    assert not clean["detection"]["predicted_attack"]

    rows[4]["voltage"] += 0.01   # tamper after fingerprinting
    tampered = system.analyze(rows, fps)
    assert tampered["detection"]["predicted_attack"]
    assert tampered["detection"]["suspicious"] == [4]


def test_analyze_missing_fingerprint_is_treated_as_mismatch(system, fingerprinter):
    snap = TelemetrySimulator(seed=9, fingerprinter=fingerprinter).generate(0, attack=False)
    fps = {str(b): fp for b, fp in zip(BUS_IDS, snap.fingerprints)}
    del fps["7"]
    out = system.analyze(snap.records(), fps)
    assert out["detection"]["crypto_mismatch"][6] is True


# -------------------------------------------------------------------- HTTP
def test_http_endpoints():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from member3 import main

    client = TestClient(main.app)
    assert client.get("/api/health").json()["status"] == "ok"
    assert len(client.get("/api/grid").json()["buses"]) == 14

    r = client.post("/api/step", json={"force_attack": True, "attack_type": "random_spike",
                                       "channel": "in_transit"})
    assert r.status_code == 200 and r.json()["detection"]["predicted_attack"]
    assert client.post("/api/step", json={"attack_type": "bogus"}).status_code == 422
    assert client.post("/api/analyze", json={"measurements": []}).status_code == 422
    assert client.get("/api/evaluation?n_scenarios=3").status_code == 422
    assert client.get("/api/leakage").status_code == 200
    assert client.get("/api/history?limit=5").status_code == 200
    assert client.post("/api/settings", json={"attack_probability": 2}).status_code == 422
