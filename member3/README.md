# Member 3 - Hybrid Mitigation Framework and Full-Stack Dashboard

Adaptive hybrid detection and mitigation of False Data Injection Attacks (FDIA)
on a simulated IEEE 14-bus SCADA system. It fuses Member 1's physical
consistency idea with Member 2's cryptographic verification and
information-leakage analysis, exposes the result through a FastAPI backend, and
shows it in a React dashboard.

## Deliverables

| Item | File |
|---|---|
| FastAPI app and REST endpoints | `main.py` |
| Adaptive Hybrid FDIA Detection Algorithm | `hybrid_detector.py` |
| Risk-based mitigation, isolation, safe fallback | `mitigation.py` |
| Precision / recall / F1 / false-alarm / timing evaluation | `evaluation.py` |
| Orchestration layer used by the API | `service.py` |
| Telemetry + attack simulator (with trusted fingerprints) | `simulation.py` |
| Bridge to Member 2's code | `crypto_adapter.py` |
| Integration tests | `tests/test_integration.py` |
| React + Vite + Tailwind + React Flow + Recharts dashboard | `frontend/` |

## How the detector works

Three evidence sources are combined (full derivation in the `hybrid_detector.py` docstring):

1. **Physical consistency (Member 1).** `PCS = sqrt(mean(z^2))` of per-bus voltage
   z-scores against a calibrated reference. The base threshold is the 99th
   percentile of PCS on held-out normal data (reference fitted on 60 % of the
   normal snapshots, threshold set on the other 40 %).
2. **Cryptographic verification (Member 2).** Each bus record is fingerprinted
   at the trusted sensor with Member 2's `generate_fingerprint` (universal hash +
   HMAC-SHA256) and verified at the control centre with `verify_sensor_data`.
3. **Information-theoretic risk (Member 2).** The Information Leakage Risk Score
   (ILRS) lowers the PCS threshold by up to 25 % when fingerprints leak more
   about telemetry. A second adaptive term lowers it by up to 10 % while recent
   decisions have been attacks ("vigilance").

Fusion: `risk = max(pcs_risk, crypto_risk)`, forced to 1.0 when both sources
agree. An attack is declared at `risk >= 0.5`. Levels: NORMAL, WARNING (>= 0.45),
ALERT (>= 0.5), CRITICAL (>= 0.95).

Mitigation actions: `ACCEPT`, `MONITOR`, `ISOLATE_AND_SUBSTITUTE` (suspicious
buses replaced by last-known-good values) and `SAFE_FALLBACK` (4 or more
suspicious buses: all buses replaced, operator review requested).

### ILRS noise-floor correction

Member 2's mutual-information estimate is a plug-in estimate over a 20 x 64
table. On finite samples it is biased upward even when sensor values and hashes
are independent (expected bias about `(20-1)(64-1) / (2 N ln 2)` bits). With
420 records the raw ILRS read 41 % on purely random hashes, which would have
needlessly lowered the detection threshold. `measure_leakage` therefore
reports the raw ILRS, the sample-size floor, and `effective_ilrs = raw - floor`,
and only the effective value drives adaptation. Member 2's own functions are
used unchanged. You may want to mention this bias in Member 2's write-up.

## Running it

From the repository root (Member 2's code must be in `member2/`; if it is
missing the system runs in a documented fallback mode without leakage
analysis, and the dashboard says so).

```bash
pip install -r member3/requirements.txt

# backend
uvicorn member3.main:app --reload --port 8000     # docs at /docs

# frontend (second terminal)
cd member3/frontend
npm install
npm run dev                                       # http://localhost:5173

# tests
python -m pytest member3/tests -v
```

Set `FDIA_MEMBER2_DIR` to point at a different Member 2 folder.

## REST API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health`, `/api/config` | Status, backend in use, thresholds, current ILRS |
| GET | `/api/grid` | IEEE 14-bus topology for the dashboard |
| POST | `/api/step` | Generate the next snapshot (optionally force an attack, type, channel) and run the full pipeline |
| POST | `/api/analyze` | Analyse an externally supplied 14-bus snapshot; optional per-bus fingerprints, otherwise physics-only mode |
| GET | `/api/history?limit=` | Recent decisions |
| GET | `/api/metrics/live` | Running confusion counts per detector |
| GET | `/api/leakage` | Member 2 leakage metrics, floor, effective ILRS |
| GET | `/api/evaluation?n_scenarios=` | Benchmark comparison of the four detectors |
| POST | `/api/settings`, `/api/reset` | Random attack rate; reset session |

## Evaluation (600 synthetic scenarios, 50 % attacked, seed 2024)

| Detector | Accuracy | Precision | Recall | F1 | False-alarm rate | ms/snapshot |
|---|---|---|---|---|---|---|
| Residual (3 sigma) | 83.8% | 94.7% | 71.7% | 81.6% | 4.0% | 0.009 |
| PCS only | 79.8% | 99.4% | 60.0% | 74.8% | 0.3% | 0.009 |
| Crypto only | 80.8% | 100.0% | 61.7% | 76.3% | 0.0% | 0.124 |
| Adaptive hybrid | 91.7% | 98.8% | 84.3% | 91.0% | 1.0% | 0.151 |

Detected / total attacks by case:

| Case | PCS only | Crypto only | Hybrid |
|---|---|---|---|
| random spike, in transit | 54/72 | 72/72 | 72/72 |
| random spike, compromised sensor | 33/50 | 0/50 | 38/50 |
| stealth bias, in transit | 8/54 | 54/54 | 54/54 |
| stealth bias, compromised sensor | 0/36 | 0/36 | 1/36 |
| multi-bus, in transit | 57/59 | 59/59 | 59/59 |
| multi-bus, compromised sensor | 28/29 | 0/29 | 29/29 |

Mitigation lowered voltage RMSE on detected attacks from 0.0178 to 0.0087 pu (51 %).

## Limitations

- All data are synthetic: a fixed IEEE 14-bus operating point with Gaussian
  sensor noise, not a power-flow re-solve and not real SCADA traffic. The
  evaluation does not establish real-world performance.
- The design cannot detect a small bias injected at a compromised sensor that
  stays under the PCS threshold (stealth bias / compromised sensor: 1 of 36
  detected). Cryptography only protects data after the sensor.
- Whether an attack comes "in transit" or from a "compromised sensor" is set by
  the simulator; the 60/40 mix is an assumption and changes the headline numbers.
- Last-known-good substitution can drift slowly if stealthy attacks go undetected.
- Member 1's `grid_simulation.py` needs pandapower; this module deliberately does
  not import it, so it uses its own measurement-level simulator instead of
  Member 1's CSV files. PCS here is the same idea as Member 1's Physical
  Reference PCS but without the extra 0.01 uncertainty term.
- The HMAC key is process-global in Member 2's `hash_verification.py`, which
  is fine for a single-process simulation but not a key-management design.
- Bus IDs are the standard IEEE numbering 1-14.

## Verification status

Backend: 29 tests pass (the HTTP-level test is skipped when `fastapi`/`httpx`
are not installed). The frontend source was syntax-checked and its panels were
rendered with real API payloads, but `npm install`, `vite build` and a live run
with React Flow and Recharts have not been performed.
