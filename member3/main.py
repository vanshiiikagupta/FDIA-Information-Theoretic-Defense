"""
FastAPI backend for the hybrid FDIA mitigation framework.

Run from the repository root:

    uvicorn member3.main:app --reload --port 8000

Interactive API docs: http://localhost:8000/docs
"""

from __future__ import annotations

from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .service import HybridSystem
from .simulation import ATTACK_TYPES, CHANNELS

app = FastAPI(
    title="FDIA Hybrid Detection and Mitigation API",
    version="1.0.0",
    description=(
        "Combines physical consistency scoring, cryptographic fingerprint "
        "verification and information-leakage risk to detect and mitigate "
        "false data injection attacks. Telemetry is simulated."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_system: Optional[HybridSystem] = None


def get_system() -> HybridSystem:
    global _system
    if _system is None:
        _system = HybridSystem()
    return _system


# ---------------------------------------------------------------------- #
# Request models
# ---------------------------------------------------------------------- #
class StepRequest(BaseModel):
    force_attack: Optional[bool] = Field(
        None, description="True/False forces the outcome; null follows the attack probability."
    )
    attack_type: Optional[str] = Field(None, description=f"One of {list(ATTACK_TYPES)}")
    channel: Optional[str] = Field(None, description=f"One of {list(CHANNELS)}")


class Measurement(BaseModel):
    bus_id: int
    voltage: float
    active_power: float = 0.0
    reactive_power: float = 0.0


class AnalyzeRequest(BaseModel):
    measurements: List[Measurement]
    fingerprints: Optional[Dict[str, Dict]] = Field(
        None,
        description="Trusted fingerprints keyed by bus_id. Omit for physics-only analysis.",
    )


class SettingsRequest(BaseModel):
    attack_probability: float = Field(..., ge=0.0, le=1.0)


# ---------------------------------------------------------------------- #
# Endpoints
# ---------------------------------------------------------------------- #
@app.get("/api/health")
def health():
    system = get_system()
    return {"status": "ok", "crypto_backend": system.fingerprinter.backend}


@app.get("/api/config")
def config():
    return get_system().config()


@app.get("/api/grid")
def grid():
    return get_system().topology()


@app.post("/api/step")
def step(request: StepRequest = StepRequest()):
    """Advance the simulation by one snapshot and run the full pipeline."""
    try:
        return get_system().step(
            force_attack=request.force_attack,
            attack_type=request.attack_type,
            channel=request.channel,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/api/analyze")
def analyze(request: AnalyzeRequest):
    """Analyse an externally supplied snapshot of all 14 buses."""
    try:
        return get_system().analyze(
            [m.model_dump() for m in request.measurements], request.fingerprints
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/api/history")
def history(limit: int = Query(100, ge=1, le=500)):
    return get_system().get_history(limit)


@app.get("/api/metrics/live")
def live_metrics():
    """Running confusion counts and metrics per detector for this session."""
    system = get_system()
    return {"steps": system.counter, "detectors": system.live_metrics()}


@app.get("/api/leakage")
def leakage():
    return get_system().get_leakage()


@app.get("/api/evaluation")
def evaluation(n_scenarios: int = Query(600, ge=20, le=5000)):
    """Benchmark comparison (cached per size). Larger sizes take longer."""
    try:
        return get_system().get_evaluation(n_scenarios)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/api/settings")
def settings(request: SettingsRequest):
    system = get_system()
    system.attack_probability = request.attack_probability
    system.simulator.attack_probability = request.attack_probability
    return system.config()


@app.post("/api/reset")
def reset():
    get_system().reset()
    return {"status": "reset"}
