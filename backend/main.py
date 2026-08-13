"""
FastAPI backend for the Smart Waste Management System.

Run with:
    uvicorn backend.main:app --reload --port 8000
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.classifier import classifier
from backend.forecasting import forecast_bin
from backend.route_optimizer import build_route
from backend.schemas import (
    AnalyticsSummary,
    BinIn,
    BinOut,
    CitizenReportOut,
    ClassificationResult,
    FillForecast,
    FillHistoryPoint,
    RoutePlan,
)

app = FastAPI(
    title="Smart Waste Management API",
    description="Waste classification + route optimization backend",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------------------------
# In-memory stores (swap for a real DB in production — see README)
# --------------------------------------------------------------------
BINS: dict[str, BinOut] = {}
COLLECTION_LOG: list[dict] = []
CLASSIFICATION_LOG: list[dict] = []
FILL_HISTORY: dict[str, list[FillHistoryPoint]] = {}
CITIZEN_REPORTS: dict[str, CitizenReportOut] = {}
DEPOT = (12.9716, 77.5946)  # default depot coords — override via /config if needed
MAX_HISTORY_POINTS = 30


@app.get("/")
def root():
    return {
        "service": "Smart Waste Management API",
        "status": "ok",
        "model_in_use": classifier.model_used,
        "endpoints": [
            "/classify", "/bins", "/routes/optimize", "/analytics/summary",
        ],
    }


# --------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------
@app.post("/classify", response_model=ClassificationResult)
async def classify_waste(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Please upload an image file")

    image_bytes = await file.read()
    try:
        label, confidence = classifier.predict(image_bytes)
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    CLASSIFICATION_LOG.append({
        "filename": file.filename,
        "waste_type": label,
        "confidence": confidence,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })

    return ClassificationResult(
        waste_type=label, confidence=confidence, model_used=classifier.model_used
    )


# --------------------------------------------------------------------
# Bin management
# --------------------------------------------------------------------
@app.post("/bins", response_model=BinOut)
def upsert_bin(bin_in: BinIn):
    existing = BINS.get(bin_in.bin_id)
    bin_out = BinOut(
        **bin_in.model_dump(),
        last_collected=existing.last_collected if existing else None,
    )
    BINS[bin_in.bin_id] = bin_out

    history = FILL_HISTORY.setdefault(bin_in.bin_id, [])
    history.append(FillHistoryPoint(
        timestamp=datetime.now(timezone.utc),
        fill_percentage=bin_in.fill_percentage,
    ))
    del history[:-MAX_HISTORY_POINTS]  # keep only the most recent points

    return bin_out


@app.get("/bins/{bin_id}/forecast", response_model=FillForecast)
def get_bin_forecast(bin_id: str):
    bin_ = BINS.get(bin_id)
    if not bin_:
        raise HTTPException(404, f"Bin {bin_id} not found")
    history = FILL_HISTORY.get(bin_id, [])
    return forecast_bin(bin_id, bin_.waste_type.value, bin_.fill_percentage, history)


@app.get("/bins", response_model=list[BinOut])
def list_bins():
    return list(BINS.values())


@app.post("/bins/{bin_id}/collect", response_model=BinOut)
def mark_collected(bin_id: str):
    bin_ = BINS.get(bin_id)
    if not bin_:
        raise HTTPException(404, f"Bin {bin_id} not found")
    bin_.last_collected = datetime.now(timezone.utc)
    bin_.fill_percentage = 0.0
    COLLECTION_LOG.append({
        "bin_id": bin_id,
        "collected_at": bin_.last_collected.isoformat(),
    })
    return bin_


# --------------------------------------------------------------------
# Route optimization
# --------------------------------------------------------------------
@app.get("/routes/optimize", response_model=RoutePlan)
def optimize_route(truck_capacity_liters: float = 6000.0):
    return build_route(list(BINS.values()), depot=DEPOT, truck_capacity_liters=truck_capacity_liters)


# --------------------------------------------------------------------
# Analytics
# --------------------------------------------------------------------
@app.get("/analytics/summary", response_model=AnalyticsSummary)
def analytics_summary():
    bins = list(BINS.values())
    bins_by_type: dict[str, int] = {}
    for b in bins:
        bins_by_type[b.waste_type.value] = bins_by_type.get(b.waste_type.value, 0) + 1

    avg_fill = sum(b.fill_percentage for b in bins) / len(bins) if bins else 0.0

    return AnalyticsSummary(
        total_bins=len(bins),
        bins_by_type=bins_by_type,
        average_fill_percentage=round(avg_fill, 1),
        bins_needing_collection=sum(1 for b in bins if b.fill_percentage >= 75),
        hazardous_bins_pending=sum(1 for b in bins if b.is_hazardous and b.fill_percentage > 0),
        total_collections_logged=len(COLLECTION_LOG),
    )


# --------------------------------------------------------------------
# Citizen reporting — public illegal-dumping / overflow reports
# --------------------------------------------------------------------
@app.post("/reports", response_model=CitizenReportOut)
async def submit_report(
    latitude: float = Form(...),
    longitude: float = Form(...),
    description: str | None = Form(None),
    file: UploadFile = File(...),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Please upload an image file")

    image_bytes = await file.read()
    try:
        label, confidence = classifier.predict(image_bytes)
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    report = CitizenReportOut(
        report_id=str(uuid.uuid4())[:8],
        latitude=latitude,
        longitude=longitude,
        description=description,
        waste_type=label,
        confidence=confidence,
        status="pending",
        submitted_at=datetime.now(timezone.utc),
    )
    CITIZEN_REPORTS[report.report_id] = report
    return report


@app.get("/reports", response_model=list[CitizenReportOut])
def list_reports(status: str | None = None):
    reports = list(CITIZEN_REPORTS.values())
    if status:
        reports = [r for r in reports if r.status == status]
    return sorted(reports, key=lambda r: r.submitted_at, reverse=True)


@app.post("/reports/{report_id}/status", response_model=CitizenReportOut)
def update_report_status(report_id: str, status: str):
    report = CITIZEN_REPORTS.get(report_id)
    if not report:
        raise HTTPException(404, f"Report {report_id} not found")
    if status not in {"pending", "acknowledged", "resolved"}:
        raise HTTPException(400, "status must be one of pending/acknowledged/resolved")
    report.status = status
    return report
