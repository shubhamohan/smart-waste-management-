"""Pydantic models shared across the FastAPI backend."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class WasteType(str, Enum):
    PLASTIC = "plastic"
    ORGANIC = "organic"
    RECYCLABLE = "recyclable"
    HAZARDOUS = "hazardous"


class ClassificationResult(BaseModel):
    waste_type: WasteType
    confidence: float = Field(..., ge=0.0, le=1.0)
    model_used: str  # "cnn" or "heuristic"


class BinIn(BaseModel):
    bin_id: str
    latitude: float
    longitude: float
    fill_percentage: float = Field(..., ge=0.0, le=100.0)
    waste_type: WasteType
    is_hazardous: bool = False
    capacity_liters: float = 240.0


class BinOut(BinIn):
    last_collected: Optional[datetime] = None
    priority_score: Optional[float] = None


class RouteStop(BaseModel):
    bin_id: str
    latitude: float
    longitude: float
    waste_type: WasteType
    fill_percentage: float
    priority_score: float
    order: int


class RoutePlan(BaseModel):
    stops: list[RouteStop]
    total_stops: int
    estimated_distance_km: float
    truck_capacity_liters: float
    load_used_liters: float
    generated_at: datetime
    baseline_distance_km: float = 0.0
    distance_saved_km: float = 0.0
    fuel_saved_liters: float = 0.0
    co2_saved_kg: float = 0.0


class FillHistoryPoint(BaseModel):
    timestamp: datetime
    fill_percentage: float


class FillForecast(BaseModel):
    bin_id: str
    current_fill_percentage: float
    predicted_daily_fill_rate: float  # percentage points / day
    estimated_days_to_full: Optional[float]
    estimated_full_date: Optional[datetime]
    basis: str  # "history" or "type_default"


class CitizenReportIn(BaseModel):
    latitude: float
    longitude: float
    description: Optional[str] = None


class CitizenReportOut(BaseModel):
    report_id: str
    latitude: float
    longitude: float
    description: Optional[str] = None
    waste_type: WasteType
    confidence: float
    status: str = "pending"  # pending -> acknowledged -> resolved
    submitted_at: datetime


class AnalyticsSummary(BaseModel):
    total_bins: int
    bins_by_type: dict[str, int]
    average_fill_percentage: float
    bins_needing_collection: int  # fill >= 75%
    hazardous_bins_pending: int
    total_collections_logged: int
