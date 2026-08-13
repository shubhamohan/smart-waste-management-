"""
Predictive fill-rate forecasting.

For each bin, we keep a short history of (timestamp, fill_percentage)
snapshots. Given that history, we fit a simple linear trend to
estimate how many percentage-points/day the bin is filling, and
project forward to estimate when it will hit 100%.

With fewer than 2 history points (e.g. a brand-new bin) we fall back
to a reasonable default fill rate per waste type, based on typical
generation patterns (organic waste accumulates fastest, hazardous
waste slowest in typical municipal settings).

This lets the route optimizer plan a day AHEAD of bins overflowing,
rather than reacting only after a bin is already reported full.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

from backend.schemas import FillForecast, FillHistoryPoint

# Default fill-rate assumptions (percentage points per day) used until
# a bin has enough real history to fit its own trend.
DEFAULT_DAILY_RATE = {
    "organic": 18.0,
    "plastic": 10.0,
    "recyclable": 8.0,
    "hazardous": 4.0,
}

MIN_POINTS_FOR_TREND = 2


def _linear_fit_rate(history: list[FillHistoryPoint]) -> Optional[float]:
    """Least-squares slope of fill_percentage vs. days elapsed."""
    if len(history) < MIN_POINTS_FOR_TREND:
        return None

    t0 = history[0].timestamp
    xs = [(p.timestamp - t0).total_seconds() / 86400.0 for p in history]
    ys = [p.fill_percentage for p in history]

    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom == 0:
        return None

    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom
    return slope


def forecast_bin(
    bin_id: str,
    waste_type: str,
    current_fill: float,
    history: list[FillHistoryPoint],
) -> FillForecast:
    rate = _linear_fit_rate(history)
    basis = "history"

    if rate is None or rate <= 0:
        rate = DEFAULT_DAILY_RATE.get(waste_type, 10.0)
        basis = "type_default"

    if rate <= 0:
        return FillForecast(
            bin_id=bin_id,
            current_fill_percentage=current_fill,
            predicted_daily_fill_rate=0.0,
            estimated_days_to_full=None,
            estimated_full_date=None,
            basis=basis,
        )

    days_to_full = max(0.0, (100.0 - current_fill) / rate)
    full_date = datetime.now(timezone.utc) + timedelta(days=days_to_full)

    return FillForecast(
        bin_id=bin_id,
        current_fill_percentage=current_fill,
        predicted_daily_fill_rate=round(rate, 2),
        estimated_days_to_full=round(days_to_full, 1),
        estimated_full_date=full_date,
        basis=basis,
    )
