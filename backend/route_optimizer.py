"""
Collection route optimizer.

1. Scores every bin by priority (fill %, hazard flag, days since last
   collection).
2. Filters to bins that actually need collection this run.
3. Builds a route:
   - If Google OR-Tools is installed, solves a capacity-constrained
     VRP (single vehicle) for a near-optimal tour.
   - Otherwise falls back to a priority-weighted nearest-neighbor
     heuristic, which is fast and dependency-free.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Optional

from backend.schemas import BinOut, RoutePlan, RouteStop

FILL_THRESHOLD = 60.0  # bins below this fill % are skipped unless hazardous
TRUCK_CAPACITY_LITERS = 6000.0

W_FILL = 0.6
W_HAZARD = 100.0
W_AGE = 0.05  # per day since last collection

# Rough diesel collection-truck assumptions, used to estimate the
# environmental/cost benefit of route optimization vs. a naive
# collect-everything-in-registration-order route.
DIESEL_LITERS_PER_KM = 0.35
CO2_KG_PER_LITER_DIESEL = 2.68


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def priority_score(bin_: BinOut) -> float:
    days_since = 0.0
    if bin_.last_collected is not None:
        days_since = (datetime.now(timezone.utc) - bin_.last_collected).days
    score = (
        W_FILL * bin_.fill_percentage
        + (W_HAZARD if bin_.is_hazardous else 0.0)
        + W_AGE * days_since
    )
    return round(score, 2)


def _nearest_neighbor_route(
    bins: list[BinOut],
    depot: tuple[float, float],
    capacity_liters: float,
) -> tuple[list[BinOut], float]:
    """Priority-weighted nearest-neighbor tour, capacity constrained."""
    remaining = sorted(bins, key=lambda b: -priority_score(b))
    route: list[BinOut] = []
    load = 0.0
    cur_lat, cur_lon = depot
    total_distance = 0.0

    while remaining:
        # Among the top-priority third of what's left, pick the nearest
        # (keeps priority as the dominant factor, distance as tiebreaker).
        window = remaining[: max(1, len(remaining) // 3)]
        window.sort(key=lambda b: haversine_km(cur_lat, cur_lon, b.latitude, b.longitude))
        candidate = window[0]

        est_fill_liters = candidate.capacity_liters * (candidate.fill_percentage / 100.0)
        if load + est_fill_liters > capacity_liters and not candidate.is_hazardous:
            remaining.remove(candidate)
            continue

        total_distance += haversine_km(cur_lat, cur_lon, candidate.latitude, candidate.longitude)
        cur_lat, cur_lon = candidate.latitude, candidate.longitude
        load += est_fill_liters
        route.append(candidate)
        remaining.remove(candidate)

    return route, total_distance


def _try_ortools_route(
    bins: list[BinOut],
    depot: tuple[float, float],
    capacity_liters: float,
) -> Optional[tuple[list[BinOut], float]]:
    try:
        from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    except ImportError:
        return None

    locations = [depot] + [(b.latitude, b.longitude) for b in bins]
    demands = [0] + [int(b.capacity_liters * (b.fill_percentage / 100.0)) for b in bins]
    n = len(locations)

    def dist(i, j):
        return int(haversine_km(*locations[i], *locations[j]) * 1000)

    manager = pywrapcp.RoutingIndexManager(n, 1, 0)
    routing = pywrapcp.RoutingModel(manager)

    transit_idx = routing.RegisterTransitCallback(
        lambda i, j: dist(manager.IndexToNode(i), manager.IndexToNode(j))
    )
    routing.SetArcCostEvaluatorOfAllVehicles(transit_idx)

    demand_idx = routing.RegisterUnaryTransitCallback(
        lambda i: demands[manager.IndexToNode(i)]
    )
    routing.AddDimensionWithVehicleCapacity(
        demand_idx, 0, [int(capacity_liters)], True, "Capacity"
    )

    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_params.time_limit.seconds = 3

    solution = routing.SolveWithParameters(search_params)
    if solution is None:
        return None

    ordered_bins: list[BinOut] = []
    total_m = 0
    index = routing.Start(0)
    while not routing.IsEnd(index):
        node = manager.IndexToNode(index)
        next_index = solution.Value(routing.NextVar(index))
        next_node = manager.IndexToNode(next_index)
        total_m += dist(node, next_node)
        if node != 0:
            ordered_bins.append(bins[node - 1])
        index = next_index

    return ordered_bins, total_m / 1000.0


def _naive_baseline_distance(bins: list[BinOut], depot: tuple[float, float]) -> float:
    """
    Distance of visiting the same set of bins in their original
    (registration) order — i.e. what an un-optimized truck route
    would look like. Used only to quantify the benefit of
    optimization; not an actual route recommendation.
    """
    cur_lat, cur_lon = depot
    total = 0.0
    for b in bins:
        total += haversine_km(cur_lat, cur_lon, b.latitude, b.longitude)
        cur_lat, cur_lon = b.latitude, b.longitude
    return total


def estimate_environmental_savings(
    baseline_km: float, optimized_km: float
) -> tuple[float, float, float]:
    """Returns (distance_saved_km, fuel_saved_liters, co2_saved_kg)."""
    saved_km = max(0.0, baseline_km - optimized_km)
    fuel_saved = saved_km * DIESEL_LITERS_PER_KM
    co2_saved = fuel_saved * CO2_KG_PER_LITER_DIESEL
    return round(saved_km, 2), round(fuel_saved, 2), round(co2_saved, 2)


def build_route(
    all_bins: list[BinOut],
    depot: tuple[float, float] = (0.0, 0.0),
    truck_capacity_liters: float = TRUCK_CAPACITY_LITERS,
) -> RoutePlan:
    for b in all_bins:
        b.priority_score = priority_score(b)

    candidates = [
        b for b in all_bins
        if b.is_hazardous or b.fill_percentage >= FILL_THRESHOLD
    ]

    if not candidates:
        return RoutePlan(
            stops=[],
            total_stops=0,
            estimated_distance_km=0.0,
            truck_capacity_liters=truck_capacity_liters,
            load_used_liters=0.0,
            generated_at=datetime.now(timezone.utc),
        )

    result = _try_ortools_route(candidates, depot, truck_capacity_liters)
    if result is None:
        result = _nearest_neighbor_route(candidates, depot, truck_capacity_liters)

    ordered_bins, distance_km = result
    load_used = sum(
        b.capacity_liters * (b.fill_percentage / 100.0) for b in ordered_bins
    )

    baseline_km = _naive_baseline_distance(candidates, depot)
    saved_km, fuel_saved, co2_saved = estimate_environmental_savings(baseline_km, distance_km)

    stops = [
        RouteStop(
            bin_id=b.bin_id,
            latitude=b.latitude,
            longitude=b.longitude,
            waste_type=b.waste_type,
            fill_percentage=b.fill_percentage,
            priority_score=b.priority_score,
            order=i + 1,
        )
        for i, b in enumerate(ordered_bins)
    ]

    return RoutePlan(
        stops=stops,
        total_stops=len(stops),
        estimated_distance_km=round(distance_km, 2),
        truck_capacity_liters=truck_capacity_liters,
        load_used_liters=round(load_used, 1),
        generated_at=datetime.now(timezone.utc),
        baseline_distance_km=round(baseline_km, 2),
        distance_saved_km=saved_km,
        fuel_saved_liters=fuel_saved,
        co2_saved_kg=co2_saved,
    )
