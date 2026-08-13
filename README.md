# Smart Waste Management System

An AI-based waste management system that classifies waste from images
(Plastic, Organic, Recyclable, Hazardous) using a TensorFlow CNN, and
recommends optimized collection routes/schedules based on bin volume
and waste type. Backend is FastAPI; the analytics/ops dashboard is
built in Streamlit; image pre-processing uses OpenCV.

## Architecture

```
                    ┌─────────────────────┐
                    │   Streamlit UI       │
                    │  (Dashboard/Upload)  │
                    └──────────┬───────────┘
                               │ REST calls
                               ▼
                    ┌─────────────────────┐
                    │   FastAPI Backend    │
                    │  /classify            │
                    │  /bins  /routes        │
                    │  /analytics            │
                    └───┬─────────────┬─────┘
                        │             │
                        ▼             ▼
             ┌────────────────┐  ┌────────────────────┐
             │ TensorFlow CNN  │  │ Route Optimizer     │
             │ (MobileNetV2    │  │ (priority + nearest- │
             │  transfer       │  │  neighbor / OR-Tools │
             │  learning)      │  │  fallback)           │
             └────────┬────────┘  └──────────┬──────────┘
                      │                       │
                      ▼                       ▼
             OpenCV pre-processing     In-memory / SQLite
             (resize, denoise,         bin + collection-log
             color normalize)          store
```

## Components

- `model/train_model.py` — trains a MobileNetV2-based transfer-learning
  classifier over 4 waste classes (plastic, organic, recyclable,
  hazardous). Expects data in `data/dataset/<class_name>/*.jpg`.
- `backend/classifier.py` — OpenCV pre-processing + TensorFlow inference
  wrapper. Loads the trained `.h5`/`.keras` model, or falls back to a
  lightweight heuristic classifier (color/texture based) if no trained
  model is present yet, so the API is runnable end-to-end immediately.
- `backend/route_optimizer.py` — turns a set of bins (location, fill
  volume %, waste type, hazard flag) into a prioritized, optimized
  collection route. Uses OR-Tools VRP if installed, otherwise a
  nearest-neighbor + priority-weighted heuristic.
- `backend/main.py` — FastAPI app exposing:
    - `POST /classify` — upload an image, get waste type + confidence
    - `POST /bins` — register/update a bin's location, fill %, type
    - `GET  /bins` — list all bins
    - `GET  /routes/optimize` — get an optimized route for today
    - `GET  /analytics/summary` — waste-type distribution, bin fill
      stats, collection history
- `frontend/streamlit_app.py` — dashboard with three tabs: Classify
  Waste, Bin/Route Map, Analytics.

## Beyond the base spec

Three extra features on top of the core classify/route/analytics loop:

- **Predictive fill forecasting** (`backend/forecasting.py`, `GET
  /bins/{bin_id}/forecast`) — fits a linear trend to each bin's fill
  history and projects days-to-full, so collection can be scheduled
  ahead of an overflow rather than only after a bin is reported full.
  Falls back to a sensible default rate per waste type until a bin has
  enough history points.
- **Citizen reporting** (`POST /reports`, `GET /reports`) — anyone can
  submit a photo + location of illegal dumping or an overflowing bin,
  no login required. The photo is auto-classified through the same
  pipeline as the main classifier and queued with a
  pending/acknowledged/resolved status.
- **Carbon & fuel savings estimate** (part of `RoutePlan` /
  `GET /routes/optimize`) — compares the optimized route's distance
  against a naive baseline (visiting the same bins in registration
  order) and reports distance, diesel, and CO₂ saved. Numbers are
  rough (0.35 L diesel/km, 2.68 kg CO₂/L) — tune
  `DIESEL_LITERS_PER_KM` / `CO2_KG_PER_LITER_DIESEL` in
  `route_optimizer.py` for your fleet.

## Setup

```bash
cd smart_waste_management
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 1. (Optional) Train the classifier — otherwise a heuristic
#    classifier is used automatically.
python model/train_model.py --data_dir data/dataset --epochs 15

# 2. Start the API
uvicorn backend.main:app --reload --port 8000

# 3. Start the dashboard (separate terminal)
streamlit run frontend/streamlit_app.py
```

## Deployment / making it publicly accessible

The default setup only runs on `localhost`. To make it reachable by
others:

**Option A — Docker Compose (simplest, runs both services together):**
```bash
docker compose up --build
# Backend:  http://<your-host>:8000
# Frontend: http://<your-host>:8501
```
Deploy this `docker-compose.yml` to any VPS (DigitalOcean, Hetzner,
AWS Lightsail, etc.) and open ports 8000/8501 (or put both behind an
nginx reverse proxy on 80/443 with a domain).

**Option B — Split hosting (free tiers):**
1. Deploy `backend/` (with `Dockerfile.backend`) to Render, Railway,
   or Fly.io.
2. Deploy `frontend/streamlit_app.py` to Streamlit Community Cloud,
   setting the `API_BASE` environment variable / secret to your
   deployed backend's public URL.

Either way, remember the in-memory bin/report stores reset on
restart — swap them for a real database (see "Extending this
scaffold" above) before relying on this in production.

## Notes on the optimization algorithm

Each bin gets a **priority score**:

```
priority = w1 * fill_percentage
         + w2 * hazard_flag * 100
         + w3 * days_since_last_collection
```

Hazardous bins are always collected first (flag forces top priority
regardless of fill level, matching real-world regulatory practice).
Among the remaining bins, the route is built by solving a capacity-
constrained nearest-neighbor tour (or an OR-Tools VRP if the
`ortools` package is available), which keeps the truck capacity and
travel distance in check while respecting priority order.

## Extending this scaffold

- Swap the in-memory bin store (`backend/main.py`) for a real DB
  (Postgres/SQLite) — a `bins` and `collections` table is all that's
  needed; the schema is in `backend/schemas.py`.
- Swap the heuristic classifier fallback for the trained CNN once you
  have a labeled dataset (TrashNet, TACO, or your own).
- Add live GPS bin sensors (fill-level IoT) by pushing to `POST /bins`
  on a schedule instead of manual entry.
