"""
Seeds the running FastAPI backend with a handful of demo bins so the
Route Optimizer and Analytics tabs have something to show right away.

Usage:
    python data/seed_demo_data.py
"""
import random

import requests

API_BASE = "http://localhost:8000"

# Roughly spread around a city center for a realistic-looking route
CENTER = (12.9716, 77.5946)
WASTE_TYPES = ["plastic", "organic", "recyclable", "hazardous"]

demo_bins = []
for i in range(1, 16):
    waste_type = random.choice(WASTE_TYPES)
    demo_bins.append({
        "bin_id": f"BIN-{i:03d}",
        "latitude": CENTER[0] + random.uniform(-0.03, 0.03),
        "longitude": CENTER[1] + random.uniform(-0.03, 0.03),
        "fill_percentage": random.randint(10, 100),
        "waste_type": waste_type,
        "is_hazardous": waste_type == "hazardous" and random.random() > 0.3,
        "capacity_liters": 240.0,
    })

if __name__ == "__main__":
    for bin_payload in demo_bins:
        r = requests.post(f"{API_BASE}/bins", json=bin_payload, timeout=10)
        r.raise_for_status()
        print(f"Seeded {bin_payload['bin_id']} "
              f"({bin_payload['waste_type']}, {bin_payload['fill_percentage']}% full)")
    print(f"\nDone — seeded {len(demo_bins)} bins. Open the Streamlit dashboard "
          f"and check the Route Optimizer / Analytics tabs.")
