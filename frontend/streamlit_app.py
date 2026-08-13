"""
Streamlit dashboard for the Smart Waste Management System.

Run with:
    streamlit run frontend/streamlit_app.py

Expects the FastAPI backend running at API_BASE (default localhost:8000).
"""
import os
import random

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_BASE = os.environ.get("API_BASE", "http://localhost:8000")

st.set_page_config(page_title="Smart Waste Management", page_icon="🌿", layout="wide")

# ------------------------------------------------------------------
# Design tokens — vibrant eco / green theme
# ------------------------------------------------------------------
BG = "#F4FBF3"
SURFACE = "#FFFFFF"
BORDER = "#DCEEDC"
TEXT = "#1F2A24"
TEXT_MUTED = "#6B7B70"
GREEN = "#16A34A"
GREEN_DARK = "#0E7A38"

WASTE_COLORS = {
    "plastic": "#3B82F6",
    "organic": "#22C55E",
    "recyclable": "#F59E0B",
    "hazardous": "#EF4444",
}
WASTE_ICONS = {
    "plastic": "🥤",
    "organic": "🍃",
    "recyclable": "♻️",
    "hazardous": "⚠️",
}

PLOTLY_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(color=TEXT, family="Poppins, sans-serif"),
        colorway=list(WASTE_COLORS.values()),
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
        yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
)

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@500;600;700&family=Poppins:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {{
    font-family: 'Poppins', sans-serif;
}}

.stApp {{
    background-color: {BG};
}}

/* Header */
.ops-header {{
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 10px 0 18px 0;
    margin-bottom: 8px;
}}
.ops-title {{
    font-family: 'Fredoka', sans-serif;
    font-weight: 700;
    font-size: 2.3rem;
    color: {GREEN_DARK};
    margin: 0;
}}
.ops-subtitle {{
    font-size: 0.9rem;
    color: {TEXT_MUTED};
}}

/* Tabs — pill style */
.stTabs [data-baseweb="tab-list"] {{
    gap: 6px;
    background: transparent;
    border-bottom: none;
}}
.stTabs [data-baseweb="tab"] {{
    font-family: 'Poppins', sans-serif;
    font-weight: 500;
    font-size: 0.9rem;
    color: {TEXT_MUTED};
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 999px;
    padding: 6px 18px;
}}
.stTabs [aria-selected="true"] {{
    color: white !important;
    background-color: {GREEN} !important;
    border-color: {GREEN} !important;
}}

h2, h3 {{
    font-family: 'Fredoka', sans-serif;
    color: {TEXT};
}}

/* Metric cards */
div[data-testid="stMetric"] {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 16px;
    padding: 16px 18px 12px 18px;
    box-shadow: 0 2px 10px rgba(22,163,74,0.06);
}}
div[data-testid="stMetric"] label {{
    font-size: 0.78rem !important;
    color: {TEXT_MUTED} !important;
}}
div[data-testid="stMetricValue"] {{
    font-family: 'Fredoka', sans-serif !important;
    color: {GREEN_DARK} !important;
}}

/* Prediction badge */
.predict-badge {{
    display: inline-flex;
    align-items: center;
    gap: 10px;
    padding: 12px 22px;
    border-radius: 999px;
    font-family: 'Fredoka', sans-serif;
    font-weight: 600;
    font-size: 1.35rem;
    color: white;
}}

/* Fill gauge — rounded pill, color reflects urgency not type */
.gauge-wrap {{
    font-size: 0.75rem;
    color: {TEXT_MUTED};
    margin-top: 4px;
}}
.gauge-track {{
    height: 12px;
    background: {BORDER};
    border-radius: 999px;
    overflow: hidden;
    margin: 4px 0 3px 0;
}}
.gauge-fill {{
    height: 100%;
    border-radius: 999px;
}}

/* Cards / containers */
div[data-testid="stForm"], div[data-testid="stDataFrame"] {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 16px;
    padding: 6px;
}}

hr {{ border-color: {BORDER}; }}

.stButton > button {{
    font-family: 'Poppins', sans-serif;
    font-weight: 500;
    border-radius: 999px;
    background-color: {GREEN};
    color: white;
    border: none;
}}
.stButton > button:hover {{
    background-color: {GREEN_DARK};
    color: white;
}}
</style>
""", unsafe_allow_html=True)


def urgency_color(pct: float) -> str:
    if pct >= 85:
        return "#EF4444"
    if pct >= 60:
        return "#F59E0B"
    return "#22C55E"


def gauge_bar(pct: float) -> str:
    pct = max(0, min(100, pct))
    return f"""
    <div class="gauge-wrap">
        <div class="gauge-track">
            <div class="gauge-fill" style="width:{pct}%; background:{urgency_color(pct)};"></div>
        </div>
        {pct:.0f}% full
    </div>
    """


def predict_badge(label: str) -> str:
    color = WASTE_COLORS.get(label, GREEN)
    icon = WASTE_ICONS.get(label, "🗑️")
    return f"""
    <div class="predict-badge" style="background:{color};">
        {icon} {label.upper()}
    </div>
    """


# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.markdown(f"""
<div class="ops-header">
    <div style="font-size:2.4rem;">🌿</div>
    <div>
        <div class="ops-title">Smart Waste Dashboard</div>
        <div class="ops-subtitle">Classify waste, plan routes, and track bins — all in one place</div>
    </div>
</div>
""", unsafe_allow_html=True)

tab_classify, tab_bins, tab_forecast, tab_routes, tab_reports, tab_analytics = st.tabs(
    ["📷 Classify Waste", "🗺️ Bins", "📈 Fill Forecast", "🚛 Route Optimizer",
     "🚨 Citizen Reports", "📊 Analytics"]
)

# ------------------------------------------------------------------
# Tab 1: Classify
# ------------------------------------------------------------------
with tab_classify:
    st.subheader("Upload an image to classify its waste type")
    uploaded = st.file_uploader("Image", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        col1, col2 = st.columns(2)
        with col1:
            st.image(uploaded, caption="Uploaded image", use_column_width=True)
        with col2:
            with st.spinner("Classifying..."):
                try:
                    resp = requests.post(
                        f"{API_BASE}/classify",
                        files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                        timeout=15,
                    )
                    resp.raise_for_status()
                    result = resp.json()
                    label = result["waste_type"]
                    conf = result["confidence"]
                    st.markdown(predict_badge(label), unsafe_allow_html=True)
                    st.write("")
                    st.metric("Confidence", f"{conf * 100:.1f}%")
                    st.caption(f"Model used: {result['model_used']}")
                except requests.exceptions.RequestException as e:
                    st.error(f"Could not reach API at {API_BASE}. Is the backend running? ({e})")

# ------------------------------------------------------------------
# Tab 2: Bins
# ------------------------------------------------------------------
with tab_bins:
    st.subheader("Register a bin")
    with st.form("bin_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            bin_id = st.text_input("Bin ID", value=f"BIN-{random.randint(100, 999)}")
            waste_type = st.selectbox("Waste type", list(WASTE_COLORS.keys()))
        with c2:
            lat = st.number_input("Latitude", value=12.9716, format="%.6f")
            lon = st.number_input("Longitude", value=77.5946, format="%.6f")
        with c3:
            fill_pct = st.slider("Fill %", 0, 100, 50)
            is_hazardous = st.checkbox("Hazardous material")
        submitted = st.form_submit_button("Save bin")
        if submitted:
            payload = {
                "bin_id": bin_id,
                "latitude": lat,
                "longitude": lon,
                "fill_percentage": fill_pct,
                "waste_type": waste_type,
                "is_hazardous": is_hazardous,
                "capacity_liters": 240.0,
            }
            try:
                r = requests.post(f"{API_BASE}/bins", json=payload, timeout=10)
                r.raise_for_status()
                st.success(f"Saved {bin_id}")
            except requests.exceptions.RequestException as e:
                st.error(f"Failed to save bin: {e}")

    st.divider()
    st.subheader("Current bins")
    try:
        bins = requests.get(f"{API_BASE}/bins", timeout=10).json()
        if bins:
            df = pd.DataFrame(bins)
            st.dataframe(
                df[["bin_id", "waste_type", "fill_percentage", "is_hazardous",
                    "latitude", "longitude"]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No bins registered yet — add one above.")
    except requests.exceptions.RequestException as e:
        st.error(f"Could not reach API at {API_BASE}. Is the backend running? ({e})")

# ------------------------------------------------------------------
# Tab: Fill Forecast
# ------------------------------------------------------------------
with tab_forecast:
    st.subheader("Predicted time-to-full per bin")
    st.caption(
        "Projects each bin's fill trend forward so collection can be "
        "scheduled before a bin overflows, not just after it's reported full."
    )
    try:
        bins = requests.get(f"{API_BASE}/bins", timeout=10).json()
        if not bins:
            st.info("No bins registered yet.")
        else:
            rows = []
            for b in bins:
                try:
                    fc = requests.get(
                        f"{API_BASE}/bins/{b['bin_id']}/forecast", timeout=10
                    ).json()
                    rows.append({
                        "bin_id": b["bin_id"],
                        "waste_type": b["waste_type"],
                        "current_fill_%": b["fill_percentage"],
                        "daily_rate_%/day": fc["predicted_daily_fill_rate"],
                        "days_to_full": fc["estimated_days_to_full"],
                        "basis": fc["basis"],
                    })
                except requests.exceptions.RequestException:
                    continue
            if rows:
                fc_df = pd.DataFrame(rows).sort_values("days_to_full")
                st.dataframe(fc_df, use_container_width=True, hide_index=True)
                urgent = fc_df[fc_df["days_to_full"] <= 2]
                if not urgent.empty:
                    st.warning(
                        f"{len(urgent)} bin(s) predicted to be full within 2 days: "
                        f"{', '.join(urgent['bin_id'].tolist())}"
                    )
    except requests.exceptions.RequestException as e:
        st.error(f"Could not reach API at {API_BASE}. Is the backend running? ({e})")

# ------------------------------------------------------------------
# Tab 3: Route optimizer
# ------------------------------------------------------------------
with tab_routes:
    st.subheader("Optimized collection route")
    capacity = st.slider("Truck capacity (liters)", 1000, 12000, 6000, step=500)
    if st.button("Generate route"):
        try:
            r = requests.get(
                f"{API_BASE}/routes/optimize",
                params={"truck_capacity_liters": capacity},
                timeout=15,
            )
            r.raise_for_status()
            plan = r.json()
            if plan["total_stops"] == 0:
                st.info("No bins currently need collection.")
            else:
                st.metric("Stops", plan["total_stops"])
                m1, m2, m3 = st.columns(3)
                m1.metric("Distance (km)", plan["estimated_distance_km"])
                m2.metric("Load used (L)", plan["load_used_liters"])
                m3.metric("Capacity (L)", plan["truck_capacity_liters"])

                st.markdown("**🌍 Environmental impact vs. an un-optimized route**")
                s1, s2, s3 = st.columns(3)
                s1.metric("Distance saved", f"{plan['distance_saved_km']} km",
                           delta=f"-{plan['distance_saved_km']} km")
                s2.metric("Fuel saved", f"{plan['fuel_saved_liters']} L")
                s3.metric("CO₂ avoided", f"{plan['co2_saved_kg']} kg")

                stops_df = pd.DataFrame(plan["stops"])
                st.dataframe(
                    stops_df[["order", "bin_id", "waste_type", "fill_percentage",
                              "priority_score"]],
                    use_container_width=True,
                    hide_index=True,
                )
                fig = px.scatter_mapbox(
                    stops_df, lat="latitude", lon="longitude",
                    color="waste_type", size="fill_percentage",
                    text="order", zoom=11, height=450,
                    color_discrete_map=WASTE_COLORS,
                    template=PLOTLY_TEMPLATE,
                )
                fig.update_layout(mapbox_style="open-street-map",
                                   margin=dict(l=0, r=0, t=0, b=0))
                st.plotly_chart(fig, use_container_width=True)
        except requests.exceptions.RequestException as e:
            st.error(f"Could not reach API at {API_BASE}. Is the backend running? ({e})")

# ------------------------------------------------------------------
# Tab: Citizen Reports
# ------------------------------------------------------------------
with tab_reports:
    st.subheader("Report illegal dumping / an overflowing bin")
    st.caption(
        "Anyone can submit a photo + location. It's auto-classified and "
        "queued for the collection team — no login required."
    )
    with st.form("report_form"):
        r_file = st.file_uploader("Photo", type=["jpg", "jpeg", "png"], key="report_upload")
        rc1, rc2 = st.columns(2)
        with rc1:
            r_lat = st.number_input("Latitude", value=12.9716, format="%.6f", key="r_lat")
        with rc2:
            r_lon = st.number_input("Longitude", value=77.5946, format="%.6f", key="r_lon")
        r_desc = st.text_area("Description (optional)")
        r_submit = st.form_submit_button("Submit report")
        if r_submit:
            if r_file is None:
                st.error("Please attach a photo.")
            else:
                try:
                    resp = requests.post(
                        f"{API_BASE}/reports",
                        data={"latitude": r_lat, "longitude": r_lon, "description": r_desc},
                        files={"file": (r_file.name, r_file.getvalue(), r_file.type)},
                        timeout=15,
                    )
                    resp.raise_for_status()
                    rr = resp.json()
                    st.success(
                        f"Report {rr['report_id']} submitted — classified as "
                        f"{rr['waste_type']} ({rr['confidence']*100:.0f}% confidence)"
                    )
                except requests.exceptions.RequestException as e:
                    st.error(f"Could not reach API at {API_BASE}. Is the backend running? ({e})")

    st.divider()
    st.subheader("Open reports")
    try:
        reports = requests.get(f"{API_BASE}/reports", timeout=10).json()
        if reports:
            rep_df = pd.DataFrame(reports)
            st.dataframe(
                rep_df[["report_id", "waste_type", "confidence", "status",
                        "latitude", "longitude", "submitted_at"]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No reports submitted yet.")
    except requests.exceptions.RequestException as e:
        st.error(f"Could not reach API at {API_BASE}. Is the backend running? ({e})")

# ------------------------------------------------------------------
# Tab 4: Analytics
# ------------------------------------------------------------------
with tab_analytics:
    st.subheader("System analytics")
    try:
        summary = requests.get(f"{API_BASE}/analytics/summary", timeout=10).json()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total bins", summary["total_bins"])
        c2.metric("Avg fill %", summary["average_fill_percentage"])
        c3.metric("Need collection (≥75%)", summary["bins_needing_collection"])
        c4.metric("Hazardous pending", summary["hazardous_bins_pending"])

        if summary["bins_by_type"]:
            type_df = pd.DataFrame(
                list(summary["bins_by_type"].items()), columns=["waste_type", "count"]
            )
            fig = px.pie(
                type_df, names="waste_type", values="count",
                color="waste_type", color_discrete_map=WASTE_COLORS,
                title="Bin distribution by waste type",
                template=PLOTLY_TEMPLATE,
                hole=0.45,
            )
            fig.update_traces(textfont_color=TEXT)
            st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Total collections logged: {summary['total_collections_logged']}")
    except requests.exceptions.RequestException as e:
        st.error(f"Could not reach API at {API_BASE}. Is the backend running? ({e})")