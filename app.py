"""
OjaPulse — Nigeria's Festive Food Price Forecaster
Consumer-ready interactive web app built on real WFP Nigeria market price data.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="OjaPulse — Nigerian Food Price Forecasts",
    page_icon="🧺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

# Brand palette — clean market emerald, warm gold, soft ivory, crisp ink
EMERALD = "#0B6E4F"
EMERALD_SOFT = "#E8F4EF"
PINE = "#102A20"
GOLD = "#C89600"
GOLD_SOFT = "#FFF8E1"
CRIMSON = "#B42318"
CRIMSON_SOFT = "#FEF3F2"
AMBER = "#B54708"
SLATE = "#52605A"
BORDER = "#E1E8E4"
CARD_BG = "#FFFFFF"

MONTH_NAMES = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}

st.markdown(
    f"""
    <style>
        /* Clean responsive shell */
        .main .block-container {{
            padding-top: 1.25rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }}
        header[data-testid="stHeader"] {{
            background: rgba(250, 249, 245, 0.85);
            backdrop-filter: blur(8px);
        }}

        /* Top navigation brand bar */
        .brand-bar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
            margin-bottom: 0.85rem;
        }}
        .brand-left {{
            display: flex;
            align-items: center;
            gap: 0.65rem;
        }}
        .brand-mark {{
            width: 38px;
            height: 38px;
            border-radius: 11px;
            background: linear-gradient(135deg, {PINE}, {EMERALD});
            color: #FFFFFF;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 1.2rem;
            box-shadow: 0 4px 12px rgba(11,110,79,0.22);
        }}
        .brand-name {{
            font-size: 1.32rem;
            font-weight: 800;
            color: {PINE};
            letter-spacing: -0.02em;
            line-height: 1.1;
        }}
        .brand-tag {{
            font-size: 0.78rem;
            color: {SLATE};
            font-weight: 500;
        }}
        .fresh-pill {{
            background: {EMERALD_SOFT};
            color: {EMERALD};
            border: 1px solid #C6E3D7;
            border-radius: 999px;
            padding: 0.28rem 0.78rem;
            font-size: 0.78rem;
            font-weight: 600;
        }}

        /* Hero card */
        .hero-box {{
            background: linear-gradient(125deg, {PINE} 0%, {EMERALD} 72%, #13845F 100%);
            color: #FFFFFF;
            padding: 1.85rem 2.1rem;
            border-radius: 18px;
            margin-bottom: 1.2rem;
            position: relative;
            overflow: hidden;
            box-shadow: 0 12px 30px rgba(16,42,32,0.14);
        }}
        .hero-box::after {{
            content: "";
            position: absolute;
            right: -60px;
            top: -60px;
            width: 240px;
            height: 240px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(253,230,138,0.18) 0%, rgba(253,230,138,0) 70%);
            pointer-events: none;
        }}
        .hero-title {{
            font-size: clamp(1.5rem, 3vw, 2.2rem);
            font-weight: 800;
            letter-spacing: -0.025em;
            margin: 0;
            line-height: 1.16;
            color: #FFFFFF;
        }}
        .hero-sub {{
            font-size: 0.98rem;
            color: #E2F2EB;
            margin-top: 0.55rem;
            margin-bottom: 1.05rem;
            max-width: 720px;
            line-height: 1.5;
        }}
        .hero-stats {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem;
        }}
        .hero-stat {{
            background: rgba(255,255,255,0.11);
            border: 1px solid rgba(255,255,255,0.18);
            border-radius: 10px;
            padding: 0.45rem 0.85rem;
            font-size: 0.82rem;
            color: #F4FAF7;
            font-weight: 500;
        }}
        .hero-stat b {{
            color: #FDE68A;
            font-weight: 700;
        }}

        /* Metric cards */
        .kpi-card {{
            background: {CARD_BG};
            border: 1px solid {BORDER};
            border-top: 3px solid {EMERALD};
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 10px rgba(16,42,32,0.035);
            height: 100%;
        }}
        .kpi-card.gold {{
            border-top-color: {GOLD};
        }}
        .kpi-card.alert {{
            border-top-color: {CRIMSON};
        }}
        .kpi-label {{
            font-size: 0.74rem;
            color: {SLATE};
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-size: 1.52rem;
            font-weight: 800;
            color: {PINE};
            letter-spacing: -0.02em;
            line-height: 1.22;
        }}
        .kpi-delta {{
            font-size: 0.82rem;
            font-weight: 600;
            margin-top: 0.3rem;
        }}

        /* Status pills */
        .badge-buy, .badge-normal, .badge-wait {{
            display: inline-block;
            border-radius: 999px;
            padding: 0.22rem 0.68rem;
            font-size: 0.84rem;
            font-weight: 700;
        }}
        .badge-buy {{
            background: {CRIMSON_SOFT};
            color: {CRIMSON};
            border: 1px solid #FECDCA;
        }}
        .badge-normal {{
            background: {GOLD_SOFT};
            color: {AMBER};
            border: 1px solid #FBE39E;
        }}
        .badge-wait {{
            background: #ECFDF3;
            color: #027A48;
            border: 1px solid #ABEFC6;
        }}

        /* Callout takeaway box */
        .takeaway-box {{
            background: {CARD_BG};
            border: 1px solid {BORDER};
            border-left: 4px solid {GOLD};
            border-radius: 10px;
            padding: 0.9rem 1.15rem;
            font-size: 0.91rem;
            color: {PINE};
            line-height: 1.5;
            margin: 0.65rem 0 1.1rem 0;
            box-shadow: 0 2px 6px rgba(16,42,32,0.025);
        }}
        .info-strip {{
            background: {EMERALD_SOFT};
            border-left: 4px solid {EMERALD};
            border-radius: 8px;
            padding: 0.72rem 1rem;
            font-size: 0.87rem;
            color: {PINE};
            margin: 0.4rem 0 1rem 0;
        }}

        /* Segmented pill tabs */
        .stTabs [data-baseweb="tab-list"] {{
            background: #EDF2EF;
            padding: 0.3rem;
            border-radius: 12px;
            gap: 0.25rem;
            margin-bottom: 0.75rem;
            border: 1px solid {BORDER};
        }}
        .stTabs [data-baseweb="tab"] {{
            background: transparent;
            border-radius: 9px;
            padding: 0.5rem 1.05rem;
            font-weight: 600;
            font-size: 0.9rem;
            color: {SLATE};
            border: none;
        }}
        .stTabs [aria-selected="true"] {{
            background: #FFFFFF !important;
            color: {PINE} !important;
            box-shadow: 0 2px 6px rgba(16,42,32,0.08);
        }}
        .stTabs [data-baseweb="tab-highlight"] {{
            display: none;
        }}

        /* Footer */
        .app-footer {{
            margin-top: 2.2rem;
            padding-top: 1.1rem;
            border-top: 1px solid {BORDER};
            color: {SLATE};
            font-size: 0.81rem;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 0.6rem;
        }}
        .app-footer a {{
            color: {EMERALD};
            font-weight: 600;
            text-decoration: none;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_artifacts() -> dict:
    with open(ARTIFACTS_DIR / "metrics_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    return {
        "summary": summary,
        "monthly": pd.read_csv(ARTIFACTS_DIR / "monthly_history.csv", parse_dates=["date"]),
        "fuel": pd.read_csv(ARTIFACTS_DIR / "fuel_history.csv", parse_dates=["date"]),
        "forecasts": pd.read_csv(ARTIFACTS_DIR / "forecasts_dec2026_feb2027.csv", parse_dates=["date"]),
        "season_comm": pd.read_csv(ARTIFACTS_DIR / "seasonality_commodity_month.csv"),
        "dec_state": pd.read_csv(ARTIFACTS_DIR / "december_spikes_by_state.csv"),
        "feat_imp": pd.read_csv(ARTIFACTS_DIR / "feature_importance.csv"),
        "slice_comm": pd.read_csv(ARTIFACTS_DIR / "slice_error_commodity.csv"),
        "slice_state": pd.read_csv(ARTIFACTS_DIR / "slice_error_state.csv"),
        "slice_month": pd.read_csv(ARTIFACTS_DIR / "slice_error_month.csv"),
        "test_preds": pd.read_csv(ARTIFACTS_DIR / "test_predictions_2026.csv", parse_dates=["date"]),
        "latest_mkt": pd.read_csv(ARTIFACTS_DIR / "latest_market_snapshot.csv"),
        "nbs_nat": (
            pd.read_csv(ARTIFACTS_DIR / "nbs_national_monthly.csv", parse_dates=["date"])
            if (ARTIFACTS_DIR / "nbs_national_monthly.csv").exists()
            else pd.DataFrame()
        ),
        "nbs_zone": (
            pd.read_csv(ARTIFACTS_DIR / "nbs_zonal_monthly.csv", parse_dates=["date"])
            if (ARTIFACTS_DIR / "nbs_zonal_monthly.csv").exists()
            else pd.DataFrame()
        ),
    }


ZONE_STATES_HINT = {
    "South West": "Lagos, Oyo, Ogun, Osun, Ondo, Ekiti",
    "South East": "Enugu, Anambra, Abia, Imo, Ebonyi",
    "South South": "Rivers, Delta, Edo, Akwa Ibom, Cross River, Bayelsa",
    "North Central": "FCT Abuja, Kwara, Benue, Kogi, Niger, Nasarawa, Plateau",
    "North West": "Kano, Kaduna, Katsina, Sokoto, Kebbi, Zamfara, Jigawa",
    "North East": "Borno, Yobe, Adamawa, Bauchi, Gombe, Taraba",
}


def naira(val: float) -> str:
    return f"₦{val:,.0f}"


def kpi_card(label: str, value: str, delta_html: str = "", variant: str = "") -> str:
    cls = f"kpi-card {variant}".strip()
    return f"""
    <div class="{cls}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-delta">{delta_html}</div>
    </div>
    """


def classify_action(pct_change: float) -> tuple[str, str]:
    if pct_change >= 3.0:
        return "Buy Early", "badge-buy"
    if pct_change <= -2.0:
        return "Wait / Flexible", "badge-wait"
    return "Normal Shift", "badge-normal"


def style_plotly(fig: go.Figure, height: int = 410) -> go.Figure:
    fig.update_layout(
        height=height,
        template="plotly_white",
        font=dict(family="Inter, -apple-system, sans-serif", color=PINE, size=12.5),
        title_font=dict(size=14.5, color=PINE),
        margin=dict(l=16, r=16, t=48, b=16),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=BORDER, font_color=PINE),
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER)
    fig.update_yaxes(gridcolor="#F1F5F3", linecolor=BORDER, zerolinecolor=BORDER)
    return fig


if not (ARTIFACTS_DIR / "metrics_summary.json").exists():
    st.error("Forecast artifacts not found. Run `python src/train_pipeline.py` to generate them.")
    st.stop()

data = load_artifacts()
summary = data["summary"]
monthly = data["monthly"]
fuel = data["fuel"]
forecasts = data["forecasts"]
season_comm = data["season_comm"]
dec_state = data["dec_state"]
feat_imp = data["feat_imp"]
slice_comm = data["slice_comm"]
slice_state = data["slice_state"]
slice_month = data["slice_month"]
test_preds = data["test_preds"]
latest_mkt = data["latest_mkt"]
nbs_nat = data["nbs_nat"]
nbs_zone = data["nbs_zone"]
has_nbs = not nbs_nat.empty and not nbs_zone.empty

audit = summary["audit"]
champ_name = summary["champion_model"]
champ_entry = next(r for r in summary["model_comparison"] if r["model"] == champ_name)
cal_info = summary["interval_calibration"]
f_sum = summary["forecast_summary"]

# Optional minimal sidebar for quick reference
with st.sidebar:
    st.markdown("### 🧺 **OjaPulse**")
    st.caption("Market price forecasts & seasonal insights for Nigerian households, caterers, and vendors.")
    st.divider()
    st.markdown("**Data Coverage**")
    st.markdown(
        f"- **Live ML forecasts (Dec 2026–Feb 2027):** {len(audit['states_2026'])} states ({', '.join(audit['states_2026'])}) · {audit['markets_2026_nov']} active WFP markets\n"
        f"- **Regional snapshot (NBS, May 2026):** All **6 geopolitical zones** (36 states + FCT summary · 42 items)\n"
        f"- **Historical seasonality (2014–2026):** {len(audit['states_all_retail'])} Nigerian states (WFP)\n"
        f"- **Latest WFP update:** {f_sum['latest_observed_date']}\n"
        f"- **Sources:** [WFP Nigeria (HDX)]({summary['data_url']}) · NBS *Selected Food Price Watch*"
    )
    st.divider()
    st.markdown("**Forecast Accuracy**")
    st.markdown(
        f"- **Model:** `{champ_name}`\n"
        f"- **Median error (2026):** `{champ_entry['test']['mdape_pct']:.1f}%`\n"
        f"- **Mean error (MAPE):** `{champ_entry['test']['mape_pct']:.1f}%`\n"
        f"- **80% range hit rate:** `{cal_info['test_calibrated_coverage_pct']:.1f}%`"
    )
    st.divider()
    st.caption(
        "Estimates are probabilistic forecasts derived from historical WFP retail data, "
        "not official market quotes or financial advice."
    )

# Clean Brand Bar
st.markdown(
    f"""
    <div class="brand-bar">
        <div class="brand-left">
            <span class="brand-mark">🧺</span>
            <div>
                <div class="brand-name">OjaPulse</div>
                <div class="brand-tag">Smart food-price foresight for Nigerian markets</div>
            </div>
        </div>
        <span class="fresh-pill">Updated {f_sum['latest_observed_date']} · {audit['raw_rows']:,} real records</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# Clean Product Hero
st.markdown(
    f"""
    <div class="hero-box">
        <h1 class="hero-title">Know Which Food Prices May Spike Before You Shop</h1>
        <p class="hero-sub">
            Track real retail staple prices across Nigeria, spot festive-season price jumps early,
            and budget your household basket with calibrated <b>December 2026 – February 2027</b> forecast ranges.
        </p>
        <div class="hero-stats">
            <div class="hero-stat"><b>{f_sum['active_dec_2026_series']}</b> live WFP forecasts ({', '.join(audit['states_2026'])})</div>
            <div class="hero-stat"><b>{f_sum['dec_2026_buy_early_count']}</b> staples flagged <b>Buy Early</b></div>
            <div class="hero-stat"><b>6 zones</b> · 42 NBS items (36 states + FCT)</div>
            <div class="hero-stat"><b>{len(audit['states_all_retail'])}</b> states in seasonality history</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Mobile-friendly concise tabs
tab_forecast, tab_basket, tab_regions, tab_seasonal, tab_ml = st.tabs(
    ["Forecast", "Basket Budget", "Nigeria Regions", "Seasonality", "Model Lab"]
)

# ==============================================================================
# TAB 1: FORECAST
# ==============================================================================
with tab_forecast:
    dec_all = forecasts[forecasts["date"] == forecasts["date"].min()].copy()
    active_states = sorted(dec_all["admin1"].unique().tolist())

    c1, c2, c3 = st.columns([1.15, 2.0, 1.05])
    with c1:
        sel_state = st.selectbox("State (live Nov 2026 feed)", active_states, index=0)
    avail_comms = sorted(dec_all[dec_all["admin1"] == sel_state]["commodity"].unique().tolist())
    default_idx = avail_comms.index("Rice (local)") if "Rice (local)" in avail_comms else 0
    with c2:
        sel_comm = st.selectbox("Staple item", avail_comms, index=default_idx)
    with c3:
        lookback = st.radio("Window", ["2Y", "4Y", "All"], horizontal=True, index=0)

    hist_s = monthly[(monthly["admin1"] == sel_state) & (monthly["commodity"] == sel_comm)].sort_values("date").copy()
    fcst_s = forecasts[(forecasts["admin1"] == sel_state) & (forecasts["commodity"] == sel_comm)].sort_values("date").copy()
    dec_row = fcst_s.iloc[0]
    unit_lbl = str(dec_row["unit"])
    nov_price = float(dec_row["nov_2026_price"])
    dec_pred = float(dec_row["pred_price"])
    dec_p10 = float(dec_row["p10_price"])
    dec_p90 = float(dec_row["p90_price"])
    dec_pct = float(dec_row["change_vs_nov_pct"])
    action_txt, action_cls = classify_action(dec_pct)
    card_var = "alert" if dec_pct >= 3.0 else ("gold" if dec_pct > -2.0 else "")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            kpi_card(
                "Nov 2026 Price",
                naira(nov_price),
                f"<span style='color:{SLATE};'>Per {unit_lbl} · state median</span>",
            ),
            unsafe_allow_html=True,
        )
    with k2:
        d_color = CRIMSON if dec_pct >= 2.0 else (EMERALD if dec_pct <= -2.0 else AMBER)
        st.markdown(
            kpi_card(
                "Dec 2026 Forecast",
                naira(dec_pred),
                f"<span style='color:{d_color};'>{dec_pct:+.1f}% vs last month</span>",
                variant=card_var,
            ),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            kpi_card(
                "Likely Price Range",
                f"{naira(dec_p10)} – {naira(dec_p90)}",
                f"<span style='color:{SLATE};'>80% calibrated interval</span>",
                variant="gold",
            ),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            kpi_card(
                "Buying Guidance",
                f"<span class='{action_cls}'>{action_txt}</span>",
                f"<span style='color:{SLATE};'>{dec_row['category']}</span>",
                variant=card_var,
            ),
            unsafe_allow_html=True,
        )

    # Shareable plain-English insight strip
    if dec_pct >= 3.0:
        msg = (
            f"Prices for <b>{sel_comm} ({unit_lbl})</b> in <b>{sel_state}</b> are projected to rise from "
            f"<b>{naira(nov_price)}</b> to about <b>{naira(dec_pred)} ({dec_pct:+.1f}%)</b> in December 2026 "
            f"(upper estimate <b>{naira(dec_p90)}</b>). Stocking up early could save ~<b>{naira(dec_pred - nov_price)}</b> per unit."
        )
    elif dec_pct <= -2.0:
        msg = (
            f"<b>{sel_comm} ({unit_lbl})</b> in <b>{sel_state}</b> shows softening pressure, projected around "
            f"<b>{naira(dec_pred)} ({dec_pct:+.1f}%)</b> vs. <b>{naira(nov_price)}</b> in November. Buying as needed looks comfortable."
        )
    else:
        msg = (
            f"<b>{sel_comm} ({unit_lbl})</b> in <b>{sel_state}</b> is projected to stay relatively steady near "
            f"<b>{naira(dec_pred)} ({dec_pct:+.1f}%)</b> in December, within a likely range of <b>{naira(dec_p10)}–{naira(dec_p90)}</b>."
        )
    st.markdown(f"<div class='takeaway-box'>{msg}</div>", unsafe_allow_html=True)

    # Chart window
    if lookback == "2Y":
        hist_plot = hist_s[hist_s["date"] >= hist_s["date"].max() - pd.DateOffset(years=2)].copy()
    elif lookback == "4Y":
        hist_plot = hist_s[hist_s["date"] >= hist_s["date"].max() - pd.DateOffset(years=4)].copy()
    else:
        hist_plot = hist_s.copy()

    anchor_date = hist_plot["date"].iloc[-1]
    anchor_price = float(hist_plot["price"].iloc[-1])
    fc_dates = [anchor_date] + fcst_s["date"].tolist()
    fc_p50 = [anchor_price] + fcst_s["pred_price"].tolist()
    fc_p10 = [anchor_price] + fcst_s["p10_price"].tolist()
    fc_p90 = [anchor_price] + fcst_s["p90_price"].tolist()

    fig = go.Figure()
    for dm in hist_plot[hist_plot["date"].dt.month == 12]["date"].tolist():
        fig.add_vrect(
            x0=dm - pd.Timedelta(days=14),
            x1=dm + pd.Timedelta(days=14),
            fillcolor="rgba(200,150,0,0.08)",
            line_width=0,
            layer="below",
        )
    fig.add_vrect(
        x0=anchor_date,
        x1=fcst_s["date"].max() + pd.Timedelta(days=12),
        fillcolor="rgba(11,110,79,0.055)",
        line_width=0,
        layer="below",
    )
    fig.add_trace(
        go.Scatter(
            x=fc_dates + fc_dates[::-1],
            y=fc_p90 + fc_p10[::-1],
            fill="toself",
            fillcolor="rgba(11,110,79,0.16)",
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name="Likely range (80%)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hist_plot["date"],
            y=hist_plot["price"],
            mode="lines+markers",
            line=dict(color=PINE, width=2.5),
            marker=dict(size=4.5, color=PINE),
            name="Actual price",
            hovertemplate="%{x|%b %Y}: ₦%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc_dates,
            y=fc_p50,
            mode="lines+markers",
            line=dict(color=GOLD, width=3, dash="dash"),
            marker=dict(size=8.5, color=GOLD, line=dict(width=1.5, color=PINE)),
            name="Forecast",
            hovertemplate="%{x|%b %Y}: ₦%{y:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"{sel_comm} ({unit_lbl}) · {sel_state} State",
        yaxis_title=f"Price (₦ / {unit_lbl})",
        xaxis_title="",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(style_plotly(fig, height=405), width="stretch")
    st.caption("Gold bands highlight past December months; the shaded green zone shows the 3-month forecast window.")

    col_l, col_r = st.columns([1.05, 1.15])
    with col_l:
        st.markdown("#### 3-Month Price Outlook")
        outlook = fcst_s[["date", "p10_price", "pred_price", "p90_price", "change_vs_nov_pct"]].copy()
        outlook["Month"] = outlook["date"].dt.strftime("%b %Y")
        outlook["Low (P10)"] = outlook["p10_price"].map(naira)
        outlook["Forecast"] = outlook["pred_price"].map(naira)
        outlook["High (P90)"] = outlook["p90_price"].map(naira)
        outlook["vs Nov"] = outlook["change_vs_nov_pct"].map(lambda x: f"{x:+.1f}%")
        st.dataframe(
            outlook[["Month", "Low (P10)", "Forecast", "High (P90)", "vs Nov"]],
            hide_index=True,
            width="stretch",
        )
        h_dec = dec_state[(dec_state["admin1"] == sel_state) & (dec_state["commodity"] == sel_comm)]
        if not h_dec.empty:
            r = h_dec.iloc[0]
            st.markdown(
                f"<div class='info-strip'><b>Past Decembers ({sel_state}, {sel_comm}):</b> "
                f"Median Nov→Dec shift of <b>{r['med_dec_mom_pct']:+.1f}%</b> across <b>{int(r['dec_years'])} years</b> "
                f"(rose in <b>{r['pct_years_increased']:.0f}%</b> of Decembers).</div>",
                unsafe_allow_html=True,
            )

    with col_r:
        st.markdown(f"#### Cheapest vs. Priciest Markets (Nov 2026)")
        mkt_sub = latest_mkt[
            (latest_mkt["admin1"] == sel_state) & (latest_mkt["commodity"] == sel_comm)
        ].sort_values("price")
        if not mkt_sub.empty:
            fig_mkt = px.bar(
                mkt_sub,
                x="price",
                y="market",
                orientation="h",
                color="price",
                color_continuous_scale=["#0B6E4F", "#C89600", "#B42318"],
                text=mkt_sub["price"].map(lambda v: f"₦{v:,.0f}"),
            )
            fig_mkt.update_traces(textposition="outside", cliponaxis=False)
            fig_mkt.update_layout(
                coloraxis_showscale=False,
                xaxis_title=f"Observed Price (₦ / {unit_lbl})",
                yaxis_title="",
                title=f"Market spread for {sel_comm} in {sel_state}",
            )
            st.plotly_chart(style_plotly(fig_mkt, height=300), width="stretch")

    st.markdown(f"#### Festive Price Radar — {sel_state} State (Dec 2026 vs Nov 2026)")
    state_dec = dec_all[dec_all["admin1"] == sel_state].sort_values("change_vs_nov_pct", ascending=False).copy()
    state_dec["Guidance"] = state_dec["change_vs_nov_pct"].map(lambda x: classify_action(x)[0])

    sc1, sc2 = st.columns(2)
    with sc1:
        st.markdown("**Biggest Expected Increases**")
        top6 = state_dec.head(6).copy()
        top6["Nov"] = top6["nov_2026_price"].map(naira)
        top6["Dec Est."] = top6["pred_price"].map(naira)
        top6["Shift"] = top6["change_vs_nov_pct"].map(lambda v: f"{v:+.1f}%")
        st.dataframe(
            top6[["commodity", "unit", "Nov", "Dec Est.", "Shift", "Guidance"]].rename(
                columns={"commodity": "Item", "unit": "Unit"}
            ),
            hide_index=True,
            width="stretch",
        )
    with sc2:
        st.markdown("**Most Stable / Softening Items**")
        bot6 = state_dec.tail(6).sort_values("change_vs_nov_pct").copy()
        bot6["Nov"] = bot6["nov_2026_price"].map(naira)
        bot6["Dec Est."] = bot6["pred_price"].map(naira)
        bot6["Shift"] = bot6["change_vs_nov_pct"].map(lambda v: f"{v:+.1f}%")
        st.dataframe(
            bot6[["commodity", "unit", "Nov", "Dec Est.", "Shift", "Guidance"]].rename(
                columns={"commodity": "Item", "unit": "Unit"}
            ),
            hide_index=True,
            width="stretch",
        )

    st.caption(
        "Live Nov→Dec 2026 forecasts cover **Borno and Yobe** (active late-2026 WFP feed). "
        "See **Nigeria Regions** for all **6 geopolitical zones (36 states + FCT)** via NBS, and **Seasonality** for 14-state historical December shifts."
    )


# ==============================================================================
# TAB 2: BASKET BUDGET
# ==============================================================================
with tab_basket:
    st.markdown("### Build Your Festive Shopping Budget")
    st.caption(
        "Compare buying your staple list at **Nov 2026 prices** versus **projected Dec 2026 prices**, with a cautious upper buffer."
    )

    b1, b2 = st.columns([1.15, 2.0])
    with b1:
        b_state = st.selectbox("State", active_states, index=0, key="basket_state")
    with b2:
        preset = st.radio(
            "Household size",
            ["Small (2–3)", "Family (4–6)", "Hosting (8+)"],
            horizontal=True,
            index=1,
        )

    mult = {"Small (2–3)": 1, "Family (4–6)": 2, "Hosting (8+)": 4}[preset]
    default_items = {
        "Rice (local)": 2 * mult,
        "Beans (red)": 1 * mult,
        "Yam": 2 * mult,
        "Tomatoes": 2 * mult,
        "Onions": 2 * mult,
        "Oil (palm)": 1 * mult,
        "Oil (vegetable)": 1 * mult,
        "Meat (beef)": 1 * mult,
        "Eggs": 1 if mult <= 2 else 2,
        "Seasoning (maggi cube)": 1,
    }

    b_df = dec_all[dec_all["admin1"] == b_state].sort_values("commodity").copy()
    picked = st.multiselect(
        "Items in your basket",
        options=b_df["commodity"].tolist(),
        default=[c for c in default_items if c in b_df["commodity"].values],
    )

    if not picked:
        st.info("Pick at least one item above to calculate your basket budget.")
    else:
        with st.expander("Adjust unit quantities", expanded=True):
            qty_map = {}
            cols_q = st.columns(4)
            for i, item in enumerate(picked):
                unit_i = b_df.loc[b_df["commodity"] == item, "unit"].iloc[0]
                with cols_q[i % 4]:
                    qty_map[item] = st.number_input(
                        f"{item} ({unit_i})",
                        min_value=0,
                        max_value=50,
                        value=int(default_items.get(item, 1)),
                        step=1,
                        key=f"qty_{b_state}_{item}",
                    )

        calc = b_df[b_df["commodity"].isin(picked)].copy()
        calc["qty"] = calc["commodity"].map(qty_map)
        calc = calc[calc["qty"] > 0].copy()

        if calc.empty:
            st.warning("Set quantity above 0 for at least one item.")
        else:
            calc["nov_total"] = calc["qty"] * calc["nov_2026_price"]
            calc["dec_p50_total"] = calc["qty"] * calc["pred_price"]
            calc["dec_p90_total"] = calc["qty"] * calc["p90_price"]
            calc["early_saving"] = np.maximum(0.0, calc["dec_p50_total"] - calc["nov_total"])

            tot_nov = float(calc["nov_total"].sum())
            tot_p50 = float(calc["dec_p50_total"].sum())
            tot_p90 = float(calc["dec_p90_total"].sum())
            tot_pct = (tot_p50 / tot_nov - 1.0) * 100.0 if tot_nov > 0 else 0.0
            tot_save = float(calc["early_saving"].sum())

            bk1, bk2, bk3, bk4 = st.columns(4)
            with bk1:
                st.markdown(kpi_card("Buy-Now Total (Nov)", naira(tot_nov), "Current market baseline"), unsafe_allow_html=True)
            with bk2:
                d_col = CRIMSON if tot_pct >= 1.5 else EMERALD
                st.markdown(
                    kpi_card(
                        "Projected Dec Total",
                        naira(tot_p50),
                        f"<span style='color:{d_col};'>{tot_pct:+.1f}% ({naira(abs(tot_p50 - tot_nov))} {'higher' if tot_p50 >= tot_nov else 'lower'})</span>",
                        variant="gold",
                    ),
                    unsafe_allow_html=True,
                )
            with bk3:
                st.markdown(kpi_card("Safe Budget Buffer", naira(tot_p90), "Upper 80% estimate (P90)", variant="alert"), unsafe_allow_html=True)
            with bk4:
                st.markdown(kpi_card("Early-Buy Savings", naira(tot_save), "On items forecast to rise"), unsafe_allow_html=True)

            calc_plot = calc.sort_values("dec_p50_total", ascending=True)
            fig_b = go.Figure()
            fig_b.add_trace(
                go.Bar(y=calc_plot["commodity"], x=calc_plot["nov_total"], name="Nov Actual", orientation="h", marker_color=PINE)
            )
            fig_b.add_trace(
                go.Bar(y=calc_plot["commodity"], x=calc_plot["dec_p50_total"], name="Dec Forecast", orientation="h", marker_color=GOLD)
            )
            fig_b.update_layout(
                barmode="group",
                title=f"Estimated Basket Breakdown — {b_state} ({preset})",
                xaxis_title="Cost (₦)",
                yaxis_title="",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(style_plotly(fig_b, height=max(360, len(calc_plot) * 34)), width="stretch")

            export_df = calc[
                ["commodity", "unit", "qty", "nov_2026_price", "pred_price", "p90_price", "nov_total", "dec_p50_total", "change_vs_nov_pct"]
            ].copy()
            export_df["Guidance"] = export_df["change_vs_nov_pct"].map(lambda x: classify_action(x)[0])
            export_df = export_df.rename(
                columns={
                    "commodity": "Item",
                    "unit": "Unit",
                    "qty": "Qty",
                    "nov_2026_price": "Nov_Unit_NGN",
                    "pred_price": "Dec_Est_Unit_NGN",
                    "p90_price": "Dec_P90_Unit_NGN",
                    "nov_total": "Nov_Total_NGN",
                    "dec_p50_total": "Dec_Est_Total_NGN",
                    "change_vs_nov_pct": "Shift_Pct",
                }
            )
            st.dataframe(export_df, hide_index=True, width="stretch")
            st.download_button(
                "Download Shopping Plan (CSV)",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name=f"ojapulse_basket_{b_state.lower()}_dec2026.csv",
                mime="text/csv",
                type="primary",
            )


# ==============================================================================
# TAB 3: NIGERIA REGIONS (NBS 6-ZONE & NATIONAL SNAPSHOT)
# ==============================================================================
with tab_regions:
    st.markdown("### All 6 Nigerian Geopolitical Zones — Official NBS Benchmark")
    if not has_nbs:
        st.info("NBS regional dataset not found. Run `python src/fetch_nbs_zones.py` to populate it.")
    else:
        nbs_latest_dt = nbs_nat["date"].max()
        nbs_latest_lbl = nbs_latest_dt.strftime("%B %Y")
        st.markdown(
            f"<div class='info-strip'>Source: <b>NBS Selected Food Price Watch</b> (via public mirror) covering <b>all 36 states + FCT</b> grouped into 6 geopolitical zones. "
            f"Latest available NBS mirror release: <b>{nbs_latest_lbl}</b> ({nbs_nat['date'].nunique()} monthly snapshots, Nov 2024–{nbs_latest_dt.strftime('%b %Y')}). "
            f"Kept separate from live Nov→Dec 2026 WFP forecasts for strict data freshness honesty.</div>",
            unsafe_allow_html=True,
        )

        nat_latest = nbs_nat[nbs_nat["date"] == nbs_latest_dt].copy()
        zone_latest = nbs_zone[nbs_zone["date"] == nbs_latest_dt].copy()
        zone_opts = sorted(zone_latest["zone"].unique().tolist())
        item_opts = sorted(nat_latest["item"].unique().tolist())
        default_item_idx = item_opts.index("Beans Brown") if "Beans Brown" in item_opts else (item_opts.index("Beef Boneless") if "Beef Boneless" in item_opts else 0)

        rc1, rc2 = st.columns([1.2, 1.8])
        with rc1:
            sel_zone = st.selectbox("Your geopolitical zone", zone_opts, index=zone_opts.index("South West") if "South West" in zone_opts else 0)
        with rc2:
            sel_nbs_item = st.selectbox("Food item (42 NBS staples)", item_opts, index=default_item_idx)
        st.caption(f"**{sel_zone} states:** {ZONE_STATES_HINT.get(sel_zone, '')}")

        it_nat = nat_latest[nat_latest["item"] == sel_nbs_item].iloc[0]
        it_zones = zone_latest[zone_latest["item"] == sel_nbs_item].sort_values("price")
        it_sel_z = it_zones[it_zones["zone"] == sel_zone]
        nat_p = float(it_nat["national_price"])
        z_p = float(it_sel_z["price"].iloc[0]) if not it_sel_z.empty else float("nan")
        z_diff_pct = (z_p / nat_p - 1.0) * 100.0 if np.isfinite(z_p) and nat_p > 0 else 0.0
        mom_v = it_nat["mom_pct"]
        yoy_v = it_nat["yoy_pct"]

        rk1, rk2, rk3, rk4 = st.columns(4)
        with rk1:
            yoy_txt = f"{yoy_v:+.1f}% YoY" if pd.notna(yoy_v) else "National average"
            mom_txt = f"{mom_v:+.1f}% MoM · " if pd.notna(mom_v) else ""
            st.markdown(kpi_card(f"National Avg ({nbs_latest_dt.strftime('%b %Y')})", naira(nat_p), f"<span style='color:{SLATE};'>{mom_txt}{yoy_txt}</span>"), unsafe_allow_html=True)
        with rk2:
            dc = CRIMSON if z_diff_pct >= 5 else (EMERALD if z_diff_pct <= -5 else AMBER)
            st.markdown(
                kpi_card(
                    f"{sel_zone} Avg",
                    naira(z_p) if np.isfinite(z_p) else "N/A",
                    f"<span style='color:{dc};'>{z_diff_pct:+.1f}% vs national avg</span>",
                    variant="gold",
                ),
                unsafe_allow_html=True,
            )
        with rk3:
            st.markdown(kpi_card("Priciest State (NBS)", str(it_nat["highest_state"] or "—"), f"<span style='color:{CRIMSON};'>Highest reported</span>", variant="alert"), unsafe_allow_html=True)
        with rk4:
            st.markdown(kpi_card("Cheapest State (NBS)", str(it_nat["lowest_state"] or "—"), f"<span style='color:{EMERALD};'>Lowest reported</span>"), unsafe_allow_html=True)

        rg1, rg2 = st.columns([1.05, 1.15])
        with rg1:
            if not it_zones.empty:
                z_colors = [GOLD if z == sel_zone else (EMERALD if i == 0 else (CRIMSON if i == len(it_zones) - 1 else "#6B8F80")) for i, z in enumerate(it_zones["zone"])]
                fig_z = go.Figure(
                    go.Bar(
                        x=it_zones["price"],
                        y=it_zones["zone"],
                        orientation="h",
                        marker_color=z_colors,
                        text=[f"₦{v:,.0f}" for v in it_zones["price"]],
                        textposition="outside",
                        cliponaxis=False,
                    )
                )
                fig_z.add_vline(x=nat_p, line_dash="dash", line_color=PINE, line_width=1.8, annotation_text="National Avg", annotation_position="top")
                fig_z.update_layout(
                    title=f"Price by Zone — {sel_nbs_item} ({nbs_latest_lbl})",
                    xaxis_title="Average Retail Price (₦)",
                    yaxis_title="",
                )
                st.plotly_chart(style_plotly(fig_z, height=360), width="stretch")

        with rg2:
            item_key_sel = str(it_nat["item_key"])
            tr_nat = nbs_nat[nbs_nat["item_key"] == item_key_sel].sort_values("date")
            tr_zone = nbs_zone[(nbs_zone["item_key"] == item_key_sel) & (nbs_zone["zone"] == sel_zone)].sort_values("date")
            fig_tr = go.Figure()
            if not tr_nat.empty:
                fig_tr.add_trace(
                    go.Scatter(
                        x=tr_nat["date"],
                        y=tr_nat["national_price"],
                        mode="lines+markers",
                        name="National Avg",
                        line=dict(color=PINE, width=2.4),
                        hovertemplate="%{x|%b %Y}: ₦%{y:,.0f}<extra></extra>",
                    )
                )
            if not tr_zone.empty:
                fig_tr.add_trace(
                    go.Scatter(
                        x=tr_zone["date"],
                        y=tr_zone["price"],
                        mode="lines+markers",
                        name=f"{sel_zone}",
                        line=dict(color=GOLD, width=2.6, dash="dash"),
                        hovertemplate="%{x|%b %Y}: ₦%{y:,.0f}<extra></extra>",
                    )
                )
            fig_tr.update_layout(
                title=f"NBS Price Trend — {sel_nbs_item}",
                yaxis_title="Average Price (₦)",
                xaxis_title="",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(style_plotly(fig_tr, height=360), width="stretch")

        st.markdown(f"#### All {len(nat_latest)} NBS Staples — {sel_zone} vs. National ({nbs_latest_lbl})")
        z_tbl = nat_latest[["item", "item_key", "national_price", "mom_pct", "yoy_pct", "highest_state", "lowest_state"]].merge(
            zone_latest[zone_latest["zone"] == sel_zone][["item_key", "price"]].rename(columns={"price": "zone_price"}),
            on="item_key",
            how="left",
        )
        z_tbl["vs_nat_pct"] = (z_tbl["zone_price"] / z_tbl["national_price"] - 1.0) * 100.0
        tbl_show = pd.DataFrame(
            {
                "Food Item": z_tbl["item"],
                f"{sel_zone} (₦)": z_tbl["zone_price"].round(0),
                "National Avg (₦)": z_tbl["national_price"].round(0),
                "vs National (%)": z_tbl["vs_nat_pct"].round(1),
                "MoM (%)": z_tbl["mom_pct"].round(1),
                "YoY (%)": z_tbl["yoy_pct"].round(1),
                "Highest State": z_tbl["highest_state"],
                "Lowest State": z_tbl["lowest_state"],
            }
        ).sort_values("Food Item")
        st.dataframe(tbl_show, hide_index=True, width="stretch")
        st.download_button(
            f"Download {sel_zone} NBS Price Table (CSV)",
            data=tbl_show.to_csv(index=False).encode("utf-8"),
            file_name=f"ojapulse_nbs_{sel_zone.lower().replace(' ', '_')}_{nbs_latest_dt.strftime('%Y_%m')}.csv",
            mime="text/csv",
        )


# ==============================================================================
# TAB 4: SEASONALITY (14 NIGERIAN STATES + PETROL DRIVER)
# ==============================================================================
with tab_seasonal:
    st.markdown("### Seasonal Food Price Patterns Across Nigeria")
    st.markdown(
        f"<div class='info-strip'>Analyzes <b>{len(audit['states_all_retail'])} Nigerian states</b> ({audit['date_min'][:4]}–Nov 2026), removing each year's overall inflation to reveal true seasonal harvest dips and holiday spikes.</div>",
        unsafe_allow_html=True,
    )

    core_order = season_comm.groupby("commodity")["n_obs"].sum().sort_values(ascending=False).head(20).index.tolist()
    hm_pivot = (
        season_comm[season_comm["commodity"].isin(core_order)]
        .pivot(index="commodity", columns="month", values="median_excess_pct")
        .reindex(columns=list(range(1, 13)))
    )
    hm_pivot.columns = [MONTH_NAMES[m] for m in hm_pivot.columns]
    hm_pivot = hm_pivot.sort_values("Dec", ascending=False)

    fig_hm = go.Figure(
        data=go.Heatmap(
            z=hm_pivot.values,
            x=hm_pivot.columns.tolist(),
            y=hm_pivot.index.tolist(),
            colorscale=[[0.0, "#0B6E4F"], [0.5, "#FAF9F5"], [1.0, "#B42318"]],
            zmid=0.0,
            zmin=-8,
            zmax=8,
            text=np.round(hm_pivot.values, 1),
            texttemplate="%{text:+.1f}%",
            textfont=dict(size=10),
            colorbar=dict(title="Excess %"),
            hovertemplate="<b>%{y}</b> · %{x}: %{z:+.2f}%<extra></extra>",
        )
    )
    fig_hm.update_layout(
        title="Inflation-Adjusted Monthly Seasonality (Top 20 Staples)",
        xaxis_title="",
        yaxis_title="",
    )
    st.plotly_chart(style_plotly(fig_hm, height=520), width="stretch")

    st.divider()
    col_s1, col_s2 = st.columns([1.1, 1.0])
    with col_s1:
        st.markdown("#### Historical December Shift by State")
        comm_opts = sorted(dec_state["commodity"].unique().tolist())
        default_sc = comm_opts.index("Rice (local)") if "Rice (local)" in comm_opts else 0
        sel_sc = st.selectbox("Compare states for", comm_opts, index=default_sc)
        ds_sub = dec_state[dec_state["commodity"] == sel_sc].sort_values("med_dec_mom_pct", ascending=True)
        fig_st = px.bar(
            ds_sub,
            x="med_dec_mom_pct",
            y="admin1",
            orientation="h",
            color="med_dec_mom_pct",
            color_continuous_scale=["#0B6E4F", "#FBE39E", "#B42318"],
            color_continuous_midpoint=0,
            text=ds_sub.apply(lambda r: f"{r['med_dec_mom_pct']:+.1f}% ({int(r['dec_years'])}y)", axis=1),
        )
        fig_st.update_traces(textposition="outside", cliponaxis=False)
        fig_st.update_layout(
            coloraxis_showscale=False,
            title=f"Median Nov→Dec shift — {sel_sc}",
            xaxis_title="Median Nov→Dec % change",
            yaxis_title="",
        )
        st.plotly_chart(style_plotly(fig_st, height=390), width="stretch")

    with col_s2:
        st.markdown("#### Petrol vs. Staple Food Co-Movement")
        fuel_nat = fuel[fuel["date"] >= "2018-01-01"].groupby("date", as_index=False)["fuel_price"].median().sort_values("date")
        rice_nat = monthly[(monthly["commodity"] == "Rice (local)") & (monthly["date"] >= "2018-01-01")].groupby("date", as_index=False)["price"].median().sort_values("date")
        merged = fuel_nat.merge(rice_nat, on="date", how="inner")
        if not merged.empty:
            merged["Fuel"] = merged["fuel_price"] / merged["fuel_price"].iloc[0] * 100
            merged["Local Rice"] = merged["price"] / merged["price"].iloc[0] * 100
            fig_f = go.Figure()
            fig_f.add_trace(go.Scatter(x=merged["date"], y=merged["Fuel"], name="Petrol (indexed)", line=dict(color=CRIMSON, width=2.4)))
            fig_f.add_trace(go.Scatter(x=merged["date"], y=merged["Local Rice"], name="Local Rice (indexed)", line=dict(color=EMERALD, width=2.4)))
            fig_f.update_layout(
                title="Price Index Since 2018 (Base = 100)",
                yaxis_title="Index (2018 = 100)",
                xaxis_title="",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(style_plotly(fig_f, height=390), width="stretch")
        st.caption("Transport costs pass straight into market prices, so lagged petrol returns are built directly into OjaPulse's model.")


# ==============================================================================
# TAB 4: MODEL LAB
# ==============================================================================
with tab_ml:
    st.markdown("### How OjaPulse Forecasts — Accuracy & Transparency")
    split_info = summary["split_info"]
    st.markdown(
        f"<div class='info-strip'>Evaluated strictly forward in time: "
        f"<b>Train</b> <code>{split_info['train_period']}</code> ({split_info['train_rows']:,} rows) → "
        f"<b>Val</b> <code>{split_info['val_period']}</code> ({split_info['val_rows']:,} rows) → "
        f"<b>Test</b> <code>{split_info['test_period']}</code> ({split_info['test_rows']:,} unseen 2026 rows).</div>",
        unsafe_allow_html=True,
    )

    mk1, mk2, mk3, mk4 = st.columns(4)
    with mk1:
        st.markdown(kpi_card("Selected Model", champ_name.replace("HistGradientBoosting", "HGBoost"), "Chosen by lowest Val MAPE"), unsafe_allow_html=True)
    with mk2:
        st.markdown(kpi_card("Median Error (2026)", f"{champ_entry['test']['mdape_pct']:.2f}%", f"Mean MAPE: {champ_entry['test']['mape_pct']:.2f}%", variant="gold"), unsafe_allow_html=True)
    with mk3:
        st.markdown(kpi_card("80% Range Hit Rate", f"{cal_info['test_calibrated_coverage_pct']:.1f}%", f"Target: 80.0% (conformalized)"), unsafe_allow_html=True)
    with mk4:
        st.markdown(kpi_card("Direction Accuracy", f"{champ_entry['test']['dir_acc_pct']:.1f}%", f"Model size: {champ_entry['size_mb']:.3f} MB"), unsafe_allow_html=True)

    rows_tbl = [
        {
            "Model": ("★ " if r["model"] == champ_name else "") + r["model"],
            "Val MAPE (%)": r["val"]["mape_pct"],
            "Test MAPE (%)": r["test"]["mape_pct"],
            "95% CI": f"[{r['test_ci']['mape_ci_low']:.2f}, {r['test_ci']['mape_ci_high']:.2f}]",
            "MdAPE (%)": r["test"]["mdape_pct"],
            "MAE (₦)": r["test"]["mae_ngn"],
            "WAPE (%)": r["test"]["wape_pct"],
            "Dir. Acc (%)": r["test"]["dir_acc_pct"],
            "Size (MB)": r["size_mb"],
        }
        for r in summary["model_comparison"]
    ]
    st.dataframe(pd.DataFrame(rows_tbl), hide_index=True, width="stretch")

    mc1, mc2 = st.columns(2)
    with mc1:
        fig_comp = go.Figure()
        m_lbl = [r["model"] for r in summary["model_comparison"]]
        mapes = [r["test"]["mape_pct"] for r in summary["model_comparison"]]
        err_hi = [r["test_ci"]["mape_ci_high"] - r["test"]["mape_pct"] for r in summary["model_comparison"]]
        err_lo = [r["test"]["mape_pct"] - r["test_ci"]["mape_ci_low"] for r in summary["model_comparison"]]
        fig_comp.add_trace(
            go.Bar(
                x=m_lbl,
                y=mapes,
                marker_color=[GOLD if m == champ_name else EMERALD for m in m_lbl],
                error_y=dict(type="data", symmetric=False, array=err_hi, arrayminus=err_lo, color=PINE),
                text=[f"{v:.2f}%" for v in mapes],
                textposition="outside",
            )
        )
        fig_comp.update_layout(title="2026 Test MAPE (%) with 95% Bootstrap CI", yaxis_title="MAPE (%) — lower is better", xaxis_title="")
        st.plotly_chart(style_plotly(fig_comp, height=370), width="stretch")

    with mc2:
        fi_top = feat_imp.head(12).sort_values("importance_mean", ascending=True)
        fig_fi = go.Figure(
            go.Bar(
                x=fi_top["importance_mean"],
                y=fi_top["feature"],
                orientation="h",
                marker_color=EMERALD,
                error_x=dict(type="data", array=fi_top["importance_std"], color=PINE),
            )
        )
        fig_fi.update_layout(title="Top Forecast Drivers (Permutation Importance)", xaxis_title="Log-Return MAE increase when shuffled", yaxis_title="")
        st.plotly_chart(style_plotly(fig_fi, height=370), width="stretch")

    mc3, mc4 = st.columns(2)
    with mc3:
        sample_tp = test_preds.sample(min(1000, len(test_preds)), random_state=42)
        max_v = float(max(sample_tp["price"].max(), sample_tp["pred_price"].max()))
        fig_avp = go.Figure()
        fig_avp.add_trace(
            go.Scatter(
                x=sample_tp["price"],
                y=sample_tp["pred_price"],
                mode="markers",
                marker=dict(size=5.5, color=EMERALD, opacity=0.45),
                name="2026 Test rows",
                hovertemplate="Actual: ₦%{x:,.0f}<br>Pred: ₦%{y:,.0f}<extra></extra>",
            )
        )
        fig_avp.add_trace(go.Scatter(x=[0, max_v], y=[0, max_v], mode="lines", line=dict(color=CRIMSON, dash="dash", width=2), name="Perfect fit"))
        fig_avp.update_layout(
            title=f"Actual vs. Predicted (R² = {champ_entry['test']['r2_price']:.4f})",
            xaxis_title="Actual (₦)",
            yaxis_title="Predicted (₦)",
            hovermode="closest",
        )
        st.plotly_chart(style_plotly(fig_avp, height=350), width="stretch")

    with mc4:
        clipped_err = np.clip(test_preds["signed_err_pct"].values, -45, 45)
        fig_res = go.Figure(go.Histogram(x=clipped_err, nbinsx=42, marker_color=PINE, opacity=0.82))
        fig_res.add_vline(x=0, line_dash="dash", line_color=GOLD, line_width=2.2)
        fig_res.update_layout(title="Percentage Error Distribution (2026 Test)", xaxis_title="Error (%) [clipped ±45%]", yaxis_title="Count")
        st.plotly_chart(style_plotly(fig_res, height=350), width="stretch")

    st.markdown("#### Error Breakdown")
    sl1, sl2, sl3, sl4 = st.tabs(["By Item", "By State", "By Month", "Time-Series CV"])
    with sl1:
        st.dataframe(slice_comm.round(2), hide_index=True, width="stretch")
    with sl2:
        st.dataframe(slice_state.round(2), hide_index=True, width="stretch")
    with sl3:
        fig_m = px.bar(
            slice_month,
            x="month",
            y="mape_pct",
            color="split",
            barmode="group",
            color_discrete_map={"Val (2025)": GOLD, "Test (2026)": EMERALD},
        )
        fig_m.update_xaxes(tickmode="array", tickvals=list(range(1, 13)), ticktext=[MONTH_NAMES[i] for i in range(1, 13)])
        fig_m.update_layout(title="Monthly Forecast Error (MAPE %)", xaxis_title="", yaxis_title="MAPE (%)")
        st.plotly_chart(style_plotly(fig_m, height=330), width="stretch")
    with sl4:
        st.dataframe(pd.DataFrame(summary["cv_5fold_timeseries"]), hide_index=True, width="stretch")

    with st.expander("Methodology & Data Notes"):
        st.markdown(
            f"""
            - **Data source:** {audit['raw_rows']:,} raw records from the [World Food Programme Nigeria Food Prices dataset]({summary['data_url']}) ({audit['date_min']} – {audit['date_max']}). Filtered to {audit['retail_rows_kept']:,} comparable Retail NGN records (0 nulls, 0 duplicates, unit mismatches removed).
            - **Inflation-resilient modeling:** Rather than predicting raw NGN prices (where trees cannot extrapolate past training highs), OjaPulse forecasts **monthly log returns** `log(p_t / p_{{t-1}})` with monotonic year trends removed to prevent 2024 peak inflation from biasing 2025–2026 predictions.
            - **Uncertainty bands:** Conformalized `HistGradientBoosting` P10/P90 quantile models adjusted on 2025 validation residuals (`+{cal_info['cqr_adjustment_log']:.4f}` log margin), reaching **{cal_info['test_calibrated_coverage_pct']:.1f}%** empirical coverage on unseen 2026 data.
            - **Coverage honesty:** Live 2026 forecasts cover **Borno and Yobe** ({audit['markets_2026_nov']} active markets). Historical seasonality spans all **{len(audit['states_all_retail'])}** WFP-monitored Nigerian states. Expanding to all 36 states + FCT via Nigeria's NBS *Selected Food Price Watch* is on the roadmap.
            """
        )

# Clean Product Footer
st.markdown(
    f"""
    <div class="app-footer">
        <div><b>OjaPulse</b> · Open food-price intelligence for Nigerian markets</div>
        <div>Data: <a href="{summary['data_url']}" target="_blank">WFP Nigeria (HDX)</a> · NBS <i>Selected Food Price Watch</i> · Probabilistic estimates, not financial advice</div>
    </div>
    """,
    unsafe_allow_html=True,
)
