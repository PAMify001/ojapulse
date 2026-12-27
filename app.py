"""
OjaPulse — Nigeria's Festive Food Price Forecaster
Interactive Streamlit web prototype for the 3MTT DeepTech_Ready "Festivity With Data (Data Santa)" ML Track.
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
    page_title="OjaPulse — Festive Food Price Forecaster",
    page_icon="🧺",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

# Theme palette (Nigerian emerald, warm festive gold, neutral slate)
EMERALD = "#0B6E4F"
PINE = "#0F3D2E"
MINT = "#2D9B74"
GOLD = "#C99700"
AMBER = "#D97706"
CRIMSON = "#B42318"
SLATE = "#475467"
BG_CARD = "#FFFFFF"
BORDER = "#DCE6E0"

MONTH_NAMES = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}

st.markdown(
    f"""
    <style>
        .main .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1240px;
        }}
        .hero-box {{
            background: linear-gradient(125deg, {PINE} 0%, {EMERALD} 68%, #158A63 100%);
            color: #FFFFFF;
            padding: 1.6rem 2rem;
            border-radius: 16px;
            margin-bottom: 1.25rem;
            border: 1px solid rgba(255,255,255,0.12);
            box-shadow: 0 8px 24px rgba(15,61,46,0.14);
        }}
        .hero-kicker {{
            font-size: 0.78rem;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #FDE68A;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }}
        .hero-title {{
            font-size: 2.05rem;
            font-weight: 800;
            margin: 0;
            line-height: 1.15;
            color: #FFFFFF;
        }}
        .hero-sub {{
            font-size: 0.98rem;
            color: #E6F4EE;
            margin-top: 0.5rem;
            margin-bottom: 0.9rem;
            max-width: 820px;
        }}
        .pill-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }}
        .pill {{
            background: rgba(255,255,255,0.14);
            border: 1px solid rgba(255,255,255,0.22);
            color: #FFFFFF;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }}
        .kpi-card {{
            background: {BG_CARD};
            border: 1px solid {BORDER};
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 2px 6px rgba(16,24,40,0.03);
            height: 100%;
        }}
        .kpi-label {{
            font-size: 0.78rem;
            color: {SLATE};
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.3rem;
        }}
        .kpi-value {{
            font-size: 1.55rem;
            font-weight: 800;
            color: {PINE};
            line-height: 1.2;
        }}
        .kpi-delta {{
            font-size: 0.84rem;
            font-weight: 600;
            margin-top: 0.25rem;
        }}
        .badge-buy {{
            display: inline-block;
            background: #FEF3F2;
            color: {CRIMSON};
            border: 1px solid #FECDCA;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
        }}
        .badge-normal {{
            display: inline-block;
            background: #FFFAEB;
            color: #B54708;
            border: 1px solid #FEDF89;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
        }}
        .badge-wait {{
            display: inline-block;
            background: #ECFDF3;
            color: #027A48;
            border: 1px solid #ABEFC6;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
        }}
        .section-note {{
            background: #EFF4F0;
            border-left: 4px solid {EMERALD};
            padding: 0.75rem 1rem;
            border-radius: 6px;
            font-size: 0.88rem;
            color: #1F352A;
            margin: 0.6rem 0 1rem 0;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.4rem;
        }}
        .stTabs [data-baseweb="tab"] {{
            background: #EFF4F0;
            border-radius: 8px 8px 0 0;
            padding: 0.55rem 1rem;
            font-weight: 600;
            color: {PINE};
        }}
        .stTabs [aria-selected="true"] {{
            background: {EMERALD} !important;
            color: #FFFFFF !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_artifacts() -> dict:
    with open(ARTIFACTS_DIR / "metrics_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    monthly = pd.read_csv(ARTIFACTS_DIR / "monthly_history.csv", parse_dates=["date"])
    fuel = pd.read_csv(ARTIFACTS_DIR / "fuel_history.csv", parse_dates=["date"])
    forecasts = pd.read_csv(ARTIFACTS_DIR / "forecasts_dec2026_feb2027.csv", parse_dates=["date"])
    season_comm = pd.read_csv(ARTIFACTS_DIR / "seasonality_commodity_month.csv")
    dec_state = pd.read_csv(ARTIFACTS_DIR / "december_spikes_by_state.csv")
    feat_imp = pd.read_csv(ARTIFACTS_DIR / "feature_importance.csv")
    slice_comm = pd.read_csv(ARTIFACTS_DIR / "slice_error_commodity.csv")
    slice_state = pd.read_csv(ARTIFACTS_DIR / "slice_error_state.csv")
    slice_month = pd.read_csv(ARTIFACTS_DIR / "slice_error_month.csv")
    test_preds = pd.read_csv(ARTIFACTS_DIR / "test_predictions_2026.csv", parse_dates=["date"])
    latest_mkt = pd.read_csv(ARTIFACTS_DIR / "latest_market_snapshot.csv")

    return {
        "summary": summary,
        "monthly": monthly,
        "fuel": fuel,
        "forecasts": forecasts,
        "season_comm": season_comm,
        "dec_state": dec_state,
        "feat_imp": feat_imp,
        "slice_comm": slice_comm,
        "slice_state": slice_state,
        "slice_month": slice_month,
        "test_preds": test_preds,
        "latest_mkt": latest_mkt,
    }


def naira(val: float) -> str:
    return f"₦{val:,.0f}"


def kpi_card(label: str, value: str, delta_html: str = "") -> str:
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-delta">{delta_html}</div>
    </div>
    """


def classify_action(pct_change: float) -> tuple[str, str]:
    if pct_change >= 3.0:
        return "Buy Early — Spike Risk", "badge-buy"
    if pct_change <= -2.0:
        return "Flexible — Price Easing", "badge-wait"
    return "Normal Festive Shift", "badge-normal"


def style_plotly(fig: go.Figure, height: int = 410) -> go.Figure:
    fig.update_layout(
        height=height,
        template="plotly_white",
        font=dict(family="Inter, sans-serif", color="#1B2A22"),
        margin=dict(l=18, r=18, t=44, b=18),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor="#DCE6E0")
    fig.update_yaxes(gridcolor="#EEF3EF", linecolor="#DCE6E0")
    return fig


# Check artifacts exist
if not (ARTIFACTS_DIR / "metrics_summary.json").exists():
    st.error("Trained artifacts not found. Run `python src/train_pipeline.py` first.")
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

audit = summary["audit"]
champ_name = summary["champion_model"]
champ_entry = next(r for r in summary["model_comparison"] if r["model"] == champ_name)
cal_info = summary["interval_calibration"]
f_sum = summary["forecast_summary"]

# Sidebar
with st.sidebar:
    st.markdown(f"### 🧺 **OjaPulse**")
    st.caption("Nigeria's Festive Food Price Forecaster")
    st.divider()
    st.markdown("**Data Coverage Notice**")
    st.info(
        f"**Live Dec 2026 forecasts** cover the **{len(audit['states_2026'])} states** actively monitored by WFP in late 2026 "
        f"(**{', '.join(audit['states_2026'])}**, **{f_sum['active_dec_2026_series']} state-staple series** across "
        f"{audit['markets_2026_nov']} markets updated Nov 2026).\n\n"
        f"**Historical Seasonality Lab** covers all **{len(audit['states_all_retail'])} Nigerian states** (2014–2026)."
    )
    st.markdown("**Model Snapshot**")
    st.markdown(
        f"- **Champion:** `{champ_name}`\n"
        f"- **2026 Test MAPE:** `{champ_entry['test']['mape_pct']:.2f}%`\n"
        f"- **Median Error (MdAPE):** `{champ_entry['test']['mdape_pct']:.2f}%`\n"
        f"- **80% Band Coverage:** `{cal_info['test_calibrated_coverage_pct']:.1f}%`"
    )
    st.divider()
    st.markdown("**Challenge & Source**")
    st.caption(
        "Built for **3MTT DeepTech_Ready — Festivity With Data (Data Santa)** · ML & Predictive Analytics Track.\n\n"
        f"Data: [WFP Nigeria Food Prices (HDX)]({summary['data_url']})\n\n"
        "*Disclaimer: Forecasts are probabilistic ML estimates based on historical WFP market data, not official market quotes or financial advice.*"
    )

# Hero Header
st.markdown(
    f"""
    <div class="hero-box">
        <div class="hero-kicker">3MTT DeepTech_Ready · Festivity With Data (Data Santa)</div>
        <h1 class="hero-title">OjaPulse — Nigeria's Festive Food Price Forecaster</h1>
        <p class="hero-sub">
            Turning <b>{audit['raw_rows']:,}</b> real World Food Programme market records ({audit['date_min'][:4]}–Nov 2026)
            into actionable <b>December 2026–February 2027</b> retail food price forecasts, uncertainty bands, and festive basket budgets.
        </p>
        <div class="pill-row">
            <span class="pill">Champion: {champ_name}</span>
            <span class="pill">Test MAPE: {champ_entry['test']['mape_pct']:.2f}%</span>
            <span class="pill">Conformal 80% Intervals ({cal_info['test_calibrated_coverage_pct']:.1f}% hit rate)</span>
            <span class="pill">Petrol Macro Lag Feature</span>
            <span class="pill">Latest Data: {f_sum['latest_observed_date']}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Tabs
tab_forecast, tab_basket, tab_seasonal, tab_ml = st.tabs(
    [
        "Festive Forecast (Dec 2026)",
        "Festive Basket Budgeter",
        "Seasonal Spike Lab",
        "Model Lab & Transparency",
    ]
)

# ==============================================================================
# TAB 1: FESTIVE FORECAST (DEC 2026 - FEB 2027)
# ==============================================================================
with tab_forecast:
    dec_all = forecasts[forecasts["date"] == forecasts["date"].min()].copy()
    active_states = sorted(dec_all["admin1"].unique().tolist())

    c1, c2, c3 = st.columns([1.2, 2.0, 1.1])
    with c1:
        sel_state = st.selectbox("Select State (Active Nov 2026)", active_states, index=0)
    avail_comms = sorted(dec_all[dec_all["admin1"] == sel_state]["commodity"].unique().tolist())
    default_idx = avail_comms.index("Rice (local)") if "Rice (local)" in avail_comms else 0
    with c2:
        sel_comm = st.selectbox("Select Staple Commodity", avail_comms, index=default_idx)
    with c3:
        lookback = st.radio("History Window", ["2Y", "4Y", "All"], horizontal=True, index=0)

    # Filter series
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

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            kpi_card(
                f"Latest Price · Nov 2026",
                naira(nov_price),
                f"<span style='color:{SLATE};'>Per {unit_lbl} · median across markets</span>",
            ),
            unsafe_allow_html=True,
        )
    with k2:
        d_color = CRIMSON if dec_pct >= 2.0 else (EMERALD if dec_pct <= -2.0 else AMBER)
        st.markdown(
            kpi_card(
                "Dec 2026 Forecast (P50)",
                naira(dec_pred),
                f"<span style='color:{d_color};'>{dec_pct:+.1f}% vs Nov 2026</span>",
            ),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            kpi_card(
                "80% Conformal Range",
                f"{naira(dec_p10)} – {naira(dec_p90)}",
                f"<span style='color:{SLATE};'>P10 optimistic to P90 cautious</span>",
            ),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            kpi_card(
                "Festive Buying Signal",
                f"<span class='{action_cls}' style='font-size:0.95rem;'>{action_txt}</span>",
                f"<span style='color:{SLATE};'>Category: {dec_row['category']}</span>",
            ),
            unsafe_allow_html=True,
        )

    # Filter lookback for chart
    if lookback == "2Y":
        cutoff = hist_s["date"].max() - pd.DateOffset(years=2)
        hist_plot = hist_s[hist_s["date"] >= cutoff].copy()
    elif lookback == "4Y":
        cutoff = hist_s["date"].max() - pd.DateOffset(years=4)
        hist_plot = hist_s[hist_s["date"] >= cutoff].copy()
    else:
        hist_plot = hist_s.copy()

    # Fan Chart
    anchor_date = hist_plot["date"].iloc[-1]
    anchor_price = float(hist_plot["price"].iloc[-1])
    fc_dates = [anchor_date] + fcst_s["date"].tolist()
    fc_p50 = [anchor_price] + fcst_s["pred_price"].tolist()
    fc_p10 = [anchor_price] + fcst_s["p10_price"].tolist()
    fc_p90 = [anchor_price] + fcst_s["p90_price"].tolist()

    fig = go.Figure()
    # Shade historical December months subtly
    dec_months = hist_plot[hist_plot["date"].dt.month == 12]["date"].tolist()
    for dm in dec_months:
        fig.add_vrect(
            x0=dm - pd.Timedelta(days=14),
            x1=dm + pd.Timedelta(days=14),
            fillcolor="rgba(201,151,0,0.09)",
            line_width=0,
            layer="below",
        )
    # Forecast window shade
    fig.add_vrect(
        x0=anchor_date,
        x1=fcst_s["date"].max() + pd.Timedelta(days=12),
        fillcolor="rgba(11,110,79,0.06)",
        line_width=0,
        layer="below",
    )
    # P10-P90 fan band
    fig.add_trace(
        go.Scatter(
            x=fc_dates + fc_dates[::-1],
            y=fc_p90 + fc_p10[::-1],
            fill="toself",
            fillcolor="rgba(11,110,79,0.16)",
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name="80% Conformal Band (P10–P90)",
        )
    )
    # Historical line
    fig.add_trace(
        go.Scatter(
            x=hist_plot["date"],
            y=hist_plot["price"],
            mode="lines+markers",
            line=dict(color=PINE, width=2.5),
            marker=dict(size=4.5, color=PINE),
            name="Actual Retail Price (WFP)",
            hovertemplate="%{x|%b %Y}: ₦%{y:,.0f}<extra></extra>",
        )
    )
    # Forecast line
    fig.add_trace(
        go.Scatter(
            x=fc_dates,
            y=fc_p50,
            mode="lines+markers",
            line=dict(color=GOLD, width=3, dash="dash"),
            marker=dict(size=8, color=GOLD, line=dict(width=1.5, color=PINE)),
            name="OjaPulse Forecast (P50)",
            hovertemplate="%{x|%b %Y}: ₦%{y:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"{sel_comm} ({unit_lbl}) — {sel_state} State | Historical Price & Dec 2026–Feb 2027 Forecast",
        yaxis_title=f"Retail Price (₦ per {unit_lbl})",
        xaxis_title="",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(style_plotly(fig, height=420), width="stretch")

    st.caption(
        "Subtle gold vertical bands mark past **December** festive months; the shaded green zone on the right marks the **Dec 2026–Feb 2027** ML forecast window."
    )

    # 3-Month Forecast Table + Local Market Spread
    col_l, col_r = st.columns([1.05, 1.15])
    with col_l:
        st.markdown("#### 3-Month Outlook")
        outlook = fcst_s[["date", "p10_price", "pred_price", "p90_price", "change_vs_nov_pct"]].copy()
        outlook["Month"] = outlook["date"].dt.strftime("%b %Y")
        outlook["P10 (Low)"] = outlook["p10_price"].map(naira)
        outlook["Forecast (P50)"] = outlook["pred_price"].map(naira)
        outlook["P90 (High)"] = outlook["p90_price"].map(naira)
        outlook["vs Nov 2026"] = outlook["change_vs_nov_pct"].map(lambda x: f"{x:+.1f}%")
        st.dataframe(
            outlook[["Month", "P10 (Low)", "Forecast (P50)", "P90 (High)", "vs Nov 2026"]],
            hide_index=True,
            width="stretch",
        )

        # Historical December check for this exact series
        h_dec = dec_state[(dec_state["admin1"] == sel_state) & (dec_state["commodity"] == sel_comm)]
        if not h_dec.empty:
            r = h_dec.iloc[0]
            st.markdown(
                f"<div class='section-note'><b>Historical December track record ({sel_state}, {sel_comm}):</b> "
                f"Across <b>{int(r['dec_years'])} past Decembers</b>, median Nov→Dec shift was "
                f"<b>{r['med_dec_mom_pct']:+.1f}%</b> (inflation-adjusted excess: <b>{r['med_dec_excess_pct']:+.1f}%</b>), "
                f"rising in <b>{r['pct_years_increased']:.0f}%</b> of years.</div>",
                unsafe_allow_html=True,
            )

    with col_r:
        st.markdown(f"#### Local Market Spread (Nov 2026 · {sel_state})")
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
                color_continuous_scale=["#2D9B74", "#C99700", "#B42318"],
                text=mkt_sub["price"].map(lambda v: f"₦{v:,.0f}"),
            )
            fig_mkt.update_traces(textposition="outside", cliponaxis=False)
            fig_mkt.update_layout(
                coloraxis_showscale=False,
                xaxis_title=f"Observed Nov 2026 Price (₦ / {unit_lbl})",
                yaxis_title="",
                title=f"Cheapest vs. Priciest Markets — {sel_comm}",
            )
            st.plotly_chart(style_plotly(fig_mkt, height=300), width="stretch")
        else:
            st.info("No market-level breakdown available for this selection.")

    # Statewide Festive Radar
    st.markdown(f"#### Festive Spike Radar — All {len(avail_comms)} Staples in {sel_state} (Dec 2026 vs Nov 2026)")
    state_dec = dec_all[dec_all["admin1"] == sel_state].sort_values("change_vs_nov_pct", ascending=False).copy()
    state_dec["Signal"] = state_dec["change_vs_nov_pct"].map(lambda x: classify_action(x)[0])

    sc1, sc2 = st.columns(2)
    with sc1:
        st.markdown("**Highest Predicted Festive Jumps**")
        top5 = state_dec.head(6)[["commodity", "unit", "nov_2026_price", "pred_price", "change_vs_nov_pct", "Signal"]].copy()
        top5["Nov 2026"] = top5["nov_2026_price"].map(naira)
        top5["Dec Forecast"] = top5["pred_price"].map(naira)
        top5["Shift"] = top5["change_vs_nov_pct"].map(lambda v: f"{v:+.1f}%")
        st.dataframe(
            top5[["commodity", "unit", "Nov 2026", "Dec Forecast", "Shift", "Signal"]].rename(
                columns={"commodity": "Commodity", "unit": "Unit"}
            ),
            hide_index=True,
            width="stretch",
        )
    with sc2:
        st.markdown("**Most Stable / Easing Staples**")
        bot5 = state_dec.tail(6).sort_values("change_vs_nov_pct")[
            ["commodity", "unit", "nov_2026_price", "pred_price", "change_vs_nov_pct", "Signal"]
        ].copy()
        bot5["Nov 2026"] = bot5["nov_2026_price"].map(naira)
        bot5["Dec Forecast"] = bot5["pred_price"].map(naira)
        bot5["Shift"] = bot5["change_vs_nov_pct"].map(lambda v: f"{v:+.1f}%")
        st.dataframe(
            bot5[["commodity", "unit", "Nov 2026", "Dec Forecast", "Shift", "Signal"]].rename(
                columns={"commodity": "Commodity", "unit": "Unit"}
            ),
            hide_index=True,
            width="stretch",
        )


# ==============================================================================
# TAB 2: FESTIVE BASKET BUDGETER
# ==============================================================================
with tab_basket:
    st.markdown("### Plan Your December Festive Food Budget")
    st.caption(
        "Estimate how much a realistic festive food basket costs at **Nov 2026 prices** vs. **predicted Dec 2026 prices** (with a cautious P90 upper buffer)."
    )

    b1, b2 = st.columns([1.2, 2.0])
    with b1:
        b_state = st.selectbox("State", active_states, index=0, key="basket_state")
    with b2:
        preset = st.radio(
            "Household Preset",
            ["Small (2–3 people)", "Family (4–6 people)", "Extended Hosting (8+)"],
            horizontal=True,
            index=1,
        )

    mult = {"Small (2–3 people)": 1, "Family (4–6 people)": 2, "Extended Hosting (8+)": 4}[preset]

    default_items = {
        "Rice (local)": 2 * mult,
        "Beans (red)": 1 * mult,
        "Yam": 2 * mult,
        "Tomatoes": 2 * mult,
        "Onions": 2 * mult,
        "Oil (palm)": 1 * mult,
        "Oil (vegetable)": 1 * mult,
        "Meat (beef)": 1 * mult,
        "Eggs": 1 if mult == 1 else (1 if mult == 2 else 2),
        "Seasoning (maggi cube)": 1,
    }

    b_df = dec_all[dec_all["admin1"] == b_state].sort_values("commodity").copy()
    selected_defaults = [c for c in default_items if c in b_df["commodity"].values]
    picked = st.multiselect(
        "Customize Basket Staples",
        options=b_df["commodity"].tolist(),
        default=selected_defaults,
    )

    if not picked:
        st.warning("Select at least one staple to build your festive basket.")
    else:
        st.markdown("##### Set Unit Quantities")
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
            st.warning("Set quantity > 0 for at least one item.")
        else:
            calc["nov_total"] = calc["qty"] * calc["nov_2026_price"]
            calc["dec_p50_total"] = calc["qty"] * calc["pred_price"]
            calc["dec_p10_total"] = calc["qty"] * calc["p10_price"]
            calc["dec_p90_total"] = calc["qty"] * calc["p90_price"]
            calc["diff_ngn"] = calc["dec_p50_total"] - calc["nov_total"]
            calc["early_buy_saving"] = np.maximum(0.0, calc["diff_ngn"])

            tot_nov = float(calc["nov_total"].sum())
            tot_p50 = float(calc["dec_p50_total"].sum())
            tot_p90 = float(calc["dec_p90_total"].sum())
            tot_diff_pct = (tot_p50 / tot_nov - 1.0) * 100.0 if tot_nov > 0 else 0.0
            tot_save = float(calc["early_buy_saving"].sum())

            bk1, bk2, bk3, bk4 = st.columns(4)
            with bk1:
                st.markdown(kpi_card("Buy-Now Basket (Nov)", naira(tot_nov), "Observed baseline"), unsafe_allow_html=True)
            with bk2:
                col_d = CRIMSON if tot_diff_pct >= 1.5 else EMERALD
                st.markdown(
                    kpi_card(
                        "Projected Dec Basket",
                        naira(tot_p50),
                        f"<span style='color:{col_d};'>{tot_diff_pct:+.1f}% ({naira(abs(tot_p50 - tot_nov))} {'more' if tot_p50 >= tot_nov else 'less'})</span>",
                    ),
                    unsafe_allow_html=True,
                )
            with bk3:
                st.markdown(
                    kpi_card(
                        "Cautious Budget (P90)",
                        naira(tot_p90),
                        "Recommended reserve buffer",
                    ),
                    unsafe_allow_html=True,
                )
            with bk4:
                st.markdown(
                    kpi_card(
                        "Est. Early-Buy Savings",
                        naira(tot_save),
                        "By stocking rising staples early",
                    ),
                    unsafe_allow_html=True,
                )

            # Basket Comparison Chart
            calc_plot = calc.sort_values("dec_p50_total", ascending=True)
            fig_b = go.Figure()
            fig_b.add_trace(
                go.Bar(
                    y=calc_plot["commodity"],
                    x=calc_plot["nov_total"],
                    name="Nov 2026 Actual",
                    orientation="h",
                    marker_color=PINE,
                )
            )
            fig_b.add_trace(
                go.Bar(
                    y=calc_plot["commodity"],
                    x=calc_plot["dec_p50_total"],
                    name="Dec 2026 Forecast (P50)",
                    orientation="h",
                    marker_color=GOLD,
                )
            )
            fig_b.update_layout(
                barmode="group",
                title=f"Item-by-Item Festive Basket Cost — {b_state} ({preset})",
                xaxis_title="Estimated Cost (₦)",
                yaxis_title="",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(style_plotly(fig_b, height=max(360, len(calc_plot) * 34)), width="stretch")

            # Exportable shopping plan
            export_df = calc[
                ["commodity", "unit", "qty", "nov_2026_price", "pred_price", "p90_price", "nov_total", "dec_p50_total", "change_vs_nov_pct"]
            ].copy()
            export_df["Action"] = export_df["change_vs_nov_pct"].map(lambda x: classify_action(x)[0])
            export_df = export_df.rename(
                columns={
                    "commodity": "Commodity",
                    "unit": "Unit",
                    "qty": "Qty",
                    "nov_2026_price": "Nov_Unit_NGN",
                    "pred_price": "Dec_Forecast_Unit_NGN",
                    "p90_price": "Dec_P90_Unit_NGN",
                    "nov_total": "Nov_Total_NGN",
                    "dec_p50_total": "Dec_Forecast_Total_NGN",
                    "change_vs_nov_pct": "Expected_Shift_Pct",
                }
            )
            st.dataframe(export_df, hide_index=True, width="stretch")
            st.download_button(
                "Download Festive Shopping Plan (CSV)",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name=f"ojapulse_festive_basket_{b_state.lower()}_dec2026.csv",
                mime="text/csv",
                type="primary",
            )


# ==============================================================================
# TAB 3: SEASONAL SPIKE LAB (ALL NIGERIAN STATES + PETROL DRIVER)
# ==============================================================================
with tab_seasonal:
    st.markdown("### Real Historical Seasonality Across Nigeria (2014–2026)")
    st.markdown(
        "<div class='section-note'>This view removes general yearly inflation by computing each month's <b>excess return vs. that year's monthly average</b> — isolating genuine seasonal harvest dips and <b>December festive spikes</b>.</div>",
        unsafe_allow_html=True,
    )

    # Heatmap
    core_order = (
        season_comm.groupby("commodity")["n_obs"].sum().sort_values(ascending=False).head(20).index.tolist()
    )
    hm_data = season_comm[season_comm["commodity"].isin(core_order)].copy()
    hm_pivot = hm_data.pivot(index="commodity", columns="month", values="median_excess_pct")
    hm_pivot = hm_pivot.reindex(columns=list(range(1, 13)))
    hm_pivot.columns = [MONTH_NAMES[m] for m in hm_pivot.columns]
    # Sort by December excess spike descending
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
            hovertemplate="<b>%{y}</b> — %{x}: %{z:+.2f}%<extra></extra>",
        )
    )
    fig_hm.update_layout(
        title="Inflation-Adjusted Monthly Price Seasonality (Top 20 Staples, All Monitored States)",
        xaxis_title="",
        yaxis_title="",
    )
    st.plotly_chart(style_plotly(fig_hm, height=520), width="stretch")

    st.divider()
    col_s1, col_s2 = st.columns([1.15, 1.0])
    with col_s1:
        st.markdown("#### Historical December Shift by State (All 13+ States)")
        comm_options = sorted(dec_state["commodity"].unique().tolist())
        default_sc = comm_options.index("Rice (local)") if "Rice (local)" in comm_options else 0
        sel_sc = st.selectbox("Select Commodity to Compare States", comm_options, index=default_sc)
        ds_sub = dec_state[dec_state["commodity"] == sel_sc].sort_values("med_dec_mom_pct", ascending=True)
        fig_st = px.bar(
            ds_sub,
            x="med_dec_mom_pct",
            y="admin1",
            orientation="h",
            color="med_dec_mom_pct",
            color_continuous_scale=["#0B6E4F", "#FDE68A", "#B42318"],
            color_continuous_midpoint=0,
            text=ds_sub.apply(lambda r: f"{r['med_dec_mom_pct']:+.1f}% ({int(r['dec_years'])}y)", axis=1),
        )
        fig_st.update_traces(textposition="outside", cliponaxis=False)
        fig_st.update_layout(
            coloraxis_showscale=False,
            title=f"Median Nov→Dec Retail Price Shift — {sel_sc}",
            xaxis_title="Median Nov→Dec % Change",
            yaxis_title="",
        )
        st.plotly_chart(style_plotly(fig_st, height=390), width="stretch")

    with col_s2:
        st.markdown("#### Why Petrol Matters: Fuel vs. Food Index (2018–2026)")
        fuel_nat = (
            fuel[fuel["date"] >= "2018-01-01"]
            .groupby("date", as_index=False)["fuel_price"]
            .median()
            .sort_values("date")
        )
        rice_nat = (
            monthly[(monthly["commodity"] == "Rice (local)") & (monthly["date"] >= "2018-01-01")]
            .groupby("date", as_index=False)["price"]
            .median()
            .sort_values("date")
        )
        merged_idx = fuel_nat.merge(rice_nat, on="date", how="inner")
        if not merged_idx.empty:
            merged_idx["Fuel Index (2018=100)"] = merged_idx["fuel_price"] / merged_idx["fuel_price"].iloc[0] * 100
            merged_idx["Local Rice Index (2018=100)"] = merged_idx["price"] / merged_idx["price"].iloc[0] * 100
            fig_f = go.Figure()
            fig_f.add_trace(
                go.Scatter(
                    x=merged_idx["date"],
                    y=merged_idx["Fuel Index (2018=100)"],
                    name="Petrol (₦/L, indexed)",
                    line=dict(color=CRIMSON, width=2.4),
                )
            )
            fig_f.add_trace(
                go.Scatter(
                    x=merged_idx["date"],
                    y=merged_idx["Local Rice Index (2018=100)"],
                    name="Local Rice (indexed)",
                    line=dict(color=EMERALD, width=2.4),
                )
            )
            fig_f.update_layout(
                title="Petrol Price Co-Movement with Staple Food (Indexed, 2018=100)",
                yaxis_title="Price Index (Base = 100)",
                xaxis_title="",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(style_plotly(fig_f, height=390), width="stretch")
        st.caption(
            "Because transport costs pass straight into Nigerian market prices, **lagged petrol MoM & YoY returns** are engineered directly into OjaPulse's ML feature set."
        )


# ==============================================================================
# TAB 4: MODEL LAB & TRANSPARENCY
# ==============================================================================
with tab_ml:
    st.markdown("### Model Comparison, Calibration & Error Diagnostics")
    split_info = summary["split_info"]
    st.markdown(
        f"<div class='section-note'><b>Leak-Free Chronological Design:</b> "
        f"TRAIN: <code>{split_info['train_period']}</code> ({split_info['train_rows']:,} rows) · "
        f"VAL: <code>{split_info['val_period']}</code> ({split_info['val_rows']:,} rows, used for model selection & conformal calibration) · "
        f"TEST: <code>{split_info['test_period']}</code> ({split_info['test_rows']:,} unseen 2026 rows).<br>"
        f"<b>Target Engineering:</b> Predicting <code>log(price_t / price_{{t-1}})</code> solves tree-model extrapolation failure during Nigeria's high-inflation regime.</div>",
        unsafe_allow_html=True,
    )

    # Top operational KPIs
    mk1, mk2, mk3, mk4 = st.columns(4)
    with mk1:
        st.markdown(
            kpi_card(
                "Champion Model",
                champ_name.replace("HistGradientBoosting", "HGBoost"),
                f"Selected strictly by lowest VAL MAPE",
            ),
            unsafe_allow_html=True,
        )
    with mk2:
        st.markdown(
            kpi_card(
                "2026 Test MAPE",
                f"{champ_entry['test']['mape_pct']:.2f}%",
                f"95% CI: [{champ_entry['test_ci']['mape_ci_low']:.2f}%, {champ_entry['test_ci']['mape_ci_high']:.2f}%]",
            ),
            unsafe_allow_html=True,
        )
    with mk3:
        st.markdown(
            kpi_card(
                "Conformal 80% Coverage",
                f"{cal_info['test_calibrated_coverage_pct']:.1f}%",
                f"Target: 80.0% · raw VAL: {cal_info['val_raw_coverage_pct']:.1f}%",
            ),
            unsafe_allow_html=True,
        )
    with mk4:
        st.markdown(
            kpi_card(
                "Model Size & Speed",
                f"{champ_entry['size_mb']:.2f} MB",
                f"{champ_entry['infer_ms_per_1k']:.1f} ms / 1K predictions",
            ),
            unsafe_allow_html=True,
        )

    # Comparison table
    rows_tbl = []
    for r in summary["model_comparison"]:
        rows_tbl.append(
            {
                "Model": ("★ " if r["model"] == champ_name else "") + r["model"],
                "VAL MAPE (%)": r["val"]["mape_pct"],
                "TEST MAPE (%)": r["test"]["mape_pct"],
                "95% CI (Test MAPE)": f"[{r['test_ci']['mape_ci_low']:.2f}, {r['test_ci']['mape_ci_high']:.2f}]",
                "TEST MdAPE (%)": r["test"]["mdape_pct"],
                "TEST MAE (₦)": r["test"]["mae_ngn"],
                "TEST RMSE (₦)": r["test"]["rmse_ngn"],
                "TEST WAPE (%)": r["test"]["wape_pct"],
                "Dir. Acc (%)": r["test"]["dir_acc_pct"],
                "Train (s)": r["train_time_s"],
                "Size (MB)": r["size_mb"],
            }
        )
    comp_df = pd.DataFrame(rows_tbl)
    st.dataframe(comp_df, hide_index=True, width="stretch")

    mc1, mc2 = st.columns(2)
    with mc1:
        # Bar chart with 95% bootstrap CI
        fig_comp = go.Figure()
        models_lbl = [r["model"] for r in summary["model_comparison"]]
        mapes = [r["test"]["mape_pct"] for r in summary["model_comparison"]]
        err_hi = [r["test_ci"]["mape_ci_high"] - r["test"]["mape_pct"] for r in summary["model_comparison"]]
        err_lo = [r["test"]["mape_pct"] - r["test_ci"]["mape_ci_low"] for r in summary["model_comparison"]]
        colors = [GOLD if m == champ_name else EMERALD for m in models_lbl]
        fig_comp.add_trace(
            go.Bar(
                x=models_lbl,
                y=mapes,
                marker_color=colors,
                error_y=dict(type="data", symmetric=False, array=err_hi, arrayminus=err_lo, color=PINE),
                text=[f"{v:.2f}%" for v in mapes],
                textposition="outside",
            )
        )
        fig_comp.update_layout(
            title="Test MAPE (%) by Model (with 95% Bootstrap CI)",
            yaxis_title="MAPE (%) — lower is better",
            xaxis_title="",
        )
        st.plotly_chart(style_plotly(fig_comp, height=380), width="stretch")

    with mc2:
        # Feature Importance
        fi_top = feat_imp.head(14).sort_values("importance_mean", ascending=True)
        fig_fi = go.Figure(
            go.Bar(
                x=fi_top["importance_mean"],
                y=fi_top["feature"],
                orientation="h",
                marker_color=EMERALD,
                error_x=dict(type="data", array=fi_top["importance_std"], color=PINE),
            )
        )
        fig_fi.update_layout(
            title="Permutation Feature Importance (Top 14 · 2026 Test Set)",
            xaxis_title="Increase in Log-Return MAE when shuffled",
            yaxis_title="",
        )
        st.plotly_chart(style_plotly(fig_fi, height=380), width="stretch")

    mc3, mc4 = st.columns(2)
    with mc3:
        # Actual vs Predicted
        sample_tp = test_preds.sample(min(1000, len(test_preds)), random_state=42)
        max_v = float(max(sample_tp["price"].max(), sample_tp["pred_price"].max()))
        fig_avp = go.Figure()
        fig_avp.add_trace(
            go.Scatter(
                x=sample_tp["price"],
                y=sample_tp["pred_price"],
                mode="markers",
                marker=dict(size=5, color=EMERALD, opacity=0.45),
                name="2026 Test Observations",
                hovertemplate="Actual: ₦%{x:,.0f}<br>Pred: ₦%{y:,.0f}<extra></extra>",
            )
        )
        fig_avp.add_trace(
            go.Scatter(
                x=[0, max_v],
                y=[0, max_v],
                mode="lines",
                line=dict(color=CRIMSON, dash="dash", width=2),
                name="Perfect Prediction",
            )
        )
        fig_avp.update_layout(
            title=f"Actual vs. Predicted Prices — 2026 Test Set (R² = {champ_entry['test']['r2_price']:.4f})",
            xaxis_title="Actual Price (₦)",
            yaxis_title="Predicted Price (₦)",
            hovermode="closest",
        )
        st.plotly_chart(style_plotly(fig_avp, height=360), width="stretch")

    with mc4:
        # Residual distribution
        clipped_err = np.clip(test_preds["signed_err_pct"].values, -45, 45)
        fig_res = go.Figure(
            go.Histogram(x=clipped_err, nbinsx=45, marker_color=PINE, opacity=0.82, name="% Error")
        )
        fig_res.add_vline(x=0, line_dash="dash", line_color=GOLD, line_width=2.2)
        fig_res.update_layout(
            title="Test Percentage Error Distribution (Pred − Actual) / Actual",
            xaxis_title="Percentage Error (%) [clipped ±45% for display]",
            yaxis_title="Count",
        )
        st.plotly_chart(style_plotly(fig_res, height=360), width="stretch")

    # Slice Error Analysis
    st.markdown("#### Slice-Based Error Analysis & Time-Series CV Stability")
    sl_tab1, sl_tab2, sl_tab3, sl_tab4 = st.tabs(
        ["By Commodity", "By State", "By Month (incl. Dec 2025)", "5-Fold TimeSeries CV"]
    )
    with sl_tab1:
        sc_show = slice_comm.copy()
        sc_show["mae_ngn"] = sc_show["mae_ngn"].map(lambda x: round(x, 1))
        sc_show["mape_pct"] = sc_show["mape_pct"].map(lambda x: round(x, 2))
        sc_show["median_ape_pct"] = sc_show["median_ape_pct"].map(lambda x: round(x, 2))
        sc_show["bias_pct"] = sc_show["bias_pct"].map(lambda x: round(x, 2))
        st.dataframe(
            sc_show.rename(
                columns={
                    "commodity": "Commodity",
                    "category": "Category",
                    "n": "Test Rows",
                    "mae_ngn": "MAE (₦)",
                    "mape_pct": "MAPE (%)",
                    "median_ape_pct": "MdAPE (%)",
                    "bias_pct": "Bias (%)",
                }
            ),
            hide_index=True,
            width="stretch",
        )
    with sl_tab2:
        st.dataframe(slice_state.round(2), hide_index=True, width="stretch")
    with sl_tab3:
        fig_m = px.bar(
            slice_month,
            x="month",
            y="mape_pct",
            color="split",
            barmode="group",
            color_discrete_map={"Val (2025)": GOLD, "Test (2026)": EMERALD},
        )
        fig_m.update_xaxes(tickmode="array", tickvals=list(range(1, 13)), ticktext=[MONTH_NAMES[i] for i in range(1, 13)])
        fig_m.update_layout(
            title="Monthly Forecast Error (MAPE %) — Val (2025) vs Test (2026)",
            xaxis_title="Month",
            yaxis_title="MAPE (%)",
        )
        st.plotly_chart(style_plotly(fig_m, height=340), width="stretch")
    with sl_tab4:
        cv_df = pd.DataFrame(summary["cv_5fold_timeseries"])
        st.dataframe(
            cv_df.rename(
                columns={
                    "fold": "Fold",
                    "val_start": "Val Start",
                    "val_end": "Val End",
                    "mape_pct": "MAPE (%)",
                    "mae_ngn": "MAE (₦)",
                }
            ),
            hide_index=True,
            width="stretch",
        )

    with st.expander("Methodology, Assumptions & Honest Data Limitations"):
        st.markdown(
            f"""
            1. **Data Quality Audit:** Loaded `{audit['raw_rows']:,}` raw rows from WFP/HDX (`{audit['date_min']}` to `{audit['date_max']}`). Zero missing values, zero negative/zero prices, zero duplicate market-commodity-month keys. Kept `{audit['retail_rows_kept']:,}` comparable retail NGN rows (`{audit['rows_dropped_unit_mismatch']}` dropped for unit mismatch).
            2. **Geographic Coverage Limitation:** WFP monitored **13–14 Nigerian states** during 2014–2023, but active **2026** field retail monitoring focuses on **Borno and Yobe** ({audit['markets_2026_nov']} markets updated Nov 2026). Rather than inventing or stale-projecting 2026 prices for unmonitored states (e.g., Lagos/Kano), OjaPulse limits live Dec 2026 forecasts to actively monitored states while displaying all 13+ states in historical seasonality views.
            3. **Why Log-Return Forecasting?** Nigerian nominal food prices climbed sharply between 2022 and 2026. Tree models trained on raw prices cannot extrapolate above their training maximum. Predicting `log(p_t / p_{{t-1}})` and reconstructing `p_hat_t = p_{{t-1}} × exp(r_hat)` makes models inflation-regime resilient.
            4. **Strict Zero-Leakage Discipline:** Every lag, rolling average, national inflation pulse, petrol lag, and commodity-month seasonal prior uses strictly past (`t-1` and earlier) observations. All scalers, imputers, and encoders are fit exclusively on `TRAIN`.
            5. **Conformalized Quantile Intervals:** `HistGradientBoosting` P10/P90 quantile models are calibrated via split-conformal adjustment (`+{cal_info['cqr_adjustment_log']:.4f}` log-return margin from `VAL`) to deliver reliable empirical 80% coverage on unseen 2026 data (**{cal_info['test_calibrated_coverage_pct']:.1f}%** achieved).
            """
        )
