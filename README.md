# 🧺 OjaPulse

**Smart food-price foresight for Nigerian markets.**

[![Live Demo](https://img.shields.io/badge/Live%20App-ojapulse.streamlit.app-0B6E4F?style=for-the-badge)](https://ojapulse.streamlit.app/)

OjaPulse turns **91,216 real World Food Programme (WFP) market records** (`2002-01` to `2026-11`) plus **18 months of official NBS *Selected Food Price Watch* snapshots** into probabilistic **December 2026 – February 2027** retail food price forecasts, calibrated **80% uncertainty ranges (P10–P90)**, regional benchmarks across **all 6 geopolitical zones**, and an interactive **Festive Basket Budgeter** — helping families, caterers, and market vendors spot likely price spikes early and shop smarter.

---

## Key Features
- **Price Forecasts (Dec 2026 – Feb 2027):** Interactive state & staple fan charts with likely price ranges, plain-English buying signals (*Buy Early*, *Normal Shift*, *Wait / Flexible*), historical December track records, and cheapest-vs-priciest local market spreads.
- **Basket Budgeter:** Household presets (*Small*, *Family*, *Hosting*) with custom quantities, **Buy-Now vs. Projected Dec totals**, **P90 safe budget buffer**, estimated early-buy savings, and downloadable CSV shopping lists.
- **Nigeria Regions (All 6 Geopolitical Zones · NBS):** Compare **42 everyday staples** (incl. Garri, Bread, Plantain, Brown Beans, Beef, Catfish, Crayfish, Eggs, Yam) across **South West, South East, South South, North Central, North West, and North East**, with official NBS highest/lowest states, 18-month trends (`Nov 2024 – May 2026`), and downloadable CSV tables.
- **Seasonality Lab (14 States):** Inflation-adjusted monthly seasonality heatmap showing harvest dips and December spikes across 14 Nigerian states (including Lagos, Kano, Oyo, Kaduna, Abia, Borno, Yobe, Adamawa, Katsina, Kebbi, Gombe, Jigawa, Zamfara, and Sokoto), plus Petrol vs. Local Rice co-movement since 2018.
- **Model Lab:** Transparent side-by-side benchmarks with 95% bootstrap confidence intervals, actual vs. predicted diagnostics, permutation feature importance, 5-fold expanding time-series cross-validation, and error breakdowns by item, state, and month.

---

## Data Coverage
| Scope | Coverage | Period | Source |
|---|---|---|---|
| **Live Dec 2026 – Feb 2027 ML Forecasts** | **2 states** (Borno & Yobe · 14 active markets · 50 state-staple series) | Up to `2026-11-15` | [WFP Nigeria Food Prices (HDX)](https://data.humdata.org/dataset/wfp-food-prices-for-nigeria) |
| **National & 6-Zone Benchmark** | **All 36 states + FCT** (6 geopolitical zones · 42 staples + highest/lowest state) | `2024-11` – `2026-05` (18 snapshots) | NBS *Selected Food Price Watch* (via public Parquet mirror) |
| **Historical Seasonality & Training** | **14 Nigerian states** (`69,734` retail NGN records) | `2002-01` – `2026-11` | WFP Nigeria Food Prices (HDX) |

> **Data freshness note:** WFP (updated Nov 2026) powers the live Dec 2026 ML forecasts exclusively, while the NBS 6-zone snapshot (latest mirror: May 2026) gives nationwide regional context without mixing stale data into the forecasting model.

---

## ML Methodology & Verified Results
- **Stationary log-return target:** Models predict `log(price_t / price_{t-1})` instead of raw NGN prices so predictions remain reliable across Nigeria's inflation shifts (`+4.55%` median MoM in 2024 vs. `-0.66%` in 2025), without extrapolating monotonic calendar trends.
- **Strictly lagged features (`t-1` and earlier):** Autoregressive returns, volatility, mean-reversion ratios (`price / MA6`, `MA12`), national food inflation pulse, **lagged state petrol (fuel) returns**, cyclical month encodings, and train-only `(commodity, month)` seasonal priors.
- **Fixed chronological split:** Train `2014–2024` (13,962 rows) → Validation `2025` (615 rows) → Test `2026 Jan–Nov` (550 unseen rows).

| Model | Val MAPE (%) | Test MAPE (%) | 95% CI | MdAPE (%) | MAE (₦) | Dir. Acc (%) |
|---|---:|---:|---:|---:|---:|---:|
| Naive (Last Month) | 11.40% | 9.47% | [7.82, 11.54] | 4.60% | ₦186.83 | 0.0% |
| Seasonal Naive (Train Prior) | 11.84% | 9.68% | [8.02, 11.80] | 5.05% | ₦190.20 | 39.5% |
| Ridge Regression | 12.18% | 10.57% | [9.00, 12.58] | 6.38% | ₦212.58 | **61.3%** |
| **★ Huber Robust Linear (Selected)** | **11.67%** | 9.95% | [8.29, 12.08] | 5.23% | ₦197.00 | 56.2% |
| Random Forest | 12.51% | 9.82% | [8.33, 11.60] | 5.43% | ₦198.15 | 55.2% |
| HistGradientBoosting (MSE) | 15.11% | 10.59% | [9.15, 12.19] | 6.42% | ₦221.04 | 52.4% |
| HistGradientBoosting (MAE) | 12.32% | **9.62%** | [7.97, 11.72] | **4.87%** | **₦190.82** | 56.2% |

- **Uncertainty calibration:** Conformalized `HistGradientBoosting` P10/P90 quantile intervals achieved **`80.7%` empirical coverage** on unseen 2026 data (target: `80.0%`).
- **Expanding Time-Series CV (2018–2024):** Stable `7.46%` – `8.88%` MAPE across macro regimes.

### December 2026 Headline Signals
- Median shift vs. Nov 2026: **`+1.1%`** across 50 active series (`9` items flagged **Buy Early**, ≥ +3%)
- Top projected increases: Yobe Vegetable Oil (**+7.3%**), Yobe Sugar (**+7.1%**), Borno Sugar (**+6.1%**), Borno Vegetable Oil (**+5.9%**), Yobe Onions (**+4.5%**)

---

## Project Structure
```text
ojapulse/
├── app.py                              # Interactive Streamlit web app
├── src/
│   ├── train_pipeline.py               # Leak-free WFP training & forecasting pipeline
│   ├── fetch_nbs_zones.py              # Fetches & normalizes NBS 6-zone Parquet tables
│   └── build_notebook.py               # Generates narrated ML notebook from metrics
├── notebooks/
│   └── OjaPulse_ML_Pipeline.ipynb      # Step-by-step ML walkthrough
├── artifacts/                          # Compact CSVs, metrics JSON & model bundle (~1.9 MB)
├── .streamlit/config.toml              # Theme configuration
└── requirements.txt
```

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Pre-trained artifacts are bundled in `artifacts/`, so the app launches immediately. To retrain after updating `data/wfp_food_prices_nga.csv`, run `python src/train_pipeline.py`.

## Roadmap
- Integrate **NBS *Selected Food Price Watch*** to expand live monthly coverage to **all 36 states + FCT**
- Add **USD/NGN FX** and **diesel** series as additional macro features
- Add scheduled monthly forecast refresh and shareable WhatsApp/social summary cards

## Disclaimer
Forecasts are probabilistic ML estimates based on historical WFP market data — intended for budgeting and educational insight, not official statistics or financial advice.
