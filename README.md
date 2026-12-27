# 🧺 OjaPulse — Nigeria's Festive Food Price Forecaster

**Built for the 3MTT DeepTech_Ready — *Festivity With Data (Data Santa)* Challenge · Machine Learning & Predictive Analytics Track**

Every December in Nigeria, staple food prices shift sharply under holiday demand, travel logistics, and fuel/transport costs. **OjaPulse** turns **91,216 real World Food Programme (WFP) market records** (`2002-01` to **`2026-11`**) into probabilistic **December 2026–February 2027** retail food price forecasts, calibrated **P10–P90 uncertainty bands**, and an interactive **Festive Basket Budgeter**.

---

## 🎯 Why This Fits *Festivity With Data (Data Santa)*
- **Real December problem:** Families, caterers, and market vendors face unpredictable late-year price spikes on staples like cooking oil, sugar, rice, onions, and tomatoes.
- **Data as a festive gift:** Instead of guessing when to buy, OjaPulse flags which staples carry genuine **December spike risk ("Buy Early")**, quantifies worst-case budget buffers (**P90**), and exports a downloadable holiday shopping plan CSV.
- **100% authentic open data:** Uses real WFP Nigeria Food Prices data from the [Humanitarian Data Exchange (HDX)](https://data.humdata.org/dataset/wfp-food-prices-for-nigeria), updated through **15 November 2026**.

---

## ✨ App Features (`app.py`)
1. **Festive Forecast (Dec 2026 – Feb 2027)**
   - Interactive state & staple selector with live KPI cards (**Nov 2026 actual**, **Dec 2026 P50 forecast**, **80% conformal P10–P90 band**, and **Buy Early / Normal / Wait** signal)
   - Plotly fan chart highlighting past Decembers and the 3-month forecast window
   - Historical December track record for the selected state & staple
   - **Nov 2026 Local Market Spread** bar chart (cheapest vs. priciest monitored markets)
   - Statewide **Festive Spike Radar** (top jumps & most stable staples)
2. **Festive Basket Budgeter**
   - Household presets (*Small 2–3*, *Family 4–6*, *Extended Hosting 8+*) + customizable unit quantities
   - Calculates **Buy-Now (Nov) total**, **Projected Dec total**, **Cautious P90 budget**, and **Estimated Early-Buy Savings**
   - One-click **CSV shopping plan download**
3. **Seasonal Spike Lab (All 14 Nigerian States)**
   - Inflation-adjusted **Commodity × Month seasonality heatmap** across all historical states (2014–2026)
   - Cross-state **Nov→Dec festive shift comparison** (including Lagos, Oyo, Kano, Kaduna, Abia, Borno, Yobe, Adamawa, Katsina, Kebbi, Gombe, Jigawa, Zamfara)
   - **Petrol vs. Local Rice index (2018–2026)** illustrating why lagged fuel prices are engineered into the model
4. **Model Lab & Transparency**
   - Side-by-side comparison of baselines & ML models with **95% bootstrap confidence intervals**
   - Actual vs. predicted scatter, percentage residual histogram, **permutation feature importance**, **5-fold expanding TimeSeriesSplit CV**, and **slice error analysis** (by commodity, state, and month incl. Dec 2025)

---

## 🧠 ML Methodology & Key Results

### Strict Leak-Free Pipeline
- **Data Audit:** 91,216 raw WFP records → **0 nulls**, **0 non-positive prices**, **0 duplicate market-commodity-month keys**. Filtered to **69,734 comparable Retail NGN** records (unit mismatches removed).
- **Stationary Target Engineering:** Nigeria experienced sharp inflation in 2024 (median MoM `+4.55%`), disinflation in 2025 (`-0.66%`), and skewed volatility in 2026 (`+0.32%` median, `+5.90%` mean). Rather than fitting trees to non-stationary raw NGN prices (which cannot extrapolate) or adding monotonic `year_idx` trends, OjaPulse predicts **monthly log returns**:
  ```
  r_t = log(price_t / price_{t-1})  ->  p_hat_t = price_{t-1} * exp(r_hat_t)
  ```
- **Exogenous & Festive Features (strictly `t-1` and earlier):** Lagged returns (`1, 2, 3, 6, 12m`), rolling means & volatility, mean-reversion ratios (`price / MA6`, `price / MA12`), national food inflation pulse, **lagged state petrol (fuel) returns**, cyclical month encodings, holiday indicators (`is_december`, `is_nov_dec`, `is_january`), and train-only `(commodity, month)` seasonal priors.
- **Chronological Split:**
  - `TRAIN`: `2014–2024` (**13,962** rows across all historical states)
  - `VAL`: `2025` (**615** rows — model selection & conformal calibration)
  - `TEST`: `2026 Jan–Nov` (**550** unseen out-of-time rows)

### Model Comparison (Fixed Chronological Splits)

| Model | VAL MAPE (%) | TEST MAPE (%) | 95% Bootstrap CI | TEST MdAPE (%) | TEST MAE (₦) | TEST WAPE (%) | Dir. Acc (%) | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive (Last Month) | 11.40% | 9.47% | [7.82, 11.54] | 4.60% | ₦186.83 | 7.80% | 0.0% | — |
| Seasonal Naive (Train Prior) | 11.84% | 9.68% | [8.02, 11.80] | 5.05% | ₦190.20 | 7.94% | 39.5% | — |
| Ridge Regression | 12.18% | 10.57% | [9.00, 12.58] | 6.38% | ₦212.58 | 8.87% | **61.3%** | 0.004 |
| **★ Huber Robust Linear (Champion)** | **11.67%** | 9.95% | [8.29, 12.08] | 5.23% | ₦197.00 | 8.22% | 56.2% | **0.006** |
| Random Forest | 12.51% | 9.82% | [8.33, 11.60] | 5.43% | ₦198.15 | 8.27% | 55.2% | 0.662 |
| HistGradientBoosting (MSE) | 15.11% | 10.59% | [9.15, 12.19] | 6.42% | ₦221.04 | 9.22% | 52.4% | 0.202 |
| HistGradientBoosting (MAE) | 12.32% | **9.62%** | [7.97, 11.72] | **4.87%** | **₦190.82** | **7.96%** | 56.2% | 0.220 |

- **Champion selected strictly by lowest Validation MAPE** (`Huber Robust Linear` — `11.67%` VAL MAPE, `0.006 MB`, zero test peeking).
- **Conformalized 80% Intervals (P10–P90):** Raw `VAL` quantile coverage was `69.4%`. After split-conformal calibration (`+0.0256` log-return margin), unseen **2026 TEST coverage reached `80.7%`** (nominal target: **`80.0%`**!).
- **5-Fold Expanding TimeSeriesSplit CV (2018–2024):** Stable `7.46%` – `8.88%` MAPE across macro regimes.

### Live December 2026 Headline Signals (50 Active State-Staple Series)
- **Median predicted Dec 2026 shift vs. Nov 2026:** **`+1.14%`**
- **Staples flagged `Buy Early (≥ +3%)`:** **9 of 50** active series
- **Top predicted increases:**
  - Yobe — Vegetable Oil (L): `₦2,000` → **`₦2,146` (`+7.3%`)**
  - Yobe — Sugar (500g): `₦900` → **`₦964` (`+7.1%`)**
  - Borno — Sugar (500g): `₦1,150` → **`₦1,220` (`+6.1%`)**
  - Borno — Vegetable Oil (L): `₦3,688` → **`₦3,905` (`+5.9%`)**
  - Yobe — Onions (0.5kg): `₦500` → **`₦523` (`+4.5%`)**

### Honest Data Limitations & Ethics
- **Geographic scope:** WFP monitored **13–14 states** through 2023, while active **2026** field retail monitoring focuses on **Borno & Yobe** (14 active markets in Nov 2026). Rather than inventing or stale-projecting 2026 figures for Lagos or Kano, live forecasts cover actively monitored states only; all historical states appear in the Seasonal Spike Lab.
- **Perishable volatility:** Fresh produce (tomatoes, onions, spinach) naturally shows wider error bands than shelf-stable grains and oils.
- **Disclaimer:** Probabilistic ML forecasts are for educational & household-budgeting guidance, not official NBS statistics or financial advice.

---

## 📁 Project Structure
```text
ojapulse/
├── app.py                              # Interactive Streamlit web application
├── src/
│   ├── train_pipeline.py               # Leak-free end-to-end training & forecasting pipeline
│   └── build_notebook.py               # Generates documented Jupyter notebook from real artifacts
├── notebooks/
│   └── OjaPulse_ML_Pipeline.ipynb      # Full narrated ML walkthrough
├── artifacts/                          # Compact CSVs, metrics JSON & champion model bundle
├── .streamlit/config.toml              # Emerald & festive gold theme
├── requirements.txt                    # Deployment dependencies
└── README.md
```

---

## 🚀 Run Locally
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Re-download WFP dataset into data/wfp_food_prices_nga.csv & retrain
python src/train_pipeline.py

# 3. Launch the interactive app
streamlit run app.py
```
*(All trained artifacts are pre-committed in `artifacts/`, so `streamlit run app.py` launches instantaneously without retraining!)*

---

## ☁️ Deploy Free to Streamlit Community Cloud (2 Minutes)
1. Push this repository to GitHub (the raw 11 MB CSV is excluded via `.gitignore`; compact `artifacts/` power the live app cleanly!).
2. Visit [share.streamlit.io](https://share.streamlit.io) → **New app** → select your GitHub repo & branch.
3. Set **Main file path** to `app.py` → click **Deploy**.
4. Share the live `https://*.streamlit.app` URL on `bit.ly/DataSanta`!
