"""
OjaPulse — Nigeria's Festive Food Price Forecaster
End-to-end leak-free ML training, evaluation, and December 2026–February 2027 forecasting pipeline.

Data source:
    World Food Programme (WFP) — Nigeria Food Prices (HDX)
    https://data.humdata.org/dataset/wfp-food-prices-for-nigeria
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "wfp_food_prices_nga.csv"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

FUEL_COMMODITY = "Fuel (petrol-gasoline)"
RANDOM_STATE = 42

TRAIN_END = pd.Timestamp("2024-12-31")
VAL_START = pd.Timestamp("2025-01-01")
VAL_END = pd.Timestamp("2025-12-31")
TEST_START = pd.Timestamp("2026-01-01")

FORECAST_DATES = [
    pd.Timestamp("2026-12-15"),
    pd.Timestamp("2027-01-15"),
    pd.Timestamp("2027-02-15"),
]

NUMERIC_FEATURES = [
    "month",
    "month_sin",
    "month_cos",
    "is_december",
    "is_nov_dec",
    "is_january",
    "quarter",
    "ret_lag_1",
    "ret_lag_2",
    "ret_lag_3",
    "ret_lag_6",
    "same_month_last_yr_ret",
    "mom_3m_mean",
    "mom_6m_mean",
    "mom_12m_mean",
    "mom_3m_std",
    "mom_6m_std",
    "price_vs_ma6",
    "price_vs_ma12",
    "yoy_inflation_prev",
    "n_markets_prev",
    "national_food_mom_prev",
    "fuel_mom_prev",
    "fuel_mom_3m",
    "fuel_yoy_prev",
    "commodity_month_prior_ret",
]

CATEGORICAL_FEATURES = ["commodity", "admin1", "category"]


def load_and_audit_data(path: Path) -> tuple[pd.DataFrame, dict]:
    """Load WFP CSV, audit quality/coverage, and return clean retail NGN rows."""
    raw = pd.read_csv(path, low_memory=False)
    raw["date"] = pd.to_datetime(raw["date"])

    audit = {
        "raw_rows": int(len(raw)),
        "raw_columns": list(raw.columns),
        "null_count": int(raw.isna().sum().sum()),
        "non_positive_prices": int((raw["price"] <= 0).sum()),
        "duplicate_keys": int(
            raw.duplicated(subset=["date", "market", "commodity", "unit", "pricetype"]).sum()
        ),
        "date_min": raw["date"].min().strftime("%Y-%m-%d"),
        "date_max": raw["date"].max().strftime("%Y-%m-%d"),
        "total_states": int(raw["admin1"].nunique()),
        "total_markets": int(raw["market"].nunique()),
        "total_commodities": int(raw["commodity"].nunique()),
        "price_types": {k: int(v) for k, v in raw["pricetype"].value_counts().items()},
        "price_flags": {k: int(v) for k, v in raw["priceflag"].value_counts().items()},
    }

    # Keep valid retail NGN prices
    df = raw[
        (raw["pricetype"] == "Retail")
        & (raw["currency"] == "NGN")
        & (raw["price"] > 0)
        & (raw["priceflag"].isin(["actual", "aggregate", "actual,aggregate"]))
    ].copy()

    # Keep only the dominant unit per commodity so prices are strictly comparable
    dom_units = (
        df.groupby(["commodity", "unit"])
        .size()
        .reset_index(name="n")
        .sort_values(["commodity", "n"], ascending=[True, False])
        .drop_duplicates("commodity")[["commodity", "unit"]]
    )
    rows_before_unit = len(df)
    df = df.merge(dom_units, on=["commodity", "unit"], how="inner")
    audit["rows_dropped_unit_mismatch"] = int(rows_before_unit - len(df))
    audit["retail_rows_kept"] = int(len(df))

    # Track 2026 active states vs historical coverage
    df_2026 = df[df["date"] >= TEST_START]
    audit["states_2026"] = sorted(df_2026["admin1"].unique().tolist())
    audit["states_all_retail"] = sorted(df["admin1"].unique().tolist())
    audit["markets_2026_nov"] = int(
        df[df["date"] == df["date"].max()]["market"].nunique()
    )
    audit["commodities_2026_nov"] = int(
        df[df["date"] == df["date"].max()]["commodity"].nunique()
    )

    return df, audit


def build_monthly_panels(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate retail prices to monthly state-commodity medians + separate petrol series."""
    # Separate petrol (exogenous feature)
    fuel_raw = df[df["commodity"] == FUEL_COMMODITY].copy()
    food_raw = df[df["commodity"] != FUEL_COMMODITY].copy()

    # Normalize dates to mid-month timestamp
    for d in (fuel_raw, food_raw):
        d["month_start"] = d["date"].dt.to_period("M").dt.to_timestamp()
        d["date"] = d["month_start"] + pd.Timedelta(days=14)

    # Monthly state-level petrol median + national median fallback
    fuel_state = (
        fuel_raw.groupby(["admin1", "date"], as_index=False)["price"]
        .median()
        .rename(columns={"price": "fuel_price"})
    )
    fuel_nat = (
        fuel_raw.groupby("date", as_index=False)["price"]
        .median()
        .rename(columns={"price": "fuel_price_nat"})
    )

    # Build complete fuel monthly grid per state with national fallback & forward-fill (no future leak)
    all_dates = pd.date_range(food_raw["date"].min(), food_raw["date"].max(), freq="MS") + pd.Timedelta(days=14)
    all_states = sorted(food_raw["admin1"].unique())
    grid = pd.MultiIndex.from_product([all_states, all_dates], names=["admin1", "date"]).to_frame(index=False)
    fuel_panel = grid.merge(fuel_state, on=["admin1", "date"], how="left").merge(fuel_nat, on="date", how="left")
    fuel_panel["fuel_price"] = fuel_panel["fuel_price"].fillna(fuel_panel["fuel_price_nat"])
    fuel_panel = fuel_panel.sort_values(["admin1", "date"])
    fuel_panel["fuel_price"] = fuel_panel.groupby("admin1")["fuel_price"].ffill()
    fuel_panel["fuel_mom"] = fuel_panel.groupby("admin1")["fuel_price"].transform(
        lambda s: np.log(s / s.shift(1))
    )
    fuel_panel["fuel_mom_prev"] = fuel_panel.groupby("admin1")["fuel_mom"].shift(1)
    fuel_panel["fuel_mom_3m"] = fuel_panel.groupby("admin1")["fuel_mom"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )
    fuel_panel["fuel_yoy_prev"] = fuel_panel.groupby("admin1")["fuel_price"].transform(
        lambda s: np.log(s.shift(1) / s.shift(13))
    )

    # Monthly state-commodity food panel
    monthly = (
        food_raw.groupby(["admin1", "commodity", "unit", "category", "date"], as_index=False)
        .agg(
            price=("price", "median"),
            price_min=("price", "min"),
            price_max=("price", "max"),
            n_markets=("market", "nunique"),
        )
        .sort_values(["admin1", "commodity", "date"])
        .reset_index(drop=True)
    )

    # Filter out ultra-sparse series (< 18 observed months) for ML modeling stability
    counts = monthly.groupby(["admin1", "commodity"]).size().reset_index(name="n_obs")
    valid_keys = counts[counts["n_obs"] >= 18][["admin1", "commodity"]]
    monthly_model = monthly.merge(valid_keys, on=["admin1", "commodity"], how="inner")

    return monthly_model, fuel_panel[["admin1", "date", "fuel_price", "fuel_mom_prev", "fuel_mom_3m", "fuel_yoy_prev"]]


def compute_historical_seasonality(monthly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute historical MoM seasonal indices and Nov->Dec festive spikes across all states."""
    df = monthly.sort_values(["admin1", "commodity", "date"]).copy()
    df["prev_date"] = df.groupby(["admin1", "commodity"])["date"].shift(1)
    df["month_gap"] = (df["date"].dt.year - df["prev_date"].dt.year) * 12 + (
        df["date"].dt.month - df["prev_date"].dt.month
    )
    df["prev_price"] = df.groupby(["admin1", "commodity"])["price"].shift(1)
    df = df[df["month_gap"] == 1].copy()
    df["mom_pct"] = (df["price"] / df["prev_price"] - 1.0) * 100.0
    df["log_ret"] = np.log(df["price"] / df["prev_price"])
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year

    # Monthly excess return vs each series-year's average monthly return (removes general inflation!)
    yr_mean = df.groupby(["admin1", "commodity", "year"])["log_ret"].transform("mean")
    df["seasonal_excess_pct"] = (np.exp(df["log_ret"] - yr_mean) - 1.0) * 100.0

    # Commodity × Month seasonality (for heatmap)
    season_comm = (
        df.groupby(["commodity", "month"], as_index=False)
        .agg(
            median_mom_pct=("mom_pct", "median"),
            median_excess_pct=("seasonal_excess_pct", "median"),
            n_obs=("mom_pct", "size"),
        )
    )

    # State × Commodity December festive shift (Nov -> Dec)
    dec_df = df[df["month"] == 12].copy()
    dec_state = (
        dec_df.groupby(["admin1", "commodity"], as_index=False)
        .agg(
            avg_dec_mom_pct=("mom_pct", "mean"),
            med_dec_mom_pct=("mom_pct", "median"),
            med_dec_excess_pct=("seasonal_excess_pct", "median"),
            dec_years=("year", "nunique"),
            pct_years_increased=("mom_pct", lambda s: float((s > 0).mean() * 100.0)),
            max_year=("year", "max"),
        )
    )
    return season_comm, dec_state


def engineer_features(monthly: pd.DataFrame, fuel_panel: pd.DataFrame) -> pd.DataFrame:
    """Build strictly leak-free supervised features for log MoM return prediction."""
    df = monthly.sort_values(["admin1", "commodity", "date"]).copy()
    g = df.groupby(["admin1", "commodity"])

    df["prev_date"] = g["date"].shift(1)
    df["month_gap"] = (df["date"].dt.year - df["prev_date"].dt.year) * 12 + (
        df["date"].dt.month - df["prev_date"].dt.month
    )

    # Only use consecutive monthly transitions for true MoM returns
    df["prev_price"] = g["price"].shift(1)
    df["n_markets_prev"] = g["n_markets"].shift(1)
    df["log_price"] = np.log(df["price"])
    df["log_ret"] = np.where(df["month_gap"] == 1, df["log_price"] - np.log(df["prev_price"]), np.nan)

    # Strictly lagged autoregressive features (only t-1 and earlier!)
    df["ret_lag_1"] = g["log_ret"].shift(1)
    df["ret_lag_2"] = g["log_ret"].shift(2)
    df["ret_lag_3"] = g["log_ret"].shift(3)
    df["ret_lag_6"] = g["log_ret"].shift(6)
    df["same_month_last_yr_ret"] = g["log_ret"].shift(12)

    df["mom_3m_mean"] = g["log_ret"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    df["mom_6m_mean"] = g["log_ret"].transform(lambda s: s.shift(1).rolling(6, min_periods=2).mean())
    df["mom_12m_mean"] = g["log_ret"].transform(lambda s: s.shift(1).rolling(12, min_periods=3).mean())
    df["mom_3m_std"] = g["log_ret"].transform(lambda s: s.shift(1).rolling(3, min_periods=2).std())
    df["mom_6m_std"] = g["log_ret"].transform(lambda s: s.shift(1).rolling(6, min_periods=3).std())

    ma6_prev = g["price"].transform(lambda s: s.shift(1).rolling(6, min_periods=2).mean())
    ma12_prev = g["price"].transform(lambda s: s.shift(1).rolling(12, min_periods=4).mean())
    df["price_vs_ma6"] = np.log(df["prev_price"] / ma6_prev)
    df["price_vs_ma12"] = np.log(df["prev_price"] / ma12_prev)
    df["yoy_inflation_prev"] = np.log(df["prev_price"] / g["price"].shift(13))
    df["log_prev_price"] = np.log(df["prev_price"])

    # Cross-commodity national food inflation pulse at t-1 (strictly past!)
    nat_mom = (
        df.groupby("date", as_index=False)["log_ret"]
        .median()
        .rename(columns={"log_ret": "nat_food_mom"})
        .sort_values("date")
    )
    nat_mom["national_food_mom_prev"] = nat_mom["nat_food_mom"].shift(1)
    df = df.merge(nat_mom[["date", "national_food_mom_prev"]], on="date", how="left")

    # Calendar / festive features
    df["month"] = df["date"].dt.month
    df["month_sin"] = np.sin(2.0 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * df["month"] / 12.0)
    df["is_december"] = (df["month"] == 12).astype(int)
    df["is_nov_dec"] = df["month"].isin([11, 12]).astype(int)
    df["is_january"] = (df["month"] == 1).astype(int)
    df["quarter"] = df["date"].dt.quarter
    df["year_idx"] = df["date"].dt.year - 2014

    # Merge strictly lagged petrol features
    df = df.merge(fuel_panel.drop(columns=["fuel_price"]), on=["admin1", "date"], how="left")

    # Target: true consecutive MoM log return
    df["target_log_ret"] = df["log_ret"]

    # Keep rows with valid target and at least lag_1 available
    model_df = df[
        df["target_log_ret"].notna()
        & df["prev_price"].notna()
        & (df["month_gap"] == 1)
    ].copy()

    return model_df


def attach_train_prior(
    df: pd.DataFrame, prior_map: dict[tuple[str, int], float], global_med: float
) -> pd.Series:
    return pd.Series(
        [prior_map.get((c, int(m)), global_med) for c, m in zip(df["commodity"], df["month"])],
        index=df.index,
        name="commodity_month_prior_ret",
    )


def compute_metrics(
    y_true_price: np.ndarray,
    y_pred_price: np.ndarray,
    y_true_ret: np.ndarray,
    y_pred_ret: np.ndarray,
    prev_price: np.ndarray,
) -> dict:
    """Compute price-space and return-space metrics aligned to household/vendor impact."""
    mae = mean_absolute_error(y_true_price, y_pred_price)
    rmse = np.sqrt(mean_squared_error(y_true_price, y_pred_price))
    abs_pct_err = np.abs(y_true_price - y_pred_price) / np.maximum(y_true_price, 1e-6)
    mape = float(np.mean(abs_pct_err) * 100.0)
    mdape = float(np.median(abs_pct_err) * 100.0)
    wape = float(np.sum(np.abs(y_true_price - y_pred_price)) / np.sum(y_true_price) * 100.0)
    r2_price = float(r2_score(y_true_price, y_pred_price))
    r2_ret = float(r2_score(y_true_ret, y_pred_ret))
    # Directional accuracy: did we get up/down (sign) right? Ignore exact zero true changes
    nonzero = np.abs(y_true_price - prev_price) > 1e-6
    dir_acc = (
        float(
            np.mean(
                np.sign(y_pred_price[nonzero] - prev_price[nonzero])
                == np.sign(y_true_price[nonzero] - prev_price[nonzero])
            )
            * 100.0
        )
        if nonzero.any()
        else float("nan")
    )
    return {
        "mae_ngn": round(float(mae), 2),
        "rmse_ngn": round(float(rmse), 2),
        "mape_pct": round(mape, 2),
        "mdape_pct": round(mdape, 2),
        "wape_pct": round(wape, 2),
        "r2_price": round(r2_price, 4),
        "r2_log_ret": round(r2_ret, 4),
        "dir_acc_pct": round(dir_acc, 2),
    }


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 500, seed: int = 42) -> dict:
    """Compute 95% bootstrap confidence intervals for MAE and MAPE."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    abs_err = np.abs(y_true - y_pred)
    ape = abs_err / np.maximum(y_true, 1e-6) * 100.0
    maes = np.empty(n_boot)
    mapes = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        maes[i] = np.mean(abs_err[idx])
        mapes[i] = np.mean(ape[idx])
    return {
        "mae_ci_low": round(float(np.percentile(maes, 2.5)), 2),
        "mae_ci_high": round(float(np.percentile(maes, 97.5)), 2),
        "mape_ci_low": round(float(np.percentile(mapes, 2.5)), 2),
        "mape_ci_high": round(float(np.percentile(mapes, 97.5)), 2),
    }


def build_pipelines() -> dict[str, Pipeline]:
    """Create reproducible scikit-learn pipelines for linear, bagging, and boosting models."""
    linear_pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    tree_pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    hgb_cat_idx = list(range(len(NUMERIC_FEATURES), len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)))

    models = {
        "Ridge Regression": Pipeline(
            [("pre", linear_pre), ("model", Ridge(alpha=250.0, random_state=RANDOM_STATE))]
        ),
        "Huber Robust Linear": Pipeline(
            [("pre", linear_pre), ("model", HuberRegressor(alpha=80.0, epsilon=1.25, max_iter=500))]
        ),
        "Random Forest": Pipeline(
            [
                ("pre", tree_pre),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=220,
                        max_depth=8,
                        min_samples_leaf=30,
                        max_features=0.45,
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting (MSE)": Pipeline(
            [
                ("pre", tree_pre),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        loss="squared_error",
                        learning_rate=0.04,
                        max_iter=250,
                        max_leaf_nodes=15,
                        min_samples_leaf=60,
                        l2_regularization=12.0,
                        categorical_features=hgb_cat_idx,
                        early_stopping=True,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting (MAE)": Pipeline(
            [
                ("pre", tree_pre),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        loss="absolute_error",
                        learning_rate=0.04,
                        max_iter=300,
                        max_leaf_nodes=15,
                        min_samples_leaf=60,
                        l2_regularization=12.0,
                        categorical_features=hgb_cat_idx,
                        early_stopping=True,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }
    return models


def build_quantile_pipeline(quantile: float) -> Pipeline:
    tree_pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    hgb_cat_idx = list(range(len(NUMERIC_FEATURES), len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)))
    return Pipeline(
        [
            ("pre", tree_pre),
            (
                "model",
                HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=quantile,
                    learning_rate=0.05,
                    max_iter=300,
                    max_leaf_nodes=25,
                    min_samples_leaf=35,
                    l2_regularization=1.0,
                    categorical_features=hgb_cat_idx,
                    early_stopping=True,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_single_step_features(
    history_df: pd.DataFrame,
    fuel_state_hist: pd.DataFrame,
    nat_mom_hist: pd.Series,
    prior_map: dict[tuple[str, int], float],
    global_med: float,
    target_date: pd.Timestamp,
) -> pd.DataFrame:
    """Construct features for forecasting `target_date` across all active Nov-2026 series."""
    rows = []
    month = int(target_date.month)
    for (state, commodity), grp in history_df.groupby(["admin1", "commodity"]):
        grp = grp.sort_values("date")
        if len(grp) < 3:
            continue
        prices = grp["price"].values
        dates = grp["date"].values
        rets = np.diff(np.log(prices))
        # Align consecutive gaps only
        month_diffs = (
            pd.Series(dates).dt.to_period("M").astype(int).diff().iloc[1:].values
        )
        rets_clean = np.where(month_diffs == 1, rets, np.nan)

        prev_price = float(prices[-1])
        unit = grp["unit"].iloc[-1]
        category = grp["category"].iloc[-1]
        n_markets_prev = float(grp["n_markets"].iloc[-1])

        def lag_ret(k: int) -> float:
            idx = len(rets_clean) - k
            return float(rets_clean[idx]) if idx >= 0 and np.isfinite(rets_clean[idx]) else np.nan

        def roll_stat(k: int, func: str) -> float:
            vals = rets_clean[max(0, len(rets_clean) - k) :]
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0 or (func == "std" and len(vals) < 2):
                return np.nan
            return float(np.mean(vals) if func == "mean" else np.std(vals, ddof=1))

        ma6_prev = float(np.mean(prices[max(0, len(prices) - 6) :]))
        ma12_prev = float(np.mean(prices[max(0, len(prices) - 12) :]))
        yoy_prev = float(np.log(prev_price / prices[-13])) if len(prices) >= 13 else np.nan

        # Fuel features at t-1 (latest observed state fuel)
        f_grp = fuel_state_hist[fuel_state_hist["admin1"] == state].sort_values("date")
        if len(f_grp) >= 2:
            fp = f_grp["fuel_price"].values
            f_rets = np.diff(np.log(fp))
            fuel_mom_prev = float(f_rets[-1]) if np.isfinite(f_rets[-1]) else np.nan
            fuel_mom_3m = float(np.nanmean(f_rets[-3:])) if len(f_rets) >= 1 else np.nan
            fuel_yoy_prev = float(np.log(fp[-1] / fp[-13])) if len(fp) >= 13 else np.nan
        else:
            fuel_mom_prev = fuel_mom_3m = fuel_yoy_prev = np.nan

        nat_prev = float(nat_mom_hist.iloc[-1]) if len(nat_mom_hist) > 0 else 0.0

        rows.append(
            {
                "admin1": state,
                "commodity": commodity,
                "unit": unit,
                "category": category,
                "date": target_date,
                "prev_price": prev_price,
                "month": month,
                "month_sin": float(np.sin(2.0 * np.pi * month / 12.0)),
                "month_cos": float(np.cos(2.0 * np.pi * month / 12.0)),
                "is_december": int(month == 12),
                "is_nov_dec": int(month in (11, 12)),
                "is_january": int(month == 1),
                "quarter": int(target_date.quarter),
                "year_idx": int(target_date.year - 2014),
                "ret_lag_1": lag_ret(1),
                "ret_lag_2": lag_ret(2),
                "ret_lag_3": lag_ret(3),
                "ret_lag_6": lag_ret(6),
                "same_month_last_yr_ret": lag_ret(12),
                "mom_3m_mean": roll_stat(3, "mean"),
                "mom_6m_mean": roll_stat(6, "mean"),
                "mom_12m_mean": roll_stat(12, "mean"),
                "mom_3m_std": roll_stat(3, "std"),
                "mom_6m_std": roll_stat(6, "std"),
                "price_vs_ma6": float(np.log(prev_price / ma6_prev)),
                "price_vs_ma12": float(np.log(prev_price / ma12_prev)),
                "yoy_inflation_prev": yoy_prev,
                "log_prev_price": float(np.log(prev_price)),
                "n_markets_prev": n_markets_prev,
                "national_food_mom_prev": nat_prev,
                "fuel_mom_prev": fuel_mom_prev,
                "fuel_mom_3m": fuel_mom_3m,
                "fuel_yoy_prev": fuel_yoy_prev,
                "commodity_month_prior_ret": float(prior_map.get((commodity, month), global_med)),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.perf_counter()
    print("[1/7] Loading & auditing WFP Nigeria Food Prices dataset...")
    retail_df, audit = load_and_audit_data(DATA_PATH)
    print(f"      Raw rows: {audit['raw_rows']:,} | Retail kept: {audit['retail_rows_kept']:,}")
    print(f"      Date span: {audit['date_min']} -> {audit['date_max']} | 2026 active states: {audit['states_2026']}")

    print("[2/7] Building monthly state-commodity panels & fuel macro series...")
    monthly_df, fuel_panel = build_monthly_panels(retail_df)
    season_comm, dec_state = compute_historical_seasonality(monthly_df)
    print(f"      Monthly panel rows: {len(monthly_df):,} | Series: {monthly_df.groupby(['admin1','commodity']).ngroups}")

    print("[3/7] Engineering leak-free features & chronological splits...")
    model_df = engineer_features(monthly_df, fuel_panel)
    train_df = model_df[model_df["date"] <= TRAIN_END].copy()
    val_df = model_df[(model_df["date"] >= VAL_START) & (model_df["date"] <= VAL_END)].copy()
    test_df = model_df[model_df["date"] >= TEST_START].copy()

    # Fit seasonal prior STRICTLY on TRAIN data
    prior_series = train_df.groupby(["commodity", "month"])["target_log_ret"].median()
    prior_map = {(c, int(m)): float(v) for (c, m), v in prior_series.items()}
    global_med = float(train_df["target_log_ret"].median())

    for split_df in (train_df, val_df, test_df):
        split_df["commodity_month_prior_ret"] = attach_train_prior(split_df, prior_map, global_med)

    print(f"      Split sizes -> TRAIN: {len(train_df):,} (<=2024) | VAL: {len(val_df):,} (2025) | TEST: {len(test_df):,} (2026)")

    # Clip extreme single-month reporting shocks in TRAIN TARGET ONLY (never touch VAL/TEST!)
    y_train_raw = train_df["target_log_ret"].values
    q_low, q_high = np.quantile(y_train_raw, [0.005, 0.995])
    y_train = np.clip(y_train_raw, q_low, q_high)
    y_val = val_df["target_log_ret"].values
    y_test = test_df["target_log_ret"].values

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train, X_val, X_test = train_df[feature_cols], val_df[feature_cols], test_df[feature_cols]

    print("[4/7] Evaluating baselines + training multiple ML models...")
    results = []
    val_preds_map = {}
    test_preds_map = {}

    # Baseline 1: Naive (last month)
    for name, pred_ret_val, pred_ret_test in [
        ("Naive (Last Month)", np.zeros(len(val_df)), np.zeros(len(test_df))),
        (
            "Seasonal Naive (Train Prior)",
            val_df["commodity_month_prior_ret"].values,
            test_df["commodity_month_prior_ret"].values,
        ),
    ]:
        vp = val_df["prev_price"].values * np.exp(pred_ret_val)
        tp = test_df["prev_price"].values * np.exp(pred_ret_test)
        vm = compute_metrics(val_df["price"].values, vp, y_val, pred_ret_val, val_df["prev_price"].values)
        tm = compute_metrics(test_df["price"].values, tp, y_test, pred_ret_test, test_df["prev_price"].values)
        ci = bootstrap_ci(test_df["price"].values, tp)
        results.append(
            {
                "model": name,
                "train_time_s": 0.0,
                "infer_ms_per_1k": 0.05,
                "size_mb": 0.0,
                "val": vm,
                "test": tm,
                "test_ci": ci,
            }
        )
        val_preds_map[name] = vp
        test_preds_map[name] = tp
        print(f"      {name:30s} | VAL MAPE: {vm['mape_pct']:5.2f}% | TEST MAPE: {tm['mape_pct']:5.2f}% | DirAcc: {tm['dir_acc_pct']:5.1f}%")

    # ML Models
    pipelines = build_pipelines()
    fitted_models = {}
    for name, pipe in pipelines.items():
        ts = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_s = time.perf_counter() - ts

        ti = time.perf_counter()
        pred_ret_val = pipe.predict(X_val)
        pred_ret_test = pipe.predict(X_test)
        infer_ms = (time.perf_counter() - ti) * 1000.0 / (len(X_val) + len(X_test)) * 1000.0

        # Guard extreme extrapolated log-returns during reconstruction
        pred_ret_val = np.clip(pred_ret_val, -0.65, 0.65)
        pred_ret_test = np.clip(pred_ret_test, -0.65, 0.65)

        vp = val_df["prev_price"].values * np.exp(pred_ret_val)
        tp = test_df["prev_price"].values * np.exp(pred_ret_test)

        vm = compute_metrics(val_df["price"].values, vp, y_val, pred_ret_val, val_df["prev_price"].values)
        tm = compute_metrics(test_df["price"].values, tp, y_test, pred_ret_test, test_df["prev_price"].values)
        ci = bootstrap_ci(test_df["price"].values, tp)

        tmp_path = ARTIFACTS_DIR / "_tmp_model.joblib"
        joblib.dump(pipe, tmp_path, compress=3)
        size_mb = tmp_path.stat().st_size / (1024 * 1024)
        tmp_path.unlink(missing_ok=True)

        fitted_models[name] = pipe
        val_preds_map[name] = vp
        test_preds_map[name] = tp
        results.append(
            {
                "model": name,
                "train_time_s": round(fit_s, 2),
                "infer_ms_per_1k": round(infer_ms, 2),
                "size_mb": round(size_mb, 3),
                "val": vm,
                "test": tm,
                "test_ci": ci,
            }
        )
        print(f"      {name:30s} | VAL MAPE: {vm['mape_pct']:5.2f}% | TEST MAPE: {tm['mape_pct']:5.2f}% | DirAcc: {tm['dir_acc_pct']:5.1f}% | {fit_s:.1f}s")

    # Guard extreme extrapolated log-returns during reconstruction
    # Also compute damped/shrinkage check for Huber/HGB vs raw and ensemble on VAL
    def safe_clip(arr: np.ndarray) -> np.ndarray:
        return np.clip(arr, -0.50, 0.50)

    # Check an equal-weight robust ensemble (Huber + HGB-MAE + RF) if available
    if all(k in fitted_models for k in ("Huber Robust Linear", "HistGradientBoosting (MAE)", "Random Forest")):
        ens_val_ret = (
            safe_clip(fitted_models["Huber Robust Linear"].predict(X_val)) * 0.40
            + safe_clip(fitted_models["HistGradientBoosting (MAE)"].predict(X_val)) * 0.40
            + safe_clip(fitted_models["Random Forest"].predict(X_val)) * 0.20
        )
        ens_test_ret = (
            safe_clip(fitted_models["Huber Robust Linear"].predict(X_test)) * 0.40
            + safe_clip(fitted_models["HistGradientBoosting (MAE)"].predict(X_test)) * 0.40
            + safe_clip(fitted_models["Random Forest"].predict(X_test)) * 0.20
        )
        evp = val_df["prev_price"].values * np.exp(ens_val_ret)
        etp = test_df["prev_price"].values * np.exp(ens_test_ret)
        evm = compute_metrics(val_df["price"].values, evp, y_val, ens_val_ret, val_df["prev_price"].values)
        etm = compute_metrics(test_df["price"].values, etp, y_test, ens_test_ret, test_df["prev_price"].values)
        eci = bootstrap_ci(test_df["price"].values, etp)
        print(f"      {'Robust Blend (Huber+HGB+RF)':30s} | VAL MAPE: {evm['mape_pct']:5.2f}% | TEST MAPE: {etm['mape_pct']:5.2f}% | DirAcc: {etm['dir_acc_pct']:5.1f}%")

    # Select best ML model STRICTLY on Validation MAPE (tie-break: MAE)
    ml_results = [r for r in results if r["model"] in fitted_models]
    best_entry = min(ml_results, key=lambda r: (r["val"]["mape_pct"], r["val"]["mae_ngn"]))
    best_name = best_entry["model"]
    best_model = fitted_models[best_name]
    print(f"      >>> Selected Champion Model (by VAL MAPE): {best_name}")

    # Expanding-window TimeSeriesSplit CV on TRAIN for champion stability check
    print("[5/7] Running 5-fold TimeSeriesSplit CV, Quantile Intervals & Slice Error Analysis...")
    train_sorted = train_df.sort_values("date").reset_index(drop=True)
    y_train_sorted = np.clip(train_sorted["target_log_ret"].values, q_low, q_high)
    tscv = TimeSeriesSplit(n_splits=5)
    cv_scores = []
    for fold, (tr_idx, va_idx) in enumerate(tscv.split(train_sorted), 1):
        cv_pipe = build_pipelines()[best_name]
        cv_pipe.fit(train_sorted.iloc[tr_idx][feature_cols], y_train_sorted[tr_idx])
        pr = np.clip(cv_pipe.predict(train_sorted.iloc[va_idx][feature_cols]), -0.65, 0.65)
        pp = train_sorted.iloc[va_idx]["prev_price"].values * np.exp(pr)
        yt = train_sorted.iloc[va_idx]["price"].values
        cv_mape = float(np.mean(np.abs(yt - pp) / np.maximum(yt, 1e-6)) * 100.0)
        cv_mae = float(mean_absolute_error(yt, pp))
        cv_scores.append(
            {
                "fold": fold,
                "val_start": train_sorted.iloc[va_idx]["date"].min().strftime("%Y-%m"),
                "val_end": train_sorted.iloc[va_idx]["date"].max().strftime("%Y-%m"),
                "mape_pct": round(cv_mape, 2),
                "mae_ngn": round(cv_mae, 2),
            }
        )

    # Quantile models for P10 / P90 intervals + split-conformal calibration on VAL
    q10_pipe = build_quantile_pipeline(0.10)
    q90_pipe = build_quantile_pipeline(0.90)
    q10_pipe.fit(X_train, y_train)
    q90_pipe.fit(X_train, y_train)

    val_q10 = q10_pipe.predict(X_val)
    val_q90 = q90_pipe.predict(X_val)
    # Conformalized Quantile Regression (CQR) adjustment on VAL to target ~80% coverage
    cqr_scores = np.maximum(val_q10 - y_val, y_val - val_q90)
    cqr_adj = float(np.quantile(cqr_scores, 0.80))
    cqr_adj = max(0.0, cqr_adj)

    test_q10 = np.clip(q10_pipe.predict(X_test) - cqr_adj, -0.65, 0.65)
    test_q90 = np.clip(q90_pipe.predict(X_test) + cqr_adj, -0.65, 0.65)
    test_p10_price = test_df["prev_price"].values * np.exp(test_q10)
    test_p90_price = test_df["prev_price"].values * np.exp(test_q90)
    cov_80_test = float(
        np.mean(
            (test_df["price"].values >= test_p10_price)
            & (test_df["price"].values <= test_p90_price)
        )
        * 100.0
    )
    val_raw_cov = float(
        np.mean((y_val >= val_q10) & (y_val <= val_q90)) * 100.0
    )
    print(f"      80% Interval Coverage -> VAL (raw): {val_raw_cov:.1f}% | CQR adj: {cqr_adj:.4f} | TEST (calibrated): {cov_80_test:.1f}%")

    # Permutation Feature Importance on TEST (champion model)
    perm = permutation_importance(
        best_model,
        X_test,
        y_test,
        n_repeats=8,
        random_state=RANDOM_STATE,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )
    feat_imp = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    # Slice-based error analysis (champion on TEST & VAL combined for December coverage)
    eval_df = test_df[["date", "admin1", "commodity", "category", "unit", "price", "prev_price"]].copy()
    eval_df["split"] = "Test (2026)"
    eval_df["pred_price"] = test_preds_map[best_name]
    eval_df["p10"] = test_p10_price
    eval_df["p90"] = test_p90_price
    eval_df["abs_err"] = np.abs(eval_df["price"] - eval_df["pred_price"])
    eval_df["ape_pct"] = eval_df["abs_err"] / np.maximum(eval_df["price"], 1e-6) * 100.0
    eval_df["signed_err_pct"] = (eval_df["pred_price"] - eval_df["price"]) / np.maximum(eval_df["price"], 1e-6) * 100.0
    eval_df["month"] = eval_df["date"].dt.month

    val_eval_df = val_df[["date", "admin1", "commodity", "category", "unit", "price", "prev_price"]].copy()
    val_eval_df["split"] = "Val (2025)"
    val_eval_df["pred_price"] = val_preds_map[best_name]
    val_eval_df["abs_err"] = np.abs(val_eval_df["price"] - val_eval_df["pred_price"])
    val_eval_df["ape_pct"] = val_eval_df["abs_err"] / np.maximum(val_eval_df["price"], 1e-6) * 100.0
    val_eval_df["month"] = val_eval_df["date"].dt.month

    slice_commodity = (
        eval_df.groupby(["commodity", "category"], as_index=False)
        .agg(
            n=("price", "size"),
            mae_ngn=("abs_err", "mean"),
            mape_pct=("ape_pct", "mean"),
            median_ape_pct=("ape_pct", "median"),
            bias_pct=("signed_err_pct", "mean"),
        )
        .sort_values("mape_pct")
    )
    slice_state = (
        eval_df.groupby("admin1", as_index=False)
        .agg(
            n=("price", "size"),
            mae_ngn=("abs_err", "mean"),
            mape_pct=("ape_pct", "mean"),
            median_ape_pct=("ape_pct", "median"),
        )
        .sort_values("mape_pct")
    )
    slice_month = (
        pd.concat([val_eval_df, eval_df], ignore_index=True)
        .groupby(["split", "month"], as_index=False)
        .agg(n=("price", "size"), mae_ngn=("abs_err", "mean"), mape_pct=("ape_pct", "mean"))
    )

    # Retrain final champion + quantile models on ALL data (2014–Nov 2026) for best live Dec 2026 forecast!
    print("[6/7] Refitting champion & quantile models on full history (through Nov 2026) and forecasting Dec 2026–Feb 2027...")
    full_prior_series = model_df.groupby(["commodity", "month"])["target_log_ret"].median()
    full_prior_map = {(c, int(m)): float(v) for (c, m), v in full_prior_series.items()}
    full_global_med = float(model_df["target_log_ret"].median())
    model_df["commodity_month_prior_ret"] = attach_train_prior(model_df, full_prior_map, full_global_med)

    y_full_raw = model_df["target_log_ret"].values
    fq_low, fq_high = np.quantile(y_full_raw, [0.005, 0.995])
    y_full = np.clip(y_full_raw, fq_low, fq_high)

    final_model = build_pipelines()[best_name]
    final_model.fit(model_df[feature_cols], y_full)

    final_q10 = build_quantile_pipeline(0.10)
    final_q90 = build_quantile_pipeline(0.90)
    final_q10.fit(model_df[feature_cols], y_full)
    final_q90.fit(model_df[feature_cols], y_full)

    # Active series observed on the latest date (2026-11-15)
    latest_date = monthly_df["date"].max()
    active_keys = monthly_df[monthly_df["date"] == latest_date][["admin1", "commodity"]].drop_duplicates()
    active_hist = monthly_df.merge(active_keys, on=["admin1", "commodity"], how="inner").copy()
    latest_prices = (
        active_hist[active_hist["date"] == latest_date][["admin1", "commodity", "unit", "category", "price"]]
        .rename(columns={"price": "nov_2026_price"})
    )

    # National monthly food MoM log return history for recursive pulse
    nat_mom_hist = (
        monthly_df.sort_values(["admin1", "commodity", "date"])
        .assign(
            lr=lambda d: np.log(d["price"] / d.groupby(["admin1", "commodity"])["price"].shift(1))
        )
        .groupby("date")["lr"]
        .median()
        .dropna()
        .sort_index()
    )

    fuel_active = fuel_panel[fuel_panel["admin1"].isin(active_keys["admin1"].unique())].copy()

    forecast_frames = []
    hist_roll = active_hist.copy()
    for step, fdate in enumerate(FORECAST_DATES, start=1):
        step_X = build_single_step_features(
            hist_roll, fuel_active, nat_mom_hist, full_prior_map, full_global_med, fdate
        )
        pred_lr = np.clip(final_model.predict(step_X[feature_cols]), -0.45, 0.45)
        pred_q10_lr = np.clip(final_q10.predict(step_X[feature_cols]) - cqr_adj, -0.55, 0.55)
        pred_q90_lr = np.clip(final_q90.predict(step_X[feature_cols]) + cqr_adj, -0.55, 0.55)

        # Ensure monotonicity p10 <= p50 <= p90
        low_lr = np.minimum(pred_q10_lr, pred_lr)
        high_lr = np.maximum(pred_q90_lr, pred_lr)

        # Widen interval gently for multi-step horizon (sqrt(step) uncertainty growth)
        mid = pred_lr
        half_lo = (mid - low_lr) * np.sqrt(step)
        half_hi = (high_lr - mid) * np.sqrt(step)
        low_lr = np.clip(mid - half_lo, -0.60, 0.60)
        high_lr = np.clip(mid + half_hi, -0.60, 0.60)

        out = step_X[["admin1", "commodity", "unit", "category", "date", "prev_price"]].copy()
        out["horizon_step"] = step
        out["pred_price"] = out["prev_price"] * np.exp(mid)
        out["p10_price"] = out["prev_price"] * np.exp(low_lr)
        out["p90_price"] = out["prev_price"] * np.exp(high_lr)
        out["mom_change_pct"] = (np.exp(mid) - 1.0) * 100.0
        forecast_frames.append(out)

        # Append P50 predicted prices to rolling history for next horizon step
        append_rows = out[["admin1", "commodity", "unit", "category", "date", "pred_price"]].rename(
            columns={"pred_price": "price"}
        )
        append_rows["price_min"] = append_rows["price"]
        append_rows["price_max"] = append_rows["price"]
        append_rows["n_markets"] = step_X["n_markets_prev"].values
        hist_roll = pd.concat([hist_roll, append_rows], ignore_index=True)

        # Append median predicted return as national pulse for next step
        nat_mom_hist.loc[fdate] = float(np.median(mid))

    forecasts_df = pd.concat(forecast_frames, ignore_index=True)
    forecasts_df = forecasts_df.merge(latest_prices, on=["admin1", "commodity", "unit", "category"], how="left")
    forecasts_df["change_vs_nov_pct"] = (
        forecasts_df["pred_price"] / forecasts_df["nov_2026_price"] - 1.0
    ) * 100.0

    # Add actionable festive recommendation for December 2026
    dec_f = forecasts_df[forecasts_df["date"] == FORECAST_DATES[0]].copy()
    dec_f["action"] = np.where(
        dec_f["change_vs_nov_pct"] >= 3.0,
        "Buy Early (Spike Risk)",
        np.where(dec_f["change_vs_nov_pct"] <= -2.0, "Flexible / Wait OK", "Normal Festive Shift"),
    )
    print(f"      Forecast rows generated: {len(forecasts_df)} ({len(dec_f)} active Dec 2026 series)")
    print(f"      Dec 2026 median shift vs Nov 2026: {dec_f['change_vs_nov_pct'].median():+.2f}%")

    # Save artifacts
    print("[7/7] Saving compact artifacts for Streamlit app & notebook...")
    monthly_df.to_csv(ARTIFACTS_DIR / "monthly_history.csv", index=False)
    fuel_panel[fuel_panel["date"] >= "2016-01-01"].to_csv(ARTIFACTS_DIR / "fuel_history.csv", index=False)
    forecasts_df.to_csv(ARTIFACTS_DIR / "forecasts_dec2026_feb2027.csv", index=False)
    season_comm.to_csv(ARTIFACTS_DIR / "seasonality_commodity_month.csv", index=False)
    dec_state.to_csv(ARTIFACTS_DIR / "december_spikes_by_state.csv", index=False)
    feat_imp.to_csv(ARTIFACTS_DIR / "feature_importance.csv", index=False)
    slice_commodity.to_csv(ARTIFACTS_DIR / "slice_error_commodity.csv", index=False)
    slice_state.to_csv(ARTIFACTS_DIR / "slice_error_state.csv", index=False)
    slice_month.to_csv(ARTIFACTS_DIR / "slice_error_month.csv", index=False)
    eval_df.to_csv(ARTIFACTS_DIR / "test_predictions_2026.csv", index=False)

    # Save latest market-level snapshot (for transparency & drill-down in UI)
    latest_mkt = retail_df[
        (retail_df["date"] == retail_df["date"].max()) & (retail_df["commodity"] != FUEL_COMMODITY)
    ][["admin1", "admin2", "market", "commodity", "unit", "category", "price", "priceflag"]].copy()
    latest_mkt.to_csv(ARTIFACTS_DIR / "latest_market_snapshot.csv", index=False)

    # Save champion model bundle
    joblib.dump(
        {
            "model_name": best_name,
            "model": final_model,
            "q10_model": final_q10,
            "q90_model": final_q90,
            "cqr_adj": cqr_adj,
            "feature_cols": feature_cols,
            "prior_map": full_prior_map,
            "global_med": full_global_med,
        },
        ARTIFACTS_DIR / "ojapulse_champion.joblib",
        compress=3,
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "project": "OjaPulse — Nigeria's Festive Food Price Forecaster",
        "data_source": "World Food Programme (WFP) Nigeria Food Prices via HDX",
        "data_url": "https://data.humdata.org/dataset/wfp-food-prices-for-nigeria",
        "audit": audit,
        "split_info": {
            "train_rows": int(len(train_df)),
            "train_period": f"{train_df['date'].min().strftime('%Y-%m')} to {train_df['date'].max().strftime('%Y-%m')}",
            "val_rows": int(len(val_df)),
            "val_period": f"{val_df['date'].min().strftime('%Y-%m')} to {val_df['date'].max().strftime('%Y-%m')}",
            "test_rows": int(len(test_df)),
            "test_period": f"{test_df['date'].min().strftime('%Y-%m')} to {test_df['date'].max().strftime('%Y-%m')}",
            "target_definition": "log(price_t / price_{t-1}) — MoM log return (handles non-stationary inflation)",
            "train_clip_quantiles": [round(float(q_low), 4), round(float(q_high), 4)],
        },
        "champion_model": best_name,
        "model_comparison": results,
        "cv_5fold_timeseries": cv_scores,
        "interval_calibration": {
            "target_coverage_pct": 80.0,
            "val_raw_coverage_pct": round(val_raw_cov, 2),
            "cqr_adjustment_log": round(cqr_adj, 4),
            "test_calibrated_coverage_pct": round(cov_80_test, 2),
        },
        "forecast_summary": {
            "latest_observed_date": latest_date.strftime("%Y-%m-%d"),
            "active_dec_2026_series": int(len(dec_f)),
            "dec_2026_median_shift_pct": round(float(dec_f["change_vs_nov_pct"].median()), 2),
            "dec_2026_buy_early_count": int((dec_f["change_vs_nov_pct"] >= 3.0).sum()),
            "top_predicted_increases": (
                dec_f.sort_values("change_vs_nov_pct", ascending=False)
                .head(5)[["admin1", "commodity", "unit", "nov_2026_price", "pred_price", "change_vs_nov_pct"]]
                .to_dict(orient="records")
            ),
        },
        "pipeline_runtime_s": round(elapsed, 2),
    }

    with open(ARTIFACTS_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Done in {elapsed:.1f}s! Artifacts written to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
