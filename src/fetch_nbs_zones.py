"""
Fetch and normalize the 18 NBS 'Selected Food Price Watch' Parquet tables
from Hugging Face (Nov 2024 - May 2026) into compact artifacts for OjaPulse.

Produces:
    - artifacts/nbs_national_monthly.csv  (national avg price, MoM, YoY, highest/lowest state per month)
    - artifacts/nbs_zonal_monthly.csv     (6 geopolitical zones avg price per item & month)
"""

from __future__ import annotations

import io
import json
import re
import urllib.request
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0"}

ZONE_COLS = {
    "north_central": "North Central",
    "north_east": "North East",
    "north_west": "North West",
    "south_east": "South East",
    "south_south": "South South",
    "south_west": "South West",
}

MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def get_bytes(url: str, timeout: int = 35) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    return urllib.request.urlopen(req, timeout=timeout).read()


def parse_date_from_text(text: str) -> pd.Timestamp | None:
    s = str(text).lower().replace("_", " ").replace("-", " ")
    m = re.search(
        r"\b(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)\b[^0-9]{0,5}(\d{2,4})\b",
        s,
    )
    if not m:
        return None
    mon = MONTH_MAP[m.group(1)]
    yr = int(m.group(2))
    if yr < 100:
        yr += 2000
    if 2020 <= yr <= 2030:
        return pd.Timestamp(year=yr, month=mon, day=15)
    return None


def pick_label(row: pd.Series, cols: list[str]) -> str:
    for c in cols:
        if c in row.index and pd.notna(row[c]):
            s = re.sub(r"\s+", " ", str(row[c])).strip()
            if s and s.lower() not in ("nan", "<na>", "item labels", "items", "row labels", "grand total", "total"):
                return s
    return ""


def main() -> None:
    print("[1/3] Discovering NBS Selected Food Price Watch repos on Hugging Face...")
    api_url = "https://huggingface.co/api/datasets?author=electricsheepafrica&search=nigeria-selected-food-price-watch&limit=100"
    repos = json.loads(get_bytes(api_url).decode("utf-8"))
    print(f"      Found {len(repos)} repos")

    nat_rows = []
    zone_rows = []
    label_candidates = ["item_label", "items_label", "item_labels", "row_labels"]

    print("[2/3] Downloading & parsing all Parquet tables...")
    for idx, repo in enumerate(repos, 1):
        ds_id = repo["id"]
        short_id = ds_id.split("-")[-1]
        pq_url = f"https://huggingface.co/datasets/{ds_id}/resolve/main/data/train-00000-of-00001.parquet"
        try:
            raw = get_bytes(pq_url, timeout=40)
            df = pd.read_parquet(io.BytesIO(raw))
        except Exception as e:
            print(f"  [{idx:02d}] {short_id} SKIP (err): {e}")
            continue

        avg_cols = [c for c in df.columns if c.startswith("average_of_")]
        # Pick the column corresponding to the LATEST calendar month in the table
        col_dates = [(c, parse_date_from_text(c)) for c in avg_cols]
        col_dates = [(c, d) for c, d in col_dates if d is not None]
        if col_dates:
            price_col, t_date = max(col_dates, key=lambda x: x[1])
        else:
            price_col = avg_cols[-1] if avg_cols else None
            t_date = parse_date_from_text(str(df["source_sheet"].dropna().iloc[0])) if "source_sheet" in df.columns else None
        if t_date is None or price_col is None:
            print(f"  [{idx:02d}] {short_id} SKIP (no date/price_col)")
            continue
        # If a repo has duplicate sheets (e.g. Sept 2025), keep rows from the latest sheet only
        if "source_sheet" in df.columns:
            # Prefer rows whose source_sheet matches t_date month/year if present for national
            pass

        present_zones = [zc for zc in ZONE_COLS if zc in df.columns]
        has_zone = df[present_zones].notna().any(axis=1) if present_zones else pd.Series(False, index=df.index)
        has_price = pd.to_numeric(df[price_col], errors="coerce").notna()

        n_nat = 0
        n_zone = 0

        # National rows: have current average price and are NOT zone summary rows
        for _, r in df[has_price & ~has_zone].iterrows():
            item = pick_label(r, label_candidates)
            price = pd.to_numeric(r[price_col], errors="coerce")
            if not item or pd.isna(price) or price <= 0:
                continue
            mom = pd.to_numeric(r.get("mom"), errors="coerce") if "mom" in df.columns else None
            yoy = pd.to_numeric(r.get("yoy"), errors="coerce") if "yoy" in df.columns else None
            nat_rows.append(
                {
                    "date": t_date,
                    "item": item,
                    "national_price": float(price),
                    "mom_pct": float(mom) if mom is not None and pd.notna(mom) else None,
                    "yoy_pct": float(yoy) if yoy is not None and pd.notna(yoy) else None,
                    "highest_state": re.sub(r"\s+", " ", str(r.get("highest", ""))).strip() if pd.notna(r.get("highest")) else "",
                    "lowest_state": re.sub(r"\s+", " ", str(r.get("lowest", ""))).strip() if pd.notna(r.get("lowest")) else "",
                }
            )
            n_nat += 1

        # Zonal rows: any row with at least one geopolitical zone price populated
        for _, r in df[has_zone].iterrows():
            item = pick_label(r, label_candidates)
            if not item:
                continue
            for zc in present_zones:
                val = pd.to_numeric(r[zc], errors="coerce")
                if pd.isna(val) or val <= 0:
                    continue
                zone_rows.append(
                    {
                        "date": t_date,
                        "item": item,
                        "zone": ZONE_COLS[zc],
                        "price": float(val),
                    }
                )
                n_zone += 1

        print(f"  [{idx:02d}] {short_id} | {t_date.strftime('%Y-%m')} | col='{price_col}' | nat={n_nat:2d}, zone={n_zone:3d}")

    print("[3/3] Harmonizing item labels & saving compact CSVs...")
    nat_df = pd.DataFrame(nat_rows)
    zone_df = pd.DataFrame(zone_rows)

    def make_key(s: pd.Series) -> pd.Series:
        return s.str.lower().str.replace(r"[^a-z0-9]+", "", regex=True)

    nat_df["item_key"] = make_key(nat_df["item"])
    zone_df["item_key"] = make_key(zone_df["item"])

    # Prefer latest display name (May 2026) per item_key
    latest_labels = (
        nat_df.sort_values("date")
        .drop_duplicates("item_key", keep="last")[["item_key", "item"]]
        .rename(columns={"item": "item_std"})
    )
    nat_df = nat_df.merge(latest_labels, on="item_key", how="left")
    nat_df["item"] = nat_df["item_std"]
    nat_df = (
        nat_df.drop(columns=["item_std"])
        .drop_duplicates(subset=["date", "item_key"], keep="last")
        .sort_values(["date", "item"])
    )

    label_map = latest_labels.set_index("item_key")["item_std"].to_dict()
    zone_df["item"] = zone_df["item_key"].map(lambda k: label_map.get(k, None)).fillna(zone_df["item"])
    zone_df = (
        zone_df.drop_duplicates(subset=["date", "item_key", "zone"], keep="last")
        .sort_values(["date", "item", "zone"])
    )

    nat_df.to_csv(ARTIFACTS_DIR / "nbs_national_monthly.csv", index=False)
    zone_df.to_csv(ARTIFACTS_DIR / "nbs_zonal_monthly.csv", index=False)

    print(f"      nbs_national_monthly.csv: {len(nat_df)} rows | {nat_df['date'].nunique()} months | {nat_df['item'].nunique()} unique items")
    print(f"      Months: {sorted(nat_df['date'].dt.strftime('%Y-%m').unique().tolist())}")
    print(f"      nbs_zonal_monthly.csv:    {len(zone_df)} rows | {zone_df['date'].nunique()} months | {zone_df['item'].nunique()} unique items")
    latest_dt = nat_df["date"].max()
    print(f"      Latest month ({latest_dt.strftime('%Y-%m')}): {len(nat_df[nat_df['date']==latest_dt])} national items, {len(zone_df[zone_df['date']==latest_dt])} zonal rows")


if __name__ == "__main__":
    main()
