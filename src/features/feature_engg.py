"""
feature_engg.py
---------------
Reads raw client + price data, engineers all features, and writes
churn_data_features.csv to data/processed/.

Usage:
    python feature_engg.py
    python feature_engg.py --data_dir data --output_dir data/processed
"""

import argparse
import logging
import os
from datetime import datetime

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def convert_months(reference_date: datetime, df: pd.DataFrame, column: str) -> pd.Series:
    """Return the number of months between reference_date and a datetime column."""
    timedeltas = reference_date - df[column]
    return (timedeltas.dt.days / 30.4375).astype(int)


def get_price_diff_dec_jan(price: pd.DataFrame) -> pd.DataFrame:
    """
    Feature: difference between off-peak prices in December and preceding January.
    Captures macro annual price trend.
    """
    monthly = (
    price.groupby(["id", "price_date"])
    .agg({"price_off_peak_var": "mean", "price_off_peak_fix": "mean"})
    .reset_index()
)
    
    jan = monthly.groupby("id").first().reset_index().drop("price_date", axis=1)
    dec = (
        monthly.groupby("id")
        .last()
        .reset_index()
        .rename(
            columns={
                "price_off_peak_var": "price_off_peak_var_12",
                "price_off_peak_fix": "price_off_peak_fix_12",
            }
        )
    )
    diff = pd.merge(dec, jan, on="id")
    diff["offpeak_diff_dec_jan_energy"] = (
        diff["price_off_peak_var_12"] - diff["price_off_peak_var"]
    )
    diff["offpeak_diff_dec_jan_power"] = (
        diff["price_off_peak_fix_12"] - diff["price_off_peak_fix"]
    )
    return diff[["id", "offpeak_diff_dec_jan_energy", "offpeak_diff_dec_jan_power"]]


def get_mean_price_diffs(price: pd.DataFrame) -> pd.DataFrame:
    """
    Feature: average price differences across off-peak / peak / mid-peak periods.
    Captures micro intra-year price sensitivity.
    """
    mean_p = (
    price.groupby("id")
    .agg({
        "price_off_peak_var": "mean",
        "price_peak_var": "mean",
        "price_mid_peak_var": "mean",
        "price_off_peak_fix": "mean",
        "price_peak_fix": "mean",
        "price_mid_peak_fix": "mean",
    })
    .reset_index()
)
    
    mean_p["off_peak_peak_var_mean_diff"] = mean_p["price_off_peak_var"] - mean_p["price_peak_var"]
    mean_p["off_peak_mid_peak_var_mean_diff"] = mean_p["price_off_peak_var"] - mean_p["price_mid_peak_var"]
    mean_p["peak_mid_peak_mean_var_diff"] = mean_p["price_peak_var"] - mean_p["price_mid_peak_var"]
    mean_p["off_peak_peak_fix_mean_diff"] = mean_p["price_off_peak_fix"] - mean_p["price_peak_fix"]
    mean_p["off_peak_mid_peak_fix_mean_diff"] = mean_p["price_off_peak_fix"] - mean_p["price_mid_peak_fix"]
    mean_p["peak_mid_peak_mean_fix_diff"] = mean_p["price_peak_fix"] - mean_p["price_mid_peak_fix"]

    cols = [
        "id",
        "off_peak_peak_var_mean_diff", "off_peak_mid_peak_var_mean_diff",
        "peak_mid_peak_mean_var_diff", "off_peak_peak_fix_mean_diff",
        "off_peak_mid_peak_fix_mean_diff", "peak_mid_peak_mean_fix_diff",
    ]
    return mean_p[cols]


def get_max_price_diffs(price: pd.DataFrame) -> pd.DataFrame:
    """
    Feature: maximum monthly price difference across periods.
    Captures worst-case price shock experienced by each customer.
    """
    m = (
    price.groupby(["id", "price_date"])
    .agg({
        "price_off_peak_var": "mean",
        "price_peak_var": "mean",
        "price_mid_peak_var": "mean",
        "price_off_peak_fix": "mean",
        "price_peak_fix": "mean",
        "price_mid_peak_fix": "mean",
    })
    .reset_index()
)
    m["off_peak_peak_var_mean_diff"]     = m["price_off_peak_var"] - m["price_peak_var"]
    m["off_peak_mid_peak_var_mean_diff"] = m["price_off_peak_var"] - m["price_mid_peak_var"]
    m["peak_mid_peak_var_mean_diff"]     = m["price_peak_var"]     - m["price_mid_peak_var"]
    m["off_peak_peak_fix_mean_diff"]     = m["price_off_peak_fix"] - m["price_peak_fix"]
    m["off_peak_mid_peak_fix_mean_diff"] = m["price_off_peak_fix"] - m["price_mid_peak_fix"]
    m["peak_mid_peak_fix_mean_diff"]     = m["price_peak_fix"]     - m["price_mid_peak_fix"]

    max_diff = (
        m.groupby("id")
        .agg({
            "off_peak_peak_var_mean_diff": "max",
            "off_peak_mid_peak_var_mean_diff": "max",
            "peak_mid_peak_var_mean_diff": "max",
            "off_peak_peak_fix_mean_diff": "max",
            "off_peak_mid_peak_fix_mean_diff": "max",
            "peak_mid_peak_fix_mean_diff": "max",
        })
        .reset_index()
        .rename(columns={
            "off_peak_peak_var_mean_diff": "off_peak_peak_var_max_monthly_diff",
            "off_peak_mid_peak_var_mean_diff": "off_peak_mid_peak_var_max_monthly_diff",
            "peak_mid_peak_var_mean_diff": "peak_mid_peak_var_max_monthly_diff",
            "off_peak_peak_fix_mean_diff": "off_peak_peak_fix_max_monthly_diff",
            "off_peak_mid_peak_fix_mean_diff": "off_peak_mid_peak_fix_max_monthly_diff",
            "peak_mid_peak_fix_mean_diff": "peak_mid_peak_fix_max_monthly_diff",
        })
    )
    return max_diff


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_feature_engineering(data_dir: str, output_dir: str) -> None:

    # ── 1. Load ──────────────────────────────────────────────────────────────
    client_path = os.path.join(data_dir, "processed", "churn_data_modeling.csv")
    price_path  = os.path.join(data_dir, "raw", "price_data.csv")

    log.info("Loading client data from %s", client_path)
    df = pd.read_csv(client_path)
    if df.columns[0] == "Unnamed: 0":
        df.drop(df.columns[0], axis=1, inplace=True)

    log.info("Loading price data from %s", price_path)
    price = pd.read_csv(price_path)

    # ── 2. Parse dates ───────────────────────────────────────────────────────
    for col in ["date_activ", "date_end", "date_modif_prod", "date_renewal"]:
        df[col] = pd.to_datetime(df[col], format="%Y-%m-%d")
    price["price_date"] = pd.to_datetime(price["price_date"], format="%Y-%m-%d")
    log.info("Date columns parsed.")

    # ── 3. Price features ────────────────────────────────────────────────────
    log.info("Engineering price features...")
    df = pd.merge(df, get_price_diff_dec_jan(price), on="id")
    df = pd.merge(df, get_mean_price_diffs(price), on="id")
    df = pd.merge(df, get_max_price_diffs(price), on="id")

    # ── 4. Tenure ────────────────────────────────────────────────────────────
    log.info("Engineering tenure feature...")
    df["tenure"] = ((df["date_end"] - df["date_activ"]).dt.days / 365.25).astype(int)

    # ── 5. Date → months ─────────────────────────────────────────────────────
    log.info("Engineering month-based features...")
    ref = datetime(2016, 1, 1)
    df["months_activ"]     = convert_months(ref, df, "date_activ")
    df["months_to_end"]    = -convert_months(ref, df, "date_end")
    df["months_modif_prod"]= convert_months(ref, df, "date_modif_prod")
    df["months_renewal"]   = convert_months(ref, df, "date_renewal")
    df.drop(columns=["date_activ", "date_end", "date_modif_prod", "date_renewal"], inplace=True)

    # ── 6. Boolean encoding ──────────────────────────────────────────────────
    log.info("Encoding boolean features...")
    df["has_gas"] = df["has_gas"].replace(["t", "f"], [1, 0])

    # ── 7. Categorical encoding ──────────────────────────────────────────────
    log.info("Encoding categorical features...")

    low_freq_channel = [
        "sddiedcslfslkckwlfkdpoeeailfpeds",
        "epumfxlbckeskwekxbiuasklxalciiuu",
        "fixdbufsefwooaasfcxdxadsiekoceaa",
    ]
    df["channel_sales"] = df["channel_sales"].replace(
        low_freq_channel, "foosdfpfkusacimwkcsosbicdxkicaua"
    )
    ch_dummies = pd.get_dummies(df["channel_sales"], prefix="channel")
    ch_dummies.columns = [c[:12] for c in ch_dummies.columns]
    ch_dummies = ch_dummies.replace([True, False], [1, 0])

    low_freq_origin = [
        "ewxeelcelemmiwuafmddpobolfuxioce",
        "usapbepcfoloekilkwsdiboslwaxobdp",
        "MISSING",
    ]
    df["origin_up"] = df["origin_up"].replace(
        low_freq_origin, "lxidpiddsbxsbosboudacockeimpuepw"
    )
    or_dummies = pd.get_dummies(df["origin_up"], prefix="origin")
    or_dummies.columns = [c[:10] for c in or_dummies.columns]
    or_dummies = or_dummies.replace([True, False], [1, 0])

    df = pd.merge(df, ch_dummies, left_index=True, right_index=True)
    df = pd.merge(df, or_dummies, left_index=True, right_index=True)
    df.drop(columns=["channel_sales", "origin_up"], inplace=True)

    # ── 8. Log10 transformation ──────────────────────────────────────────────
    log.info("Applying log10 transformation to skewed features...")
    skewed = [
        "cons_12m", "cons_gas_12m", "cons_last_month",
        "forecast_cons_12m", "forecast_cons_year",
        "forecast_meter_rent_12m", "imp_cons",
    ]
    for col in skewed:
        if col in df.columns:
            df[col] = np.log10(df[col] + 1)

    # ── 9. Drop highly correlated features ──────────────────────────────────
    log.info("Dropping highly correlated features...")
    drop_cols = [c for c in ["num_years_antig", "forecast_cons_year"] if c in df.columns]
    df.drop(columns=drop_cols, inplace=True)

    # ── 10. Save ─────────────────────────────────────────────────────────────
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "churn_data_features.csv")
    df.to_csv(out_path, index=False)
    log.info("Feature-engineered dataset saved → %s  shape=%s", out_path, df.shape)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="BCG Churn — Feature Engineering")
    p.add_argument("--data_dir",   default="data",           help="Root data directory")
    p.add_argument("--output_dir", default="data/processed", help="Output directory for features CSV")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_feature_engineering(args.data_dir, args.output_dir)
