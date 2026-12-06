"""Shared subscriber feature engineering for churn modelling and Copilot re-scoring."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


SNAPSHOT_DATE = pd.Timestamp("2026-03-31")
SIX_MONTH_START = pd.Timestamp("2025-10-01")


def build_feature_table(subscribers: pd.DataFrame, recharges: pd.DataFrame) -> pd.DataFrame:
    """Add six-month recharge counts and recency to all subscriber rows."""
    recharge_copy = recharges.copy()
    recharge_copy["recharge_date"] = pd.to_datetime(recharge_copy["recharge_date"], format="%Y-%m-%d")
    six_months = recharge_copy.loc[recharge_copy["recharge_date"].between(SIX_MONTH_START, SNAPSHOT_DATE)].copy()
    counts = (
        six_months.assign(
            successful=(six_months["status"] == "success").astype(int),
            failed=(six_months["status"] == "failed").astype(int),
        )
        .groupby("subscriber_id", as_index=False)
        .agg(n_success_6m=("successful", "sum"), n_failed_6m=("failed", "sum"))
    )
    last_success = (
        six_months.loc[six_months["status"] == "success"]
        .groupby("subscriber_id", as_index=False)["recharge_date"]
        .max()
        .rename(columns={"recharge_date": "last_successful_recharge"})
    )
    table = subscribers.merge(counts, on="subscriber_id", how="left").merge(last_success, on="subscriber_id", how="left")
    table[["n_success_6m", "n_failed_6m"]] = table[["n_success_6m", "n_failed_6m"]].fillna(0).astype(int)
    table["recency_days"] = (SNAPSHOT_DATE - table["last_successful_recharge"]).dt.days
    return table.drop(columns="last_successful_recharge")


def build_subscriber_feature_row_from_sql(connection: sqlite3.Connection, subscriber_id: str) -> pd.DataFrame:
    """Read one subscriber and their derived recharge features from Part A's SQLite database."""
    subscriber = pd.read_sql_query(
        """
        SELECT subscriber_id, city, plan_id, tenure_months, age, payment_mode, auto_renew,
               add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week,
               sports_hours_per_week, channels_watched, support_calls_90d
        FROM subscribers WHERE subscriber_id = ?
        """,
        connection,
        params=[subscriber_id],
    )
    if subscriber.empty:
        raise KeyError(f"Unknown subscriber_id: {subscriber_id}")
    recharge_summary = pd.read_sql_query(
        """
        SELECT
            COALESCE(SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END), 0) AS n_success_6m,
            COALESCE(SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END), 0) AS n_failed_6m,
            MAX(CASE WHEN status = 'success' THEN recharge_date END) AS last_successful_recharge
        FROM recharges
        WHERE subscriber_id = ?
          AND recharge_date >= '2025-10-01' AND recharge_date <= '2026-03-31'
        """,
        connection,
        params=[subscriber_id],
    )
    row = subscriber.join(recharge_summary)
    last_success = pd.to_datetime(row.loc[0, "last_successful_recharge"], errors="coerce")
    row["recency_days"] = (SNAPSHOT_DATE - last_success).days if pd.notna(last_success) else np.nan
    return row.drop(columns="last_successful_recharge").replace({None: np.nan})
