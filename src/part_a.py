"""Build the trusted Part A data layer for the retention copilot.

The script deliberately performs no missing-value imputation.  Later modelling
code must learn imputation parameters from training data only.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
DB_PATH = ROOT / "data" / "tataplay.db"
SQL_PATH = ROOT / "sql" / "queries.sql"

CITY_MAP = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "new delhi": "Delhi",
    "hyd": "Hyderabad",
}
CITY_NAMES = {
    "bengaluru": "Bengaluru",
    "mumbai": "Mumbai",
    "chennai": "Chennai",
    "kolkata": "Kolkata",
    "delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
}
AUTO_RENEW_MAP = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}


def audit_table(frame: pd.DataFrame) -> dict[str, object]:
    """Return a JSON-friendly raw-data audit without altering the input."""
    missing = pd.DataFrame(
        {
            "missing_count": frame.isna().sum(),
            "missing_pct": (frame.isna().mean() * 100).round(2),
        }
    )
    return {
        "shape": list(frame.shape),
        "dtypes": {column: str(dtype) for column, dtype in frame.dtypes.items()},
        "missing": missing.to_dict(orient="index"),
    }


def clean_subscribers(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    clean = raw.drop_duplicates().copy()
    original_city = clean["city"].copy()
    city_key = clean["city"].astype("string").str.strip().str.lower()
    clean["city"] = city_key.map(lambda value: CITY_MAP.get(value, CITY_NAMES.get(value)))

    original_auto_renew = clean["auto_renew"].copy()
    auto_key = clean["auto_renew"].astype("string").str.strip().str.lower()
    clean["auto_renew"] = auto_key.map(AUTO_RENEW_MAP)

    age = pd.to_numeric(clean["age"], errors="coerce")
    invalid_age = age.notna() & ~age.between(10, 100)
    clean.loc[invalid_age, "age"] = pd.NA
    clean["age"] = pd.to_numeric(clean["age"], errors="coerce").astype("Int64")

    return clean, {
        "exact_duplicates_removed": int(len(raw) - len(clean)),
        "city_values_standardised": int((original_city != clean["city"]).sum()),
        "auto_renew_values_standardised": int((original_auto_renew != clean["auto_renew"]).sum()),
        "invalid_ages_replaced_with_missing": int(invalid_age.sum()),
    }


def clean_recharges(raw: pd.DataFrame, subscribers: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    deduplicated = raw.drop_duplicates().copy()
    known_subscribers = set(subscribers["subscriber_id"])
    clean = deduplicated.loc[deduplicated["subscriber_id"].isin(known_subscribers)].copy()

    clean["status"] = clean["status"].str.strip().str.lower()
    parsed_amount = pd.to_numeric(clean["amount_inr"], errors="coerce")
    amounts_rebuilt = int(parsed_amount.isna().sum())
    monthly_amount = clean["subscriber_id"].map(
        subscribers.set_index("subscriber_id")["monthly_recharge_inr"]
    )
    clean["amount_inr"] = parsed_amount.where(parsed_amount.notna(), monthly_amount)
    clean["recharge_date"] = pd.to_datetime(clean["recharge_date"], format="%Y-%m-%d", errors="raise")

    return clean, {
        "exact_duplicates_removed": int(len(raw) - len(deduplicated)),
        "unknown_subscriber_rows_removed": int(len(deduplicated) - len(clean)),
        "status_values_lowercased": int((deduplicated.loc[clean.index, "status"] != clean["status"]).sum()),
        "amounts_rebuilt_from_monthly_recharge": amounts_rebuilt,
    }


def load_queries(path: Path) -> dict[str, str]:
    """Read named, semicolon-terminated SQL statements from queries.sql."""
    text = path.read_text(encoding="utf-8")
    matches = re.findall(r"-- (Q[1-4]):[^\n]+\n(.*?);", text, flags=re.DOTALL)
    if len(matches) != 4:
        raise ValueError("queries.sql must contain exactly Q1 through Q4")
    return {name: query.strip() for name, query in matches}


def reference_checks(
    audit: dict[str, object], clean_summary: dict[str, object], results: dict[str, pd.DataFrame], q1_match: bool
) -> dict[str, bool]:
    """Encode the brief's deterministic checkpoints as executable acceptance tests."""
    subscriber_audit = audit["subscriber_checks"]
    recharge_audit = audit["recharge_checks"]
    expected_q1 = [
        ("Premium", 1471199, 860.35, 339),
        ("Standard", 1323622, 492.60, 559),
        ("Standard HD", 1283471, 645.61, 407),
        ("Premium Plus", 1262398, 1075.30, 228),
        ("Basic", 782554, 326.61, 493),
        ("Basic Lite", 334329, 224.83, 298),
    ]
    actual_q1 = [
        (row.plan_name, int(row.total_revenue_inr), round(float(row.average_recharge_inr), 2), int(row.unique_subscribers))
        for row in results["Q1"].itertuples(index=False)
    ]
    expected_kolkata = [
        ("TP00074", 6876, 1, 1, 1),
        ("TP00917", 6876, 1, 1, 2),
        ("TP00143", 6582, 3, 2, 3),
        ("TP01355", 6582, 3, 2, 4),
    ]
    actual_kolkata = [
        (
            row.subscriber_id,
            int(row.total_successful_recharge_inr),
            int(row.revenue_rank),
            int(row.revenue_dense_rank),
            int(row.revenue_row_number),
        )
        for row in results["Q3"].loc[results["Q3"]["city"] == "Kolkata"].head(4).itertuples(index=False)
    ]
    rank_one = results["Q3"].loc[results["Q3"]["revenue_rank"] == 1].groupby("city").size().to_dict()
    return {
        "raw_shapes": audit["subscribers"]["shape"] == [2415, 17] and audit["recharges"]["shape"] == [13055, 6],
        "raw_subscriber_audit": subscriber_audit
        == {
            "exact_duplicate_rows": 15,
            "distinct_subscriber_id": 2400,
            "blank_age": 99,
            "age_outside_10_to_100": 6,
            "blank_payment_mode": 116,
            "raw_city_spellings": 22,
            "raw_auto_renew_spellings": 6,
            "blank_next_cycle_recharge_inr": 516,
        },
        "raw_recharge_audit": recharge_audit
        == {
            "exact_duplicate_rows": 60,
            "distinct_recharge_id": 12995,
            "non_plain_numeric_amounts": 366,
            "raw_status_spellings": 6,
            "unknown_subscriber_rows": 10,
        },
        "cleaned_tables": (
            clean_summary["subscriber_rows"] == 2400
            and clean_summary["recharge_rows"] == 12985
            and clean_summary["missing_age"] == 104
            and clean_summary["missing_payment_mode"] == 114
            and clean_summary["churned_subscribers"] == 514
            and clean_summary["successful_recharge_amount"] == 6457573
        ),
        "q1_sql_and_pandas": q1_match and actual_q1 == expected_q1,
        "q2": len(results["Q2"]) == 76 and int((results["Q2"]["tenure_months"] == 0).sum()) == 68,
        "q3": rank_one == {"Bengaluru": 10, "Chennai": 10, "Delhi": 5, "Hyderabad": 5, "Kolkata": 2, "Mumbai": 6, "Pune": 4}
        and actual_kolkata == expected_kolkata,
        "q4": len(results["Q4"]) == 5 and float(results["Q4"].iloc[-1]["running_total_inr"]) == 2490.0,
    }


def main() -> None:
    subscribers_raw = pd.read_csv(RAW_DIR / "subscribers.csv")
    recharges_raw = pd.read_csv(RAW_DIR / "recharges.csv")
    plans = pd.read_csv(RAW_DIR / "plans.csv")

    audit = {"subscribers": audit_table(subscribers_raw), "recharges": audit_table(recharges_raw)}
    audit["subscriber_checks"] = {
        "exact_duplicate_rows": int(subscribers_raw.duplicated().sum()),
        "distinct_subscriber_id": int(subscribers_raw["subscriber_id"].nunique()),
        "blank_age": int(subscribers_raw["age"].isna().sum()),
        "age_outside_10_to_100": int(
            (subscribers_raw["age"].notna() & ~subscribers_raw["age"].between(10, 100)).sum()
        ),
        "blank_payment_mode": int(subscribers_raw["payment_mode"].isna().sum()),
        "raw_city_spellings": int(subscribers_raw["city"].nunique()),
        "raw_auto_renew_spellings": int(subscribers_raw["auto_renew"].nunique()),
        "blank_next_cycle_recharge_inr": int(subscribers_raw["next_cycle_recharge_inr"].isna().sum()),
    }
    audit["recharge_checks"] = {
        "exact_duplicate_rows": int(recharges_raw.duplicated().sum()),
        "distinct_recharge_id": int(recharges_raw["recharge_id"].nunique()),
        "non_plain_numeric_amounts": int(pd.to_numeric(recharges_raw["amount_inr"], errors="coerce").isna().sum()),
        "raw_status_spellings": int(recharges_raw["status"].nunique()),
        "unknown_subscriber_rows": int(
            (~recharges_raw["subscriber_id"].isin(subscribers_raw["subscriber_id"])).sum()
        ),
    }

    subscribers, subscriber_changes = clean_subscribers(subscribers_raw)
    recharges, recharge_changes = clean_recharges(recharges_raw, subscribers)

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    subscribers.to_csv(CLEAN_DIR / "subscribers.csv", index=False)
    recharges.to_csv(CLEAN_DIR / "recharges.csv", index=False, date_format="%Y-%m-%d")
    plans.to_csv(CLEAN_DIR / "plans.csv", index=False)

    with sqlite3.connect(DB_PATH) as connection:
        subscribers.to_sql("subscribers", connection, if_exists="replace", index=False)
        recharges.to_sql("recharges", connection, if_exists="replace", index=False)
        plans.to_sql("plans", connection, if_exists="replace", index=False)
        results = {name: pd.read_sql_query(query, connection) for name, query in load_queries(SQL_PATH).items()}

    successful = recharges.loc[recharges["status"] == "success"]
    pandas_q1 = (
        successful.merge(subscribers[["subscriber_id", "plan_id"]], on="subscriber_id")
        .merge(plans[["plan_id", "plan_name"]], on="plan_id")
        .groupby("plan_name", as_index=False)
        .agg(
            total_revenue_inr=("amount_inr", "sum"),
            average_recharge_inr=("amount_inr", "mean"),
            unique_subscribers=("subscriber_id", "nunique"),
        )
        .sort_values("total_revenue_inr", ascending=False, ignore_index=True)
    )
    q1_match = results["Q1"].round({"total_revenue_inr": 6, "average_recharge_inr": 6}).equals(
        pandas_q1.round({"total_revenue_inr": 6, "average_recharge_inr": 6})
    )

    q3 = results["Q3"]
    rank_one_counts = (
        q3.loc[q3["revenue_rank"] == 1].groupby("city").size().sort_index().to_dict()
    )
    clean_summary = {
        "subscriber_rows": int(len(subscribers)),
        "city_counts": subscribers["city"].value_counts().sort_index().to_dict(),
        "auto_renew_counts": subscribers["auto_renew"].value_counts().sort_index().to_dict(),
        "missing_age": int(subscribers["age"].isna().sum()),
        "missing_payment_mode": int(subscribers["payment_mode"].isna().sum()),
        "churned_subscribers": int(subscribers["churned"].sum()),
        "churn_rate_pct": round(float(subscribers["churned"].mean() * 100), 2),
        "recharge_rows": int(len(recharges)),
        "status_counts": recharges["status"].value_counts().sort_index().to_dict(),
        "successful_recharge_amount": int(successful["amount_inr"].sum()),
    }
    report = {
        "audit": audit,
        "subscriber_changes": subscriber_changes,
        "recharge_changes": recharge_changes,
        "clean_summary": clean_summary,
        "q1_pandas_groupby_matches_sql": q1_match,
        "q2_count": int(len(results["Q2"])),
        "q2_tenure_zero_count": int((results["Q2"]["tenure_months"] == 0).sum()),
        "q3_rank_one_counts": rank_one_counts,
        "q3_kolkata_first_four": results["Q3"].loc[results["Q3"]["city"] == "Kolkata"].head(4).to_dict(orient="records"),
        "q4": results["Q4"].to_dict(orient="records"),
    }
    checks = reference_checks(audit, clean_summary, results, q1_match)
    report["acceptance_checks"] = checks
    report["all_reference_checks_pass"] = all(checks.values())
    print(json.dumps(report, indent=2, default=str))
    if not report["all_reference_checks_pass"]:
        raise SystemExit("Part A reference checks failed; inspect the report above.")


if __name__ == "__main__":
    main()
