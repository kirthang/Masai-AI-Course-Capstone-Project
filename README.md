# Subscriber Retention & Support Copilot

## Overview

This repository builds an internal, synthetic-data prototype for subscriber retention and support operations. Part A establishes the trusted data layer: it audits the deliberately messy source exports, cleans them without imputing missing values, saves clean CSVs, and loads the resulting tables into SQLite for repeatable analysis. The data and policies are fictional; amounts are INR.

## Reproduce

Run these commands in PowerShell from the repository root. The commands regenerate all Part A artefacts deterministically.

1. `python -m venv .venv`
2. `.\.venv\Scripts\Activate.ps1`
3. `python -m pip install --upgrade pip`
4. `python -m pip install -r requirements.txt`
5. `python generate_data.py`
6. `python src/part_a.py`

The final line of step 5 is:

`generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`

Step 6 creates `data/clean/subscribers.csv`, `data/clean/recharges.csv`, `data/clean/plans.csv`, and `data/tataplay.db`. It also executes the four statements in `sql/queries.sql` and prints a structured validation report. The script was tested with Python 3.12.7, pandas 3.1.1, and numpy 2.4.6; Part A's count and SQL checkpoints match exactly.

## Part A

### Raw-data audit

`subscribers.csv` has 2,415 rows and 17 columns. `recharges.csv` has 13,055 rows and 6 columns. The inferred raw dtypes and missingness are below; percentages use the respective raw table row count.

| subscribers column | dtype | missing count | missing % |
| --- | --- | ---: | ---: |
| subscriber_id | str | 0 | 0.00 |
| city | str | 0 | 0.00 |
| plan_id | str | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | str | 116 | 4.80 |
| auto_renew | str | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | str | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

| recharges column | dtype | missing count | missing % |
| --- | --- | ---: | ---: |
| recharge_id | str | 0 | 0.00 |
| subscriber_id | str | 0 | 0.00 |
| recharge_date | str | 0 | 0.00 |
| amount_inr | str | 0 | 0.00 |
| status | str | 0 | 0.00 |
| channel | str | 0 | 0.00 |

The subscriber audit found 15 exact duplicate rows and 2,400 distinct `subscriber_id` values. It found 99 blank ages, 6 non-missing ages outside 10–100, 116 blank payment modes, 22 raw city spellings, 6 raw `auto_renew` spellings, and 516 blank `next_cycle_recharge_inr` values. The recharge audit found 60 exact duplicate rows, 12,995 distinct `recharge_id` values, 366 non-plain numeric `amount_inr` values, 6 raw status spellings, and 10 rows whose `subscriber_id` does not occur in the raw subscribers export.

### Cleaning rules and results

No missing value is filled in Part A. Imputation is deliberately deferred to the Part B modelling pipeline, after its train/test split, so that a test-row value cannot influence a training transformation. The only increase in missingness is intentional data validation: impossible ages become missing rather than being guessed.

| table | rule | values or rows changed |
| --- | --- | ---: |
| subscribers | Remove exact duplicate rows | 15 rows removed |
| subscribers | Trim/lower-case city and map Bangalore→Bengaluru, Bombay→Mumbai, Madras→Chennai, Calcutta→Kolkata, New Delhi→Delhi, and Hyd→Hyderabad | 892 values standardised |
| subscribers | Map `Yes`/`Y`/`yes` to Yes and `No`/`N`/`no` to No | 695 values standardised |
| subscribers | Replace non-missing ages outside 10–100 with missing | 6 values changed |
| recharges | Remove exact duplicate rows | 60 rows removed |
| recharges | Keep only rows whose subscriber exists in cleaned subscribers | 10 rows removed |
| recharges | Trim and lower-case status | 5,099 values standardised |
| recharges | Convert plain numeric amounts; rebuild text amounts such as `INR 498` from that subscriber's `monthly_recharge_inr` | 364 values rebuilt |
| recharges | Parse `recharge_date` as a date and write it in ISO `YYYY-MM-DD` form | 12,985 values parsed |
| plans | Copy unchanged | 0 values changed |

The cleaned subscriber table has 2,400 rows. City counts are Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, and Kolkata 156. `auto_renew` is No for 1,355 subscribers and Yes for 1,045. There are 104 missing ages and 114 missing payment modes. There are 514 churned subscribers, a 21.42% churn rate.

The cleaned recharge table has 12,985 rows: 364 amounts rebuilt, 11,442 success, 1,422 failed, and 121 pending. Successful recharge amounts total INR 6,457,573.

### SQLite queries

`src/part_a.py` writes the three clean tables to `data/tataplay.db` using `DataFrame.to_sql` and runs all four documented statements in `sql/queries.sql`. Every revenue query below uses successful recharges only.

**Q1 — revenue by plan**

| plan_name | total amount (INR) | average amount (INR) | distinct subscribers |
| --- | ---: | ---: | ---: |
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

An independently calculated pandas `groupby` returns the same Q1 rows and values as the SQL result.

**Q2 — subscribers who never successfully recharged**

There are 76 such subscribers, including 68 with `tenure_months = 0`. An INNER JOIN would retain only subscribers with at least one matching successful recharge. It would therefore silently remove the 76 people the question is intended to find, instead of exposing them as unmatched left-side rows.

**Q3 — ranking successful-recharge spend within city**

| city | subscribers with `RANK() = 1` |
| --- | ---: |
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

`ROW_NUMBER() = 1` is exactly one subscriber in every city.

| subscriber_id | city | total successful amount (INR) | RANK | DENSE_RANK | ROW_NUMBER |
| --- | --- | ---: | ---: | ---: | ---: |
| TP00074 | Kolkata | 6,876 | 1 | 1 | 1 |
| TP00917 | Kolkata | 6,876 | 1 | 1 | 2 |
| TP00143 | Kolkata | 6,582 | 3 | 2 | 3 |
| TP01355 | Kolkata | 6,582 | 3 | 2 | 4 |

For a single deterministic “top spender per city”, use `ROW_NUMBER()` because its secondary `subscriber_id` ordering breaks ties, whereas `RANK()` and `DENSE_RANK()` return every tied top spender.

**Q4 — TP00010 running total**

| recharge_id | recharge_date | amount (INR) | running total (INR) |
| --- | --- | ---: | ---: |
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

### How to check Part A acceptance criteria

After following **Reproduce**, run `python src/part_a.py` again. The script has executable reference checks: acceptance is fulfilled when its final JSON fields show `"all_reference_checks_pass": true` and every entry under `acceptance_checks` is `true`. The report also shows the audit counts, cleaned counts, `q1_pandas_groupby_matches_sql: true`, Q2 counts 76 and 68, Q3 rank-one city counts, and five Q4 rows ending at 2,490. You can also inspect the required artefacts with these commands:

1. `Get-ChildItem data/clean; Get-Item data/tataplay.db; Get-Content sql/queries.sql`
2. `python -c "import sqlite3; c=sqlite3.connect('data/tataplay.db'); print(c.execute(\"SELECT name FROM sqlite_master WHERE type='table' ORDER BY name\").fetchall())"`

The second command must print the tables `plans`, `recharges`, and `subscribers`.

## Part B

To be implemented: leakage-safe churn modelling and cost-aware threshold selection.

## Part C

To be implemented: subscriber segmentation, next-cycle revenue prediction, and revenue-at-risk ranking.

## Part D

To be implemented: ticket classification and extraction, policy-grounded retrieval, and retention briefs.

## Limitations and Next Steps

The source data is synthetic and represents a fixed historical snapshot. In a production system, schema validation, data-quality alerts, incremental loads, access controls, and monitoring would be added before model deployment. Missing-value handling remains intentionally absent from Part A and must be learned from training data in Part B.
