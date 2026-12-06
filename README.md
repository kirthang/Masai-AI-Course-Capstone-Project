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
7. `python src/part_b.py`

The final line of step 5 is:

`generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`

Step 6 creates `data/clean/subscribers.csv`, `data/clean/recharges.csv`, `data/clean/plans.csv`, and `data/tataplay.db`. It also executes the four statements in `sql/queries.sql` and prints a structured validation report. Step 7 trains the churn model and creates `outputs/churn_model.joblib` and `outputs/test_scores.csv`. The scripts were tested with Python 3.12.7, pandas 3.1.1, numpy 2.4.6, and scikit-learn 1.8.0; the Part A and Part B count and metric checkpoints match exactly or within the permitted tolerance.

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

The cleaned recharge table has 12,985 rows: 11,442 success, 1,422 failed, and 121 pending. Successful recharge amounts total INR 6,457,573.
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

### Problem framing

| Question | Answer |
| --- | --- |
| Decision driven by the prediction | Decide which subscribers should receive a proactive retention alert and offer before the April 2026 cancellation decision. |
| Who acts and what changes | The retention desk prioritises high-risk subscribers for outreach instead of treating every subscriber alike. |
| Exact target column | `churned` |
| Target type | A binary category: 1 means the subscriber churned in April 2026 and 0 means they stayed. |
| Cost of a wrong prediction | A false negative costs INR 1,200 in lost revenue; a false positive costs INR 300 for a needless retention offer. |

The class balance is 514 churners out of 2,400 subscribers, or 21.42%.

### Modelling table, split, and leakage test

The modelling table joins each subscriber to six-month recharge data through 2026-03-31. It adds `n_success_6m`, `n_failed_6m`, and `recency_days`, defined as days since the last successful recharge. Subscribers with no recharge rows receive structural zeros for both count features, while their recency remains missing; this occurs for 76 subscribers.

The 12 numeric features are `tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, and `recency_days`. The four categorical features are `city`, `plan_id`, `payment_mode`, and `auto_renew`.

| split | rows | churners | use |
| --- | ---: | ---: | --- |
| Train | 1,440 | 308 | Fit preprocessing and candidate models. |
| Validation | 480 | 103 | Select hyperparameters and the intervention threshold. |
| Test | 480 | 103 | Evaluate the one selected approach exactly once after all choices are fixed. |

The 20% stratified test holdout was created first with `random_state=42`; the remaining rows were split 75%/25% into train and validation with the same seed. The test set may only be used for the final, one-time evaluation after preprocessing, model choice, and threshold selection are complete.

The data dictionary identifies `closure_request_logged` and `next_cycle_recharge_inr` as known only after the prediction point, so neither is allowed in any deployable feature set.

| validation experiment: RandomForestClassifier(100, random_state=42) | accuracy | churn-class F1 |
| --- | ---: | ---: |
| With the two leakage columns | 0.983 | 0.961 |
| Without leakage | 0.823 | 0.514 |

The leaky columns record a leaving action or next-cycle outcome, neither of which exists when the desk must make its decision. Their high score therefore describes hindsight, not a prediction system that could operate in April.

### Preprocessing without leakage

One `ColumnTransformer` is placed inside every model `Pipeline`: numeric features use median `SimpleImputer` followed by `StandardScaler`; categorical features use most-frequent `SimpleImputer` followed by `OneHotEncoder(handle_unknown="ignore")`. It is fitted only on training rows.

| preprocessing check | result |
| --- | ---: |
| Output columns after preprocessing | 31 |
| Training-learned median age | 38.0 |
| Training-learned `tenure_months` scaler mean | 22.65 |
| Full-data `tenure_months` mean | 22.46 |
| Missing values after transforming training data | 0 |

The means differ because the scaler sees only the random training subset, while the full-data mean also includes validation and test rows that must stay isolated.

### Baseline, simple models, and tree depth

| validation model | training accuracy | validation accuracy | precision | recall | churn-class F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority baseline: always stays | — | 0.785 | 0.000 | 0.000 | 0.000 |
| Logistic regression (`max_iter=1000`) | — | 0.833 | 0.646 | 0.495 | 0.560 |
| Unrestricted decision tree | 1.000 | 0.750 | 0.429 | 0.495 | 0.459 |
| Default random forest (100 trees) | 1.000 | 0.823 | 0.625 | 0.437 | 0.514 |

| max_depth | training accuracy | validation churn-class F1 |
| ---: | ---: | ---: |
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

The rising training score and falling validation F1 after depth 6 show that the tree is fitting patterns specific to its training rows. A greedy tree repeatedly chooses splits that improve its local training criterion, so unrestricted splitting can memorize noise rather than generalise to new subscribers.

### Cross-validation tuning

Both searches use `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, run only on the 1,440 training rows, and optimise churn-class F1.

| model | grid | combinations | model fits | best parameters | mean CV F1 | CV F1 std. dev. |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| Logistic regression | `C ∈ {0.01, 0.1, 1, 10, 100}` | 5 | 25 | `C=100` | 0.507 | 0.035 |
| Random forest | `n_estimators ∈ {50,100,150}`, `max_depth ∈ {3,4,5,6,8}`, `max_features ∈ {3,4,5}` | 45 | 225 | `n_estimators=100`, `max_depth=8`, `max_features=5` | 0.439 | 0.061 |

The logistic model is more consistent across folds because its F1 standard deviation is lower (0.035 versus 0.061). Consistency matters because an intervention programme should not depend heavily on which particular subscribers happen to fall into a training sample.

### Cost-based threshold and final test evaluation

For each tuned model, validation probabilities were evaluated at every threshold from 0.10 to 0.90 in increments of 0.05. Cost is `1,200 × false negatives + 300 × false positives`; the minimum on this validation-only curve was selected.

| model | cheapest validation threshold | validation cost (INR) |
| --- | ---: | ---: |
| Tuned logistic regression | 0.20 | 56,400 |
| Tuned random forest | 0.30 | 53,100 |

| policy or final test model | TN | FP | FN | TP | precision | recall | F1 | total cost (INR) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No action | — | 0 | 103 | 0 | — | 0.000 | 0.000 | 123,600 |
| Offer everybody | 0 | 377 | 0 | 103 | 0.215 | 1.000 | 0.354 | 113,100 |
| Tuned logistic regression at 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |
| Tuned random forest at 0.30 | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 |

The tuned random forest was selected before looking at the test scores because it had the lower validation intervention cost, INR 53,100 versus INR 56,400. Its test cost is INR 54,900, 44.4% of the no-action cost, with 0.718 recall and 0.607 F1, clearing all required deployment bars. Logistic regression is simpler to explain and happens to have a lower test cost in this one holdout, but choosing it after seeing that test result would leak test information; the forest is explained to the desk with its feature-importance ranking.

### Explainability, persistence, and scoring

| random-forest feature name | importance | business reading |
| --- | ---: | --- |
| `numeric__support_calls_90d` | 0.196 | More recent support contact is the strongest warning signal. |
| `numeric__recency_days` | 0.091 | A longer gap since a successful recharge increases risk. |
| `numeric__tenure_months` | 0.082 | Subscriber tenure is an important retention signal. |
| `numeric__n_success_6m` | 0.079 | Recent successful recharge history helps distinguish engagement patterns. |
| `numeric__hd_hours_per_week` | 0.067 | HD viewing behaviour contributes useful usage context. |

| logistic-regression feature | coefficient sign and value | business reading |
| --- | ---: | --- |
| `numeric__support_calls_90d` | +1.075 | More support calls raise the predicted churn odds. |
| `numeric__tenure_months` | −0.511 | Longer-tenured subscribers are less likely to churn. |
| `numeric__n_failed_6m` | +0.211 | Failed recharge attempts indicate payment friction and higher churn risk. |

The selected pipeline is persisted as `outputs/churn_model.joblib`, including its deployment threshold (0.30) and the feature-column list. Reloading it reproduces the original test probabilities and thresholded predictions exactly. `outputs/test_scores.csv` has 480 rows and the columns `subscriber_id`, `churn_probability`, and `churned`.

The isolation order is: **split once into train/validation/test → fit imputers, scaler, encoders and candidate models on train only → select hyperparameters by train-only cross-validation → choose a threshold on validation only → evaluate the fixed selected model once on test**. No imputer, scaler, encoder, hyperparameter search, or threshold search saw a test row.

### How to check Part B acceptance criteria

Run `python src/part_b.py` after Part A. The final JSON must show `"all_acceptance_checks_pass": true`; it verifies no missing transformed values, 480 score rows with the required columns, exact predictions after model reload, exclusion of both leakage fields, and the selected model's test bars. The output also prints every requested metric, grid-search result, threshold cost curve, and feature explanation.

## Part C

To be implemented: subscriber segmentation, next-cycle revenue prediction, and revenue-at-risk ranking.

## Part D

To be implemented: ticket classification and extraction, policy-grounded retrieval, and retention briefs.

## Limitations and Next Steps

The source data is synthetic and represents a fixed historical snapshot. In a production system, schema validation, data-quality alerts, incremental loads, access controls, and monitoring would be added before model deployment. Missing-value handling remains intentionally absent from Part A and must be learned from training data in Part B.
