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
8. `python src/part_c.py`

The final line of step 5 is:

`generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`

Step 6 creates `data/clean/subscribers.csv`, `data/clean/recharges.csv`, `data/clean/plans.csv`, and `data/tataplay.db`. Step 7 creates `outputs/churn_model.joblib` and `outputs/test_scores.csv`. Step 8 creates `outputs/segments.csv` and `outputs/retention_priority.csv` and prints Part C's validation report.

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

### Problem framing

| Question | Answer |
| --- | --- |
| Decision driven | Decide which subscribers receive a proactive retention alert and offer before the April 2026 cancellation decision. |
| Who acts | The retention desk prioritises high-risk subscribers for outreach instead of treating every subscriber alike. |
| Target column | `churned` |
| Target type | Binary category: 1 is churned and 0 is stayed. |
| Cost of error | Missing a churner costs INR 1,200; offering a subscriber who stays costs INR 300. |

There are 514 churners out of 2,400 subscribers (21.42%).

### Modelling table, split, and leakage

The modelling table adds three recharge features as of 2026-03-31: `n_success_6m`, `n_failed_6m`, and `recency_days` since the last successful recharge. Subscribers with no recharge rows have zero counts; recency is missing for 76 subscribers. The 12 numeric features are `tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, and `recency_days`. The four categorical features are `city`, `plan_id`, `payment_mode`, and `auto_renew`.

| split | rows | churners | purpose |
| --- | ---: | ---: | --- |
| Train | 1,440 | 308 | Fit preprocessing and candidate models. |
| Validation | 480 | 103 | Select hyperparameters and alert threshold. |
| Test | 480 | 103 | Evaluate the fixed selected approach once. |

The 20% stratified test split is created first, then the remaining rows are split 75%/25% into train and validation, both with `random_state=42`. The test set is used only for final evaluation after all modelling and threshold choices are complete.

`closure_request_logged` and `next_cycle_recharge_inr` are known only after the prediction time and are excluded from every deployable model. The leakage experiment below treats `closure_request_logged` as categorical and `next_cycle_recharge_inr` as numeric, with its blanks handled by the same in-pipeline median imputer.

| validation RandomForestClassifier(100, random_state=42) | accuracy | churn-class F1 |
| --- | ---: | ---: |
| With leakage columns | 0.983 | 0.961 |
| Without leakage columns | 0.823 | 0.514 |

The leaky fields contain a leaving action or next-cycle outcome that is unavailable to the retention desk when it needs to act. Their high score is hindsight rather than a model that can operate in production.

### Leakage-safe preprocessing

Every model is a `Pipeline` containing one `ColumnTransformer`. Numeric features receive `SimpleImputer(strategy="median")` then `StandardScaler`; categorical features receive `SimpleImputer(strategy="most_frequent")` then `OneHotEncoder(handle_unknown="ignore")`. The transformer is fitted on training rows only.

| check | result |
| --- | ---: |
| Output columns after transform | 31 |
| Learned median age | 38.0 |
| Learned scaler mean for `tenure_months` | 22.65 |
| Full-data mean for `tenure_months` | 22.46 |
| Missing values after train transformation | 0 |

The means differ because the scaler only sees the randomly selected training rows, while the full-data mean includes validation and test rows that must remain isolated.

### Baseline, simple models, and overfitting

| validation model | training accuracy | validation accuracy | precision | recall | churn F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority baseline: always stays | — | 0.785 | 0.000 | 0.000 | 0.000 |
| Logistic regression (`max_iter=1000`) | — | 0.833 | 0.646 | 0.495 | 0.560 |
| Unrestricted decision tree | 1.000 | 0.750 | 0.429 | 0.495 | 0.459 |
| Default random forest (100 trees) | 1.000 | 0.823 | 0.625 | 0.437 | 0.514 |

| max_depth | training accuracy | validation churn F1 |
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

The growing gap between training accuracy and validation F1 after depth 6 shows overfitting. A greedy tree repeatedly optimises local training splits and can memorize noise instead of generalising.

### Cross-validation tuning

Both searches use `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and optimise F1 on training rows only.

| model | grid | combinations | model fits | best parameters | mean CV F1 | CV F1 standard deviation |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| Logistic regression | `C ∈ {0.01, 0.1, 1, 10, 100}` | 5 | 25 | `C=100` | 0.507 | 0.035 |
| Random forest | `n_estimators ∈ {50,100,150}`, `max_depth ∈ {3,4,5,6,8}`, `max_features ∈ {3,4,5}` | 45 | 225 | `n_estimators=100`, `max_depth=8`, `max_features=5` | 0.439 | 0.061 |

Logistic regression is more consistent across folds because its F1 standard deviation is lower (0.035 compared with 0.061). This matters because the desk needs an intervention programme that does not vary strongly with the sampled training subscribers.

### Cost-based threshold and final test evaluation

Validation probabilities are evaluated at every threshold from 0.10 to 0.90 in increments of 0.05. Cost is `1,200 × false negatives + 300 × false positives`, and each model uses its own cheapest validation threshold.

| model | selected validation threshold | validation cost (INR) |
| --- | ---: | ---: |
| Tuned logistic regression | 0.20 | 56,400 |
| Tuned random forest | 0.30 | 53,100 |

| policy or test model | TN | FP | FN | TP | precision | recall | F1 | total cost (INR) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No action | — | 0 | 103 | 0 | — | 0.000 | 0.000 | 123,600 |
| Offer everybody | 0 | 377 | 0 | 103 | 0.215 | 1.000 | 0.354 | 113,100 |
| Tuned logistic regression at 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |
| Tuned random forest at 0.30 | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 |

The random forest was selected using the lower validation cost, INR 53,100 versus INR 56,400, before test evaluation. Its test cost is INR 54,900, or 44.4% of the no-action cost, with recall 0.718 and F1 0.607. Logistic regression is easier to explain and happens to cost less on this one test split, but selecting it after seeing test results would leak test information. The retention desk receives the forest's ranked feature explanations to support action.

### Explainability, persistence, and scores

| random-forest feature name | importance | business reading |
| --- | ---: | --- |
| `numeric__support_calls_90d` | 0.196 | Recent support contact is the strongest warning signal. |
| `numeric__recency_days` | 0.091 | Longer time since successful recharge raises risk. |
| `numeric__tenure_months` | 0.082 | Tenure contributes materially to retention risk. |
| `numeric__n_success_6m` | 0.079 | Successful recharge history distinguishes engagement patterns. |
| `numeric__hd_hours_per_week` | 0.067 | HD viewing provides useful usage context. |

| logistic-regression feature | coefficient | business reading |
| --- | ---: | --- |
| `numeric__support_calls_90d` | +1.075 | More support calls raise predicted churn odds. |
| `numeric__tenure_months` | −0.511 | Longer tenure lowers predicted churn odds. |
| `numeric__n_failed_6m` | +0.211 | Failed recharges indicate payment friction and higher risk. |

The selected pipeline is saved to `outputs/churn_model.joblib` with its 0.30 deployment threshold and feature list. Reloading it reproduces original test probabilities and thresholded predictions exactly. `outputs/test_scores.csv` has 480 rows and the columns `subscriber_id`, `churn_probability`, and `churned`.

The isolation order is **split into train, validation, and test → fit preprocessing and models on train only → choose hyperparameters by train-only cross-validation → select threshold on validation → evaluate the fixed selected model once on test**. No imputer, scaler, encoder, hyperparameter search, or threshold search saw test rows.

### How to check Part B acceptance criteria

Run `python src/part_b.py` after Part A. The final JSON must show `"all_acceptance_checks_pass": true`; it checks that transformed training data has no missing values, the score file has 480 rows and required columns, reloading reproduces predictions, leakage fields are excluded, and the selected model clears the test cost, recall, and F1 bars.

## Part C

### K-means segmentation

K-means uses `tenure_months`, `hours_watched_per_week`, and `monthly_recharge_inr` for all 2,400 clean subscribers. The three features are standardised with `StandardScaler` before clustering. Every run uses `n_init=10` and `random_state=42`.

| K | inertia | silhouette score |
| ---: | ---: | ---: |
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| 4 | 2193.9 | 0.340 |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

I selected **K=4**. The inertia elbow remains useful through four clusters and K=4 creates four actionable, distinct subscriber groups without the added operational complexity of further splits. K=8 always has lower inertia than K=2 because additional centroids can only reduce each point's nearest-centroid distance. K=2 has the highest silhouette here because it makes broad, well-separated groups, but neither metric alone determines whether the resulting groups are sufficiently useful for retention actions.

### Segment profiles and assignment

Cluster IDs are labels only, not a ranking. The names and actions below are assigned after clustering; `churned` is used only to describe the groups and was never an input to K-means.

| segment ID | business name | size | mean tenure (months) | mean weekly hours | mean monthly recharge (INR) | churn rate | recommended action |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | Value Viewers | 593 | 23.6 | 7.1 | 301.3 | 22.4% | Offer a low-cost bundle or recharge reminder. |
| 1 | Established Viewers | 543 | 34.2 | 22.2 | 559.7 | 13.4% | Use loyalty recognition and a tailored upgrade check-in. |
| 2 | Premium | 480 | 34.2 | 33.6 | 942.3 | 10.6% | Offer a concierge plan review and premium-content retention benefit. |
| 3 | At-Risk | 784 | 6.3 | 14.9 | 513.5 | 32.8% | Prioritise proactive outreach and resolve payment or support friction. |

Premium has the highest mean monthly recharge. At-Risk has the highest churn rate.

For a new subscriber with tenure 4 months, 15 weekly hours, and monthly recharge INR 520, the fitted scaler produces the standardised vector `(-1.206, -0.323, -0.143)`. The Euclidean distances from this point to the fitted centroids are calculated by hand below.

| segment ID | segment name | distance |
| ---: | --- | ---: |
| 0 | Value Viewers | 1.708 |
| 1 | Established Viewers | 2.094 |
| 2 | Premium | 3.117 |
| 3 | At-Risk | 0.153 |

The nearest centroid is At-Risk (segment 3), and `kmeans.predict` on the same scaled values also returns segment 3. `outputs/segments.csv` contains all 2,400 subscribers with columns `subscriber_id`, `segment_id`, and `segment_name`.

### Collinearity and next-cycle spend model

The viewing-feature correlation matrix is:

| feature | hours watched | HD hours | sports hours | channels watched |
| --- | ---: | ---: | ---: | ---: |
| hours watched | 1.000 | 0.979 | 0.947 | 0.938 |
| HD hours | 0.979 | 1.000 | 0.927 | 0.921 |
| sports hours | 0.947 | 0.927 | 1.000 | 0.891 |
| channels watched | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs above absolute correlation 0.9 are hours–HD (0.979), hours–sports (0.947), hours–channels (0.938), HD–sports (0.927), and HD–channels (0.921). Sports–channels is 0.891, below the reporting threshold.

The spend models use only the 1,886 subscribers who did not churn. They predict `next_cycle_recharge_inr` from `monthly_recharge_inr`, `tenure_months`, the four correlated viewing features, and `support_calls_90d`. The `train_test_split(test_size=0.2, random_state=42)` produces 1,508 training rows and 378 test rows. Every model pipeline is `StandardScaler` followed by the stated estimator; Ridge and Lasso select alpha with five-fold grid search using R².

| model | selected alpha | mean cross-validated R² | test R² | test MAE (INR) | test RMSE (INR) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear regression | — | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso | 0.10 | 0.9941 | 0.9930 | 20.11 | 24.65 |

Lasso sets the coefficients of `tenure_months`, `hours_watched_per_week`, and `channels_watched` exactly to zero. When correlated features carry overlapping signal, Lasso can keep one representative feature and set another redundant feature to zero with little loss in prediction accuracy. This sparsity does not mean the removed feature has no relationship with spend; it may simply be substitutable for retained correlated features.

For the stability experiment, five random 80% subsamples of the training rows were refit with a standardised linear model and `Ridge(alpha=30)`. The population standard deviation (`np.std(..., ddof=0)`) of the standardised `hours_watched_per_week` coefficient is 1.945 for linear regression and 0.896 for Ridge. Ridge is substantially more stable, so individual ordinary-linear-regression coefficients should not be over-interpreted when inputs are strongly correlated.

### Revenue at risk

The best Ridge pipeline predicts next-cycle recharge for every Part B test subscriber, including subscribers who churned. Revenue at risk is `churn_probability × predicted_next_recharge_inr`.

`outputs/retention_priority.csv` contains the 15 highest-ranked subscribers with columns `subscriber_id`, `churn_probability`, `predicted_next_recharge_inr`, `revenue_at_risk_inr`, `segment_name`, and `churned`. Their combined revenue at risk is INR 8,716.53, and 12 of the 15 actually churned. This list uses Part B test subscribers whose outcomes are already known, so it illustrates the method rather than providing a forward-looking evaluation.

### How to check Part C acceptance criteria

Run `python src/part_c.py` after Parts A and B. The final JSON must show `"all_acceptance_checks_pass": true`; it checks the 2,400-row segment file, its exact columns, manual-assignment agreement, the 1,508/378 spend-model split, Ridge coefficient stability, the 15-row priority-list schema, and its at-least-nine-churner bar.

## Part D

To be implemented: ticket classification and extraction, policy-grounded retrieval, and retention briefs.

## Limitations and Next Steps

The source data is synthetic and represents a fixed historical snapshot. In a production system, schema validation, data-quality alerts, incremental loads, access controls, and monitoring would be added before model deployment. Missing-value handling remains intentionally absent from Part A and must be learned from training data in Part B.
