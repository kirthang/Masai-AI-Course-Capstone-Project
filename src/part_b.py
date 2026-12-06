"""Train and evaluate the leakage-safe April 2026 churn model.

All learned preprocessing and model fitting use training rows only.  The
validation split selects hyperparameters and the intervention threshold; the
test split is touched once for final evaluation and score-file creation.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "clean"
OUTPUT_DIR = ROOT / "outputs"
SNAPSHOT_DATE = pd.Timestamp("2026-03-31")

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]
CATEGORICAL_FEATURES = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LEAKAGE_FEATURES = ["closure_request_logged", "next_cycle_recharge_inr"]
TARGET = "churned"
MISSED_CHURN_COST = 1200
NEEDLESS_OFFER_COST = 300
THRESHOLDS = np.arange(0.10, 0.91, 0.05).round(2)


def build_modelling_table(subscribers: pd.DataFrame, recharges: pd.DataFrame) -> pd.DataFrame:
    """Add six-month recharge counts and recency, preserving no-recharge recency as missing."""
    recharges = recharges.copy()
    recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"], format="%Y-%m-%d")
    six_months = recharges.loc[
        recharges["recharge_date"].between(pd.Timestamp("2025-10-01"), SNAPSHOT_DATE)
    ].copy()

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
    table = subscribers.merge(counts, on="subscriber_id", how="left").merge(
        last_success, on="subscriber_id", how="left"
    )
    # These are structural zeros, not imputation: a subscriber without any
    # recharge row made zero successful and zero failed attempts in the period.
    table[["n_success_6m", "n_failed_6m"]] = table[["n_success_6m", "n_failed_6m"]].fillna(0).astype(int)
    table["recency_days"] = (SNAPSHOT_DATE - table["last_successful_recharge"]).dt.days
    return table.drop(columns="last_successful_recharge")


def make_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )


def make_pipeline(model, numeric: list[str] = NUMERIC_FEATURES, categorical: list[str] = CATEGORICAL_FEATURES) -> Pipeline:
    return Pipeline(steps=[("preprocess", make_preprocessor(numeric, categorical)), ("model", model)])


def classification_metrics(y_true: pd.Series, prediction: np.ndarray) -> dict[str, float | int]:
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "cost_inr": int(fn * MISSED_CHURN_COST + fp * NEEDLESS_OFFER_COST),
    }


def choose_threshold(y_true: pd.Series, probabilities: np.ndarray) -> tuple[float, dict[str, float | int], list[dict[str, float | int]]]:
    curve: list[dict[str, float | int]] = []
    for threshold in THRESHOLDS:
        metrics = classification_metrics(y_true, (probabilities >= threshold).astype(int))
        curve.append({"threshold": float(threshold), **metrics})
    best = min(curve, key=lambda point: (point["cost_inr"], point["threshold"]))
    return float(best["threshold"]), best, curve


def as_json(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialise {type(value).__name__}")


def main() -> None:
    subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
    recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")
    table = build_modelling_table(subscribers, recharges)
    if int(table["recency_days"].isna().sum()) != 76:
        raise ValueError("Expected 76 subscribers with no successful-recharge recency")

    X = table[FEATURES].copy()
    y = table[TARGET].astype(int)
    subscriber_ids = table["subscriber_id"].copy()

    X_train_valid, X_test, y_train_valid, y_test, ids_train_valid, ids_test = train_test_split(
        X, y, subscriber_ids, test_size=0.20, stratify=y, random_state=42
    )
    X_train, X_valid, y_train, y_valid, ids_train, ids_valid = train_test_split(
        X_train_valid, y_train_valid, ids_train_valid, test_size=0.25, stratify=y_train_valid, random_state=42
    )

    leakage_X = table[FEATURES + LEAKAGE_FEATURES]
    leakage_numeric = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
    leakage_categorical = CATEGORICAL_FEATURES + ["closure_request_logged"]
    X_leak_train_valid, X_leak_test, y_leak_train_valid, y_leak_test = train_test_split(
        leakage_X, y, test_size=0.20, stratify=y, random_state=42
    )
    X_leak_train, X_leak_valid, y_leak_train, y_leak_valid = train_test_split(
        X_leak_train_valid, y_leak_train_valid, test_size=0.25, stratify=y_leak_train_valid, random_state=42
    )
    leaky_forest = make_pipeline(
        RandomForestClassifier(n_estimators=100, random_state=42), leakage_numeric, leakage_categorical
    ).fit(X_leak_train, y_leak_train)
    honest_forest = make_pipeline(RandomForestClassifier(n_estimators=100, random_state=42)).fit(X_train, y_train)
    leakage_experiment = {
        "with_leakage": classification_metrics(y_leak_valid, leaky_forest.predict(X_leak_valid)),
        "without_leakage": classification_metrics(y_valid, honest_forest.predict(X_valid)),
    }

    probe_preprocessor = make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES).fit(X_train)
    transformed_train = probe_preprocessor.transform(X_train)
    transformed_array = transformed_train.toarray() if hasattr(transformed_train, "toarray") else transformed_train
    numeric_transformer = probe_preprocessor.named_transformers_["numeric"]
    median_age = float(
        numeric_transformer.named_steps["imputer"].statistics_[NUMERIC_FEATURES.index("age")]
    )
    scaler_tenure_mean = float(
        numeric_transformer.named_steps["scaler"].mean_[NUMERIC_FEATURES.index("tenure_months")]
    )
    preprocessing_report = {
        "output_columns": int(transformed_train.shape[1]),
        "median_age": median_age,
        "scaler_tenure_mean": scaler_tenure_mean,
        "full_data_tenure_mean": float(table["tenure_months"].mean()),
        "transformed_training_has_missing": bool(np.isnan(transformed_array).any()),
    }

    baseline_prediction = np.zeros(len(y_valid), dtype=int)
    baseline = classification_metrics(y_valid, baseline_prediction)
    logistic = make_pipeline(LogisticRegression(max_iter=1000)).fit(X_train, y_train)
    tree = make_pipeline(DecisionTreeClassifier(random_state=42)).fit(X_train, y_train)
    forest = make_pipeline(RandomForestClassifier(n_estimators=100, random_state=42)).fit(X_train, y_train)
    validation_models = {
        "logistic_regression": classification_metrics(y_valid, logistic.predict(X_valid)),
        "decision_tree": {
            "training_accuracy": float(accuracy_score(y_train, tree.predict(X_train))),
            **classification_metrics(y_valid, tree.predict(X_valid)),
        },
        "random_forest": {
            "training_accuracy": float(accuracy_score(y_train, forest.predict(X_train))),
            **classification_metrics(y_valid, forest.predict(X_valid)),
        },
    }
    depth_sweep: list[dict[str, float | int]] = []
    for depth in range(1, 11):
        depth_tree = make_pipeline(DecisionTreeClassifier(max_depth=depth, random_state=42)).fit(X_train, y_train)
        depth_sweep.append(
            {
                "max_depth": depth,
                "training_accuracy": float(accuracy_score(y_train, depth_tree.predict(X_train))),
                "validation_f1": float(f1_score(y_valid, depth_tree.predict(X_valid), zero_division=0)),
            }
        )

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    logistic_grid = GridSearchCV(
        make_pipeline(LogisticRegression(max_iter=1000)),
        param_grid={"model__C": [0.01, 0.1, 1, 10, 100]},
        scoring="f1",
        cv=folds,
        n_jobs=1,
        refit=True,
    ).fit(X_train, y_train)
    forest_grid = GridSearchCV(
        make_pipeline(RandomForestClassifier(random_state=42)),
        param_grid={
            "model__n_estimators": [50, 100, 150],
            "model__max_depth": [3, 4, 5, 6, 8],
            "model__max_features": [3, 4, 5],
        },
        scoring="f1",
        cv=folds,
        n_jobs=1,
        refit=True,
    ).fit(X_train, y_train)
    tuning = {
        "logistic_regression": {
            "combinations": 5,
            "model_fits": 25,
            "best_params": logistic_grid.best_params_,
            "best_mean_cv_f1": float(logistic_grid.best_score_),
            "best_cv_f1_std": float(logistic_grid.cv_results_["std_test_score"][logistic_grid.best_index_]),
        },
        "random_forest": {
            "combinations": 45,
            "model_fits": 225,
            "best_params": forest_grid.best_params_,
            "best_mean_cv_f1": float(forest_grid.best_score_),
            "best_cv_f1_std": float(forest_grid.cv_results_["std_test_score"][forest_grid.best_index_]),
        },
    }

    tuned_models = {
        "logistic_regression": logistic_grid.best_estimator_,
        "random_forest": forest_grid.best_estimator_,
    }
    threshold_selection: dict[str, dict[str, object]] = {}
    for name, model in tuned_models.items():
        validation_probability = model.predict_proba(X_valid)[:, 1]
        threshold, minimum_cost, curve = choose_threshold(y_valid, validation_probability)
        threshold_selection[name] = {
            "threshold": threshold,
            "validation_metrics": minimum_cost,
            "validation_cost_curve": curve,
        }

    final_test: dict[str, dict[str, float | int]] = {}
    test_probabilities: dict[str, np.ndarray] = {}
    for name, model in tuned_models.items():
        test_probability = model.predict_proba(X_test)[:, 1]
        test_probabilities[name] = test_probability
        test_prediction = (test_probability >= threshold_selection[name]["threshold"]).astype(int)
        final_test[name] = classification_metrics(y_test, test_prediction)
    reference_policies = {
        "no_action_cost_inr": int(MISSED_CHURN_COST * y_test.sum()),
        "offer_everyone_cost_inr": int(NEEDLESS_OFFER_COST * (len(y_test) - y_test.sum())),
    }

    selected_name = min(
        threshold_selection,
        key=lambda name: threshold_selection[name]["validation_metrics"]["cost_inr"],
    )
    selected_model = tuned_models[selected_name]
    selected_threshold = float(threshold_selection[selected_name]["threshold"])
    # Keep deployment metadata with the fitted pipeline without altering sklearn predictions.
    selected_model.retention_threshold_ = selected_threshold
    selected_model.feature_columns_ = FEATURES
    selected_model.model_name_ = selected_name
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = OUTPUT_DIR / "churn_model.joblib"
    joblib.dump(selected_model, model_path)
    reloaded_model = joblib.load(model_path)
    reload_probabilities = reloaded_model.predict_proba(X_test)[:, 1]
    reload_prediction = (reload_probabilities >= reloaded_model.retention_threshold_).astype(int)
    original_prediction = (test_probabilities[selected_name] >= selected_threshold).astype(int)
    reload_matches = bool(
        np.array_equal(reload_prediction, original_prediction)
        and np.array_equal(reload_probabilities, test_probabilities[selected_name])
    )
    pd.DataFrame(
        {
            "subscriber_id": ids_test.to_numpy(),
            "churn_probability": test_probabilities[selected_name],
            "churned": y_test.to_numpy(),
        }
    ).to_csv(OUTPUT_DIR / "test_scores.csv", index=False)

    feature_names = forest_grid.best_estimator_.named_steps["preprocess"].get_feature_names_out()
    importances = forest_grid.best_estimator_.named_steps["model"].feature_importances_
    top_forest_features = [
        {"feature": str(feature), "importance": float(importance)}
        for feature, importance in sorted(zip(feature_names, importances), key=lambda pair: pair[1], reverse=True)[:5]
    ]
    logistic_feature_names = logistic_grid.best_estimator_.named_steps["preprocess"].get_feature_names_out()
    logistic_coefficients = logistic_grid.best_estimator_.named_steps["model"].coef_[0]
    requested_coefficients = {}
    for feature in ["numeric__support_calls_90d", "numeric__tenure_months", "numeric__n_failed_6m"]:
        requested_coefficients[feature] = float(logistic_coefficients[list(logistic_feature_names).index(feature)])

    report = {
        "class_balance": {"churned": int(y.sum()), "total": int(len(y)), "churn_rate_pct": float(y.mean() * 100)},
        "feature_counts": {"numeric": len(NUMERIC_FEATURES), "categorical": len(CATEGORICAL_FEATURES)},
        "recency_missing": int(table["recency_days"].isna().sum()),
        "split": {
            "train_rows": int(len(X_train)),
            "validation_rows": int(len(X_valid)),
            "test_rows": int(len(X_test)),
            "train_churners": int(y_train.sum()),
            "validation_churners": int(y_valid.sum()),
            "test_churners": int(y_test.sum()),
        },
        "leakage_columns_excluded": LEAKAGE_FEATURES,
        "leakage_experiment": leakage_experiment,
        "preprocessing": preprocessing_report,
        "baseline": baseline,
        "validation_models": validation_models,
        "depth_sweep": depth_sweep,
        "tuning": tuning,
        "threshold_selection": threshold_selection,
        "test_evaluation": final_test,
        "reference_policies": reference_policies,
        "selected_model": selected_name,
        "selected_threshold": selected_threshold,
        "selected_model_test_metrics": final_test[selected_name],
        "top_random_forest_features": top_forest_features,
        "logistic_coefficients": requested_coefficients,
        "reload_predictions_match": reload_matches,
        "acceptance_checks": {
            "no_missing_after_training_transform": not preprocessing_report["transformed_training_has_missing"],
            "test_scores_has_480_rows": len(ids_test) == 480,
            "test_scores_columns": list(pd.read_csv(OUTPUT_DIR / "test_scores.csv").columns)
            == ["subscriber_id", "churn_probability", "churned"],
            "reload_reproduces_predictions": reload_matches,
            "selected_model_has_no_leakage_columns": not any(column in FEATURES for column in LEAKAGE_FEATURES),
            "selected_model_meets_test_bars": (
                final_test[selected_name]["cost_inr"] <= 0.60 * reference_policies["no_action_cost_inr"]
                and final_test[selected_name]["recall"] >= 0.55
                and final_test[selected_name]["f1"] >= 0.50
            ),
        },
    }
    report["all_acceptance_checks_pass"] = all(report["acceptance_checks"].values())
    print(json.dumps(report, indent=2, default=as_json))
    if not report["all_acceptance_checks_pass"]:
        raise SystemExit("Part B acceptance checks failed; inspect the report above.")


if __name__ == "__main__":
    main()
