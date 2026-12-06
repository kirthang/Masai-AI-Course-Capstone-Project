"""Segment subscribers, model next-cycle spend, and rank revenue at risk."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "clean"
OUTPUT_DIR = ROOT / "outputs"
CLUSTER_FEATURES = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
REVENUE_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]
CORRELATION_FEATURES = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def regression_pipeline(model) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def metrics(y_true: pd.Series, prediction: np.ndarray) -> dict[str, float]:
    return {
        "r2": float(r2_score(y_true, prediction)),
        "mae": float(mean_absolute_error(y_true, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, prediction))),
    }


def make_segment_names(profile: pd.DataFrame) -> dict[int, str]:
    """Give stable descriptive names while keeping cluster IDs as non-ordinal labels."""
    premium = int(profile.loc[profile["mean_monthly_recharge_inr"].idxmax(), "segment_id"])
    at_risk = int(profile.loc[profile["churn_rate"].idxmax(), "segment_id"])
    names: dict[int, str] = {}
    for row in profile.itertuples(index=False):
        segment_id = int(row.segment_id)
        if segment_id == premium:
            names[segment_id] = "Premium"
        elif segment_id == at_risk:
            names[segment_id] = "At-Risk"
        elif row.mean_tenure_months >= profile["mean_tenure_months"].median():
            names[segment_id] = "Established Viewers"
        else:
            names[segment_id] = "Value Viewers"
    return names


def json_default(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialise {type(value).__name__}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
    test_scores = pd.read_csv(OUTPUT_DIR / "test_scores.csv")
    if len(subscribers) != 2400 or len(test_scores) != 480:
        raise ValueError("Part C expects 2,400 clean subscribers and 480 Part B test scores")

    # Cluster selection and fitted final K=4 segmentation.
    cluster_input = subscribers[CLUSTER_FEATURES]
    cluster_scaler = StandardScaler().fit(cluster_input)
    cluster_scaled = cluster_scaler.transform(cluster_input)
    cluster_trials: list[dict[str, float | int]] = []
    for k in range(2, 9):
        trial = KMeans(n_clusters=k, n_init=10, random_state=42).fit(cluster_scaled)
        cluster_trials.append(
            {
                "k": k,
                "inertia": float(trial.inertia_),
                "silhouette": float(silhouette_score(cluster_scaled, trial.labels_)),
            }
        )
    selected_k = 4
    kmeans = KMeans(n_clusters=selected_k, n_init=10, random_state=42).fit(cluster_scaled)
    subscribers_with_segments = subscribers.copy()
    subscribers_with_segments["segment_id"] = kmeans.labels_
    profile = (
        subscribers_with_segments.groupby("segment_id", as_index=False)
        .agg(
            size=("subscriber_id", "size"),
            mean_tenure_months=("tenure_months", "mean"),
            mean_hours_watched_per_week=("hours_watched_per_week", "mean"),
            mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
            churn_rate=("churned", "mean"),
        )
        .sort_values("segment_id", ignore_index=True)
    )
    segment_names = make_segment_names(profile)
    subscribers_with_segments["segment_name"] = subscribers_with_segments["segment_id"].map(segment_names)
    profile["segment_name"] = profile["segment_id"].map(segment_names)
    recommended_actions = {
        "Premium": "Offer a concierge plan review and premium-content retention benefit.",
        "At-Risk": "Prioritise proactive outreach and resolve payment or support friction.",
        "Established Viewers": "Use loyalty recognition and a tailored upgrade check-in.",
        "Value Viewers": "Offer a low-cost bundle or recharge reminder.",
    }
    profile["recommended_action"] = profile["segment_name"].map(recommended_actions)
    subscribers_with_segments[["subscriber_id", "segment_id", "segment_name"]].to_csv(
        OUTPUT_DIR / "segments.csv", index=False
    )

    new_subscriber = pd.DataFrame([[4, 15, 520]], columns=CLUSTER_FEATURES)
    scaled_new_subscriber = cluster_scaler.transform(new_subscriber)[0]
    distances = np.linalg.norm(kmeans.cluster_centers_ - scaled_new_subscriber, axis=1)
    nearest_segment = int(np.argmin(distances))
    kmeans_prediction = int(kmeans.predict(scaled_new_subscriber.reshape(1, -1))[0])
    prediction_agrees = nearest_segment == kmeans_prediction
    assignment = {
        "new_subscriber": dict(zip(CLUSTER_FEATURES, [4, 15, 520])),
        "scaled_values": dict(zip(CLUSTER_FEATURES, scaled_new_subscriber)),
        "centroid_distances": [
            {
                "segment_id": int(segment_id),
                "segment_name": segment_names[int(segment_id)],
                "distance": float(distance),
            }
            for segment_id, distance in enumerate(distances)
        ],
        "nearest_segment_id": nearest_segment,
        "nearest_segment_name": segment_names[nearest_segment],
        "kmeans_predict_segment_id": kmeans_prediction,
        "predict_agrees": prediction_agrees,
    }

    correlation = subscribers[CORRELATION_FEATURES].corr()
    high_correlation_pairs = [
        {
            "feature_1": first,
            "feature_2": second,
            "correlation": float(correlation.loc[first, second]),
        }
        for first, second in combinations(CORRELATION_FEATURES, 2)
        if abs(correlation.loc[first, second]) > 0.9
    ]

    non_churned = subscribers.loc[subscribers["churned"] == 0].copy()
    X_revenue = non_churned[REVENUE_FEATURES]
    y_revenue = non_churned["next_cycle_recharge_inr"]
    X_train, X_test, y_train, y_test = train_test_split(
        X_revenue, y_revenue, test_size=0.20, random_state=42
    )
    linear = regression_pipeline(LinearRegression()).fit(X_train, y_train)
    linear_cv_r2 = float(cross_val_score(regression_pipeline(LinearRegression()), X_train, y_train, cv=5, scoring="r2").mean())
    ridge_search = GridSearchCV(
        regression_pipeline(Ridge()), {"model__alpha": ALPHAS}, cv=5, scoring="r2", n_jobs=1
    ).fit(X_train, y_train)
    lasso_search = GridSearchCV(
        regression_pipeline(Lasso(max_iter=10000)), {"model__alpha": ALPHAS}, cv=5, scoring="r2", n_jobs=1
    ).fit(X_train, y_train)
    revenue_models = {
        "linear_regression": {
            "best_alpha": None,
            "cv_r2": linear_cv_r2,
            **metrics(y_test, linear.predict(X_test)),
        },
        "ridge": {
            "best_alpha": float(ridge_search.best_params_["model__alpha"]),
            "cv_r2": float(ridge_search.best_score_),
            **metrics(y_test, ridge_search.best_estimator_.predict(X_test)),
        },
        "lasso": {
            "best_alpha": float(lasso_search.best_params_["model__alpha"]),
            "cv_r2": float(lasso_search.best_score_),
            **metrics(y_test, lasso_search.best_estimator_.predict(X_test)),
        },
    }
    lasso_coefficients = lasso_search.best_estimator_.named_steps["model"].coef_
    lasso_zero_features = [
        feature for feature, coefficient in zip(REVENUE_FEATURES, lasso_coefficients) if coefficient == 0
    ]

    hour_index = REVENUE_FEATURES.index("hours_watched_per_week")
    linear_coefficients: list[float] = []
    ridge_coefficients: list[float] = []
    for random_state in range(5):
        sample_X = X_train.sample(frac=0.8, random_state=random_state)
        sample_y = y_train.loc[sample_X.index]
        sampled_linear = regression_pipeline(LinearRegression()).fit(sample_X, sample_y)
        sampled_ridge = regression_pipeline(Ridge(alpha=30)).fit(sample_X, sample_y)
        linear_coefficients.append(float(sampled_linear.named_steps["model"].coef_[hour_index]))
        ridge_coefficients.append(float(sampled_ridge.named_steps["model"].coef_[hour_index]))
    stability = {
        "coefficient": "hours_watched_per_week",
        "ddof": 0,
        "linear_coefficients": linear_coefficients,
        "ridge_alpha_30_coefficients": ridge_coefficients,
        "linear_population_std": float(np.std(linear_coefficients, ddof=0)),
        "ridge_population_std": float(np.std(ridge_coefficients, ddof=0)),
    }

    # Use Part B's held-out subscribers only to illustrate revenue-at-risk ranking.
    priority_base = test_scores.merge(
        subscribers_with_segments[["subscriber_id", "segment_name"] + REVENUE_FEATURES],
        on="subscriber_id",
        how="inner",
        validate="one_to_one",
    )
    priority_base["predicted_next_recharge_inr"] = ridge_search.best_estimator_.predict(
        priority_base[REVENUE_FEATURES]
    )
    priority_base["revenue_at_risk_inr"] = (
        priority_base["churn_probability"] * priority_base["predicted_next_recharge_inr"]
    )
    priority = priority_base.sort_values("revenue_at_risk_inr", ascending=False).head(15).loc[
        :,
        [
            "subscriber_id",
            "churn_probability",
            "predicted_next_recharge_inr",
            "revenue_at_risk_inr",
            "segment_name",
            "churned",
        ],
    ]
    priority.to_csv(OUTPUT_DIR / "retention_priority.csv", index=False)
    priority_summary = {
        "rows": int(len(priority)),
        "sum_revenue_at_risk_inr": float(priority["revenue_at_risk_inr"].sum()),
        "actual_churners": int(priority["churned"].sum()),
    }

    report = {
        "cluster_trials": cluster_trials,
        "selected_k": selected_k,
        "segment_profile": profile.to_dict(orient="records"),
        "new_subscriber_assignment": assignment,
        "correlation_matrix": correlation.to_dict(),
        "high_correlation_pairs": high_correlation_pairs,
        "revenue_split": {"train_rows": int(len(X_train)), "test_rows": int(len(X_test))},
        "revenue_models": revenue_models,
        "lasso_zero_features": lasso_zero_features,
        "stability": stability,
        "priority_summary": priority_summary,
        "acceptance_checks": {
            "all_2400_subscribers_segmented": len(pd.read_csv(OUTPUT_DIR / "segments.csv")) == 2400,
            "segment_columns": list(pd.read_csv(OUTPUT_DIR / "segments.csv").columns)
            == ["subscriber_id", "segment_id", "segment_name"],
            "hand_assignment_agrees_with_predict": prediction_agrees,
            "revenue_split_sizes": len(X_train) == 1508 and len(X_test) == 378,
            "ridge_is_more_stable": stability["ridge_population_std"] < stability["linear_population_std"],
            "priority_has_required_columns_and_rows": (
                len(priority) == 15
                and list(priority.columns)
                == [
                    "subscriber_id",
                    "churn_probability",
                    "predicted_next_recharge_inr",
                    "revenue_at_risk_inr",
                    "segment_name",
                    "churned",
                ]
            ),
            "priority_churn_bar": priority_summary["actual_churners"] >= 9,
        },
    }
    report["all_acceptance_checks_pass"] = all(report["acceptance_checks"].values())
    print(json.dumps(report, indent=2, default=json_default))
    if not report["all_acceptance_checks_pass"]:
        raise SystemExit("Part C acceptance checks failed; inspect the report above.")


if __name__ == "__main__":
    main()
