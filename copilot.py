"""Retention Copilot briefs combining Part A SQL, Part B scoring, Part C segments, and policy retrieval."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

from features import build_subscriber_feature_row_from_sql
from llm_client import call_llm
from rag import build_policy_collection, format_context, read_policy_texts, retrieve


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
DB_PATH = ROOT / "data" / "tataplay.db"


class RetentionBrief(BaseModel):
    """Validated schema returned by the Retention Brief prompt."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def risk_band(probability: float) -> str:
    """Map a churn probability to the agreed operational retention band."""
    if probability >= 0.40:
        return "High"
    if probability >= 0.20:
        return "Medium"
    return "Low"


def _parse_brief_with_retry(system: str, user: str, parser: PydanticOutputParser) -> tuple[RetentionBrief | None, int, str | None]:
    """Call the brief model and retry up to twice with its parser error appended to chat history."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for attempt in range(1, 4):
        response = call_llm(messages)
        try:
            return parser.parse(response), attempt, None
        except OutputParserException as error:
            if attempt == 3:
                return None, attempt, str(error)
            messages.extend(
                [
                    {"role": "assistant", "content": response},
                    {"role": "user", "content": f"VALIDATION ERROR: {error}"},
                ]
            )
    return None, 3, "Unexpected retry-loop exit"


def build_brief(subscriber_id: str, collection=None) -> dict[str, object]:
    """Build, validate, and consistency-check one retention brief for a priority subscriber."""
    priority = pd.read_csv(OUTPUT_DIR / "retention_priority.csv").set_index("subscriber_id")
    segments = pd.read_csv(OUTPUT_DIR / "segments.csv").set_index("subscriber_id")
    if subscriber_id not in priority.index:
        raise KeyError(f"{subscriber_id} is not in retention_priority.csv")
    listed_probability = float(priority.loc[subscriber_id, "churn_probability"])
    with sqlite3.connect(DB_PATH) as connection:
        feature_row = build_subscriber_feature_row_from_sql(connection, subscriber_id)
    feature_row = feature_row.replace({None: np.nan})
    model = joblib.load(OUTPUT_DIR / "churn_model.joblib")
    model_probability = float(model.predict_proba(feature_row[model.feature_columns_])[:, 1][0])
    if round(model_probability, 4) != round(listed_probability, 4):
        raise AssertionError(f"Saved model and score file disagree for {subscriber_id}")

    tenure = int(feature_row.loc[0, "tenure_months"])
    failed = int(feature_row.loc[0, "n_failed_6m"])
    band = risk_band(listed_probability)
    segment = str(segments.loc[subscriber_id, "segment_name"])
    if collection is None:
        collection, _ = build_policy_collection()
    query = f"retention offer for a {band} risk subscriber with {tenure} months tenure and {failed} failed recharges"
    policy_chunks = retrieve(collection, query, k=3)
    user = (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {band}\n"
        f"tenure_months: {tenure}\n"
        f"failed_recharges_6m: {failed}\n"
        f"segment: {segment}\n\n"
        f"POLICY CONTEXT:\n{format_context(policy_chunks)}"
    )
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    system = (
        "RETENTION BRIEF. Reply with one JSON object only. Use only the policy context. "
        f"{parser.get_format_instructions()}"
    )
    brief, attempts, error = _parse_brief_with_retry(system, user, parser)
    facts = {
        "subscriber_id": subscriber_id,
        "churn_probability": listed_probability,
        "risk_band": band,
        "tenure_months": tenure,
        "failed_recharges_6m": failed,
        "segment": segment,
        "rescored_probability": model_probability,
    }
    if brief is None:
        return {"facts": facts, "status": "manual_review", "attempts": attempts, "brief": None, "error": error}
    real_policy_files = set(read_policy_texts())
    if brief.subscriber_id != subscriber_id or brief.risk_band != band or brief.policy_source not in real_policy_files:
        raise AssertionError(f"Retention Brief consistency check failed for {subscriber_id}")
    if brief.policy_source != "retention_offers_policy.txt":
        raise AssertionError(f"Unexpected retention policy source for {subscriber_id}: {brief.policy_source}")
    return {"facts": facts, "status": "valid", "attempts": attempts, "brief": brief.model_dump(), "error": None}


def generate_briefs() -> dict[str, object]:
    """Write validated JSONL retention briefs for all 15 Part C priority subscribers."""
    priority = pd.read_csv(OUTPUT_DIR / "retention_priority.csv")
    collection, _ = build_policy_collection()
    rows = [build_brief(str(subscriber_id), collection) for subscriber_id in priority["subscriber_id"]]
    output_path = OUTPUT_DIR / "retention_briefs.jsonl"
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    valid = [row for row in rows if row["status"] == "valid"]
    if len(valid) != len(rows):
        raise AssertionError("Every priority subscriber must receive a valid retention brief")
    return {
        "valid_briefs": len(valid),
        "risk_band_counts": dict(Counter(row["facts"]["risk_band"] for row in valid)),
        "recommended_action_counts": dict(Counter(row["brief"]["recommended_action"] for row in valid)),
        "policy_sources": sorted({row["brief"]["policy_source"] for row in valid}),
    }
