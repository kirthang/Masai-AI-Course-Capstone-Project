"""Run Part D: offline LLM client tests, ticket flows, grounded RAG, and retention briefs."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mock_llm
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

from copilot import generate_briefs
from llm_client import CLIENT_STATS, call_llm, get_last_finish_reason, reset_client_stats
from rag import (
    FALLBACK_ANSWER,
    answer_question,
    build_policy_collection,
    contains_expected_fact,
    read_policy_texts,
    retrieve,
)


RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "outputs"


class TicketRecord(BaseModel):
    """Schema required for a ticket extraction result."""

    subscriber_id: str | None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def prompt_value_to_messages(prompt_value) -> list[dict[str, str]]:
    """Convert LangChain chat prompt values into the role/content dicts used by call_llm."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    return [{"role": role_map[message.type], "content": str(message.content)} for message in prompt_value.to_messages()]


def call_prompt_value(prompt_value) -> str:
    """Invoke call_llm from a LangChain prompt value for use in a pipe chain."""
    return call_llm(prompt_value_to_messages(prompt_value))


def run_client_demonstrations() -> dict[str, object]:
    """Demonstrate authentication, URL, length, memory, and retry behavior of the client/mock."""
    valid_payload = {"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "Hello"}]}
    mock_llm.reset()
    no_auth_status = mock_llm.post(mock_llm.URL, headers={"Content-Type": "application/json"}, json=valid_payload).status_code
    mock_llm.reset()
    wrong_url_status = mock_llm.post(
        "https://invalid.example/chat", headers={"Authorization": "Bearer demo"}, json=valid_payload
    ).status_code
    mock_llm.reset()
    reset_client_stats()
    call_llm([{"role": "user", "content": "Please describe this in a few words."}], max_tokens=3)
    length_finish_reason = get_last_finish_reason()
    mock_llm.reset()
    reset_client_stats()
    memory_alone = call_llm([{"role": "user", "content": "What is my name?"}])
    mock_llm.reset()
    reset_client_stats()
    memory_with_history = call_llm(
        [
            {"role": "user", "content": "My name is Asha."},
            {"role": "assistant", "content": "Nice to meet you, Asha."},
            {"role": "user", "content": "What is my name?"},
        ]
    )
    mock_llm.reset()
    reset_client_stats()
    for number in range(30):
        call_llm([{"role": "system", "content": "Plain chat."}, {"role": "user", "content": f"Hello {number}"}])
    return {
        "no_authorization_status": no_auth_status,
        "wrong_url_status": wrong_url_status,
        "length_finish_reason": length_finish_reason,
        "memory_alone": memory_alone,
        "memory_with_history": memory_with_history,
        "thirty_call_demo": dict(CLIENT_STATS),
    }


def _classification_system_prompts(examples: pd.DataFrame) -> dict[str, str]:
    """Build weak, strong, and exact-format few-shot classifier prompts."""
    strong = (
        "TICKET CLASSIFIER. You are a subscriber-support ticket routing specialist. "
        "Classify each ticket into exactly one of these allowed labels: billing, signal, plan_change, cancellation. "
        "Respond with only the label. Do not create new labels."
    )
    few_shot_examples = "\n".join(
        f"Ticket: {row.text}\nLabel: {row.label}" for row in examples.itertuples(index=False)
    )
    return {
        "weak": "TICKET CLASSIFIER. Classify the ticket.",
        "zero_shot": strong,
        "few_shot": f"{strong}\n\n{few_shot_examples}",
    }


def run_classifier(tickets: pd.DataFrame, system_prompt: str) -> tuple[list[str], dict[str, int]]:
    """Run a LangChain prompt/function/parser classifier after resetting deterministic mock state."""
    mock_llm.reset()
    reset_client_stats()
    prompt = ChatPromptTemplate.from_messages([("system", system_prompt), ("human", "{ticket}")])
    chain = prompt | call_prompt_value | StrOutputParser()
    outputs = [chain.invoke({"ticket": text}) for text in tickets["text"]]
    return outputs, dict(CLIENT_STATS)


def run_classification_task() -> dict[str, object]:
    """Evaluate weak, zero-shot, and few-shot prompts and write the required classifier CSV."""
    tickets = pd.read_csv(RAW_DIR / "tickets.csv")
    readable = tickets.loc[tickets["text"] != "..."].copy()
    examples = pd.read_csv(RAW_DIR / "few_shot_examples.csv")
    valid_labels = {"billing", "signal", "plan_change", "cancellation"}
    outputs: dict[str, list[str]] = {}
    prompt_results: dict[str, dict[str, object]] = {}
    for name, system in _classification_system_prompts(examples).items():
        prediction, stats = run_classifier(readable, system)
        outputs[name] = prediction
        valid = sum(label in valid_labels for label in prediction)
        correct = sum(label == truth for label, truth in zip(prediction, readable["true_category"]))
        prompt_results[name] = {
            "valid_outputs": valid,
            "accuracy": correct / len(readable),
            "correct": correct,
            "rate_limits_recovered": stats["rate_limits_recovered"],
        }
    classification = readable[["ticket_id", "true_category"]].copy()
    classification["zero_shot"] = outputs["zero_shot"]
    classification["few_shot"] = outputs["few_shot"]
    classification.to_csv(OUTPUT_DIR / "ticket_classification.csv", index=False)
    errors = classification.loc[classification["few_shot"] != classification["true_category"], ["ticket_id"]].merge(
        readable[["ticket_id", "text", "true_category"]], on="ticket_id"
    )
    return {"prompt_results": prompt_results, "few_shot_errors": errors.to_dict(orient="records")}


def pydantic_demonstrations() -> dict[str, object]:
    """Show coercion and concise field/type details for two invalid TicketRecord payloads."""
    converted = TicketRecord(subscriber_id=None, category="billing", urgency="3", wants_refund=False)
    errors: dict[str, dict[str, str]] = {}
    for name, payload in {
        "urgency_9": {"subscriber_id": None, "category": "billing", "urgency": 9, "wants_refund": False},
        "category_refund": {"subscriber_id": None, "category": "refund", "urgency": 3, "wants_refund": False},
    }.items():
        try:
            TicketRecord(**payload)
        except ValidationError as error:
            detail = error.errors()[0]
            errors[name] = {"field": str(detail["loc"][0]), "error_type": str(detail["type"])}
    return {"string_urgency_converted_to": converted.urgency, "validation_errors": errors}


def extract_ticket_records() -> dict[str, object]:
    """Parse all tickets with Pydantic validation, retrying malformed replies and recording manual review."""
    tickets = pd.read_csv(RAW_DIR / "tickets.csv")
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "TICKET EXTRACTOR. Extract the ticket into the required JSON.\n{format_instructions}"),
            ("human", "{ticket}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())
    mock_llm.reset()
    reset_client_stats()
    results: list[dict[str, object]] = []
    first_failures: Counter[str] = Counter()
    for ticket in tickets.itertuples(index=False):
        messages = prompt_value_to_messages(prompt.invoke({"ticket": ticket.text}))
        record: TicketRecord | None = None
        for attempt in range(1, 4):
            reply = call_llm(messages)
            try:
                record = parser.parse(reply)
                break
            except OutputParserException as error:
                if attempt == 1:
                    try:
                        parsed_reply = json.loads(reply)
                        if parsed_reply.get("urgency") == 7:
                            first_failures["schema_urgency"] += 1
                        elif parsed_reply.get("category") not in {"billing", "signal", "plan_change", "cancellation", "other"}:
                            first_failures["schema_category"] += 1
                        else:
                            first_failures["schema_other"] += 1
                    except json.JSONDecodeError:
                        first_failures["not_valid_json"] += 1
                if attempt < 3:
                    messages.extend(
                        [
                            {"role": "assistant", "content": reply},
                            {"role": "user", "content": f"VALIDATION ERROR: {error}"},
                        ]
                    )
        if record is None:
            results.append({"ticket_id": ticket.ticket_id, "status": "manual_review", "attempts": 3, "record": None})
        else:
            status = "valid_first_attempt" if attempt == 1 else "valid_after_retry"
            results.append(
                {
                    "ticket_id": ticket.ticket_id,
                    "status": status,
                    "attempts": attempt,
                    "record": json.loads(record.model_dump_json()),
                }
            )
    output_path = OUTPUT_DIR / "ticket_extractions.jsonl"
    with output_path.open("w", encoding="utf-8") as handle:
        for item in results:
            handle.write(json.dumps(item) + "\n")
    valid_records = [item["record"] for item in results if item["record"] is not None]
    return {
        "outcome_counts": dict(Counter(item["status"] for item in results)),
        "first_attempt_failures": dict(first_failures),
        "rate_limits_recovered": CLIENT_STATS["rate_limits_recovered"],
        "wants_refund_true": sum(record["wants_refund"] for record in valid_records),
        "null_subscriber_id": sum(record["subscriber_id"] is None for record in valid_records),
    }


def keyword_baseline(question: str, policies: dict[str, str]) -> str:
    """Return the policy file with the greatest shared non-stopword keyword count."""
    question_words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    scores = {
        source: len(question_words & (set(re.findall(r"[a-z]+", text.lower())) - mock_llm.STOP))
        for source, text in policies.items()
    }
    return min(scores, key=lambda source: (-scores[source], source))


def evaluate_rag() -> dict[str, object]:
    """Evaluate chunk retrieval, grounded answers, ungrounded answers, and a smaller-chunk comparison."""
    evaluation = pd.read_csv(RAW_DIR / "policy_eval.csv")
    answerable = evaluation.loc[evaluation["expected_file"].notna()].copy()
    unanswerable = evaluation.loc[evaluation["expected_file"].isna()].copy()
    collection, chunk_counts = build_policy_collection(size=400, overlap=60)
    raw_retrieval = [retrieve(collection, question, k=3) for question in evaluation["question"]]
    top1_similarity = [items[0]["similarity"] for items in raw_retrieval]
    top1_source = [items[0]["source"] for items in raw_retrieval]
    hit_at_3 = [
        bool(expected in [item["source"] for item in items]) if pd.notna(expected) else False
        for expected, items in zip(evaluation["expected_file"], raw_retrieval)
    ]
    answerable_similarity = [similarity for similarity, expected in zip(top1_similarity, evaluation["expected_file"]) if pd.notna(expected)]
    unanswerable_similarity = [similarity for similarity, expected in zip(top1_similarity, evaluation["expected_file"]) if pd.isna(expected)]
    threshold = float((min(answerable_similarity) + max(unanswerable_similarity)) / 2)
    policies = read_policy_texts()
    baseline_correct = sum(
        keyword_baseline(question, policies) == expected
        for question, expected in zip(answerable["question"], answerable["expected_file"])
    )
    mock_llm.reset()
    reset_client_stats()
    grounded_answers: list[str] = []
    for question in evaluation["question"]:
        answer, _ = answer_question(collection, question, threshold)
        grounded_answers.append(answer)
    mock_llm.reset()
    reset_client_stats()
    ungrounded_answers = [
        call_llm(
            [
                {"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
                {"role": "user", "content": question},
            ]
        )
        for question in evaluation["question"]
    ]
    rag_eval = pd.DataFrame(
        {
            "question": evaluation["question"],
            "expected_file": evaluation["expected_file"],
            "top1_source": top1_source,
            "top1_similarity": top1_similarity,
            "hit_at_3": hit_at_3,
            "grounded_answer": grounded_answers,
            "ungrounded_answer": ungrounded_answers,
        }
    )
    rag_eval.to_csv(OUTPUT_DIR / "rag_eval.csv", index=False)
    grounded_fact_hits = sum(
        contains_expected_fact(answer, fact)
        for answer, fact in zip(answerable["question"].map(lambda q: grounded_answers[evaluation.index[evaluation["question"] == q][0]]), answerable["expected_fact"])
    )
    # Rebuild at the smaller chunk size and retain the calibrated threshold for comparison.
    small_collection, small_chunk_counts = build_policy_collection(size=200, overlap=30)
    small_fact_in_chunks = 0
    small_grounded_hits = 0
    for row in answerable.itertuples(index=False):
        results = retrieve(small_collection, row.question, k=3)
        if any(contains_expected_fact(item["text"], row.expected_fact) for item in results):
            small_fact_in_chunks += 1
        answer, _ = answer_question(small_collection, row.question, threshold)
        if contains_expected_fact(answer, row.expected_fact):
            small_grounded_hits += 1
    unanswerable_fallbacks = sum(
        answer == FALLBACK_ANSWER
        for answer, expected in zip(grounded_answers, evaluation["expected_file"])
        if pd.isna(expected)
    )
    closest_unanswerable_index = int(np.argmax(unanswerable_similarity))
    return {
        "embedding_function": "ONNXMiniLM_L6_V2",
        "chunk_counts_400_60": chunk_counts,
        "answerable_top3_hits": int(sum(hit_at_3)),
        "answerable_top1_hits": int(
            sum(source == expected for source, expected in zip(top1_source, evaluation["expected_file"]) if pd.notna(expected))
        ),
        "answerable_top1_similarity": {
            "min": float(min(answerable_similarity)), "max": float(max(answerable_similarity)), "mean": float(np.mean(answerable_similarity))
        },
        "unanswerable_top1_similarity": unanswerable_similarity,
        "keyword_baseline_top1_correct": int(baseline_correct),
        "threshold": threshold,
        "grounded_fact_hits": int(grounded_fact_hits),
        "unanswerable_fallbacks": int(unanswerable_fallbacks),
        "ungrounded_unique_answers": int(len(set(ungrounded_answers))),
        "closest_unanswerable_question": str(unanswerable.iloc[closest_unanswerable_index]["question"]),
        "chunk_counts_200_30": small_chunk_counts,
        "small_fact_in_top3": small_fact_in_chunks,
        "small_grounded_fact_hits": small_grounded_hits,
    }


def main() -> None:
    """Run every Part D task in dependency order and print an executable validation report."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    client_demo = run_client_demonstrations()
    classifier = run_classification_task()
    extraction = extract_ticket_records()
    rag = evaluate_rag()
    mock_llm.reset()
    reset_client_stats()
    briefs = generate_briefs()
    report = {
        "client_demonstrations": client_demo,
        "classifier": classifier,
        "pydantic_demonstrations": pydantic_demonstrations(),
        "extraction": extraction,
        "rag": rag,
        "retention_briefs": briefs,
    }
    report["acceptance_checks"] = {
        "client_demo": client_demo["no_authorization_status"] == 401
        and client_demo["wrong_url_status"] == 404
        and client_demo["length_finish_reason"] == "length"
        and client_demo["thirty_call_demo"] == {"post_calls": 33, "rate_limits_recovered": 3},
        "classifier": classifier["prompt_results"]["weak"]["valid_outputs"] == 0
        and classifier["prompt_results"]["zero_shot"]["correct"] == 123
        and classifier["prompt_results"]["few_shot"]["correct"] == 142,
        "extraction": extraction["outcome_counts"] == {"valid_first_attempt": 118, "valid_after_retry": 28, "manual_review": 4}
        and extraction["wants_refund_true"] == 31
        and extraction["null_subscriber_id"] == 75,
        "rag": rag["chunk_counts_400_60"] == {
            "cancellation_policy.txt": 2,
            "plan_change_policy.txt": 3,
            "recharge_and_refund_policy.txt": 3,
            "retention_offers_policy.txt": 3,
            "technical_support_policy.txt": 2,
        }
        and rag["answerable_top3_hits"] == 12
        and rag["grounded_fact_hits"] == 12
        and rag["unanswerable_fallbacks"] == 4,
        "briefs": briefs["valid_briefs"] == 15 and briefs["policy_sources"] == ["retention_offers_policy.txt"],
    }
    report["all_acceptance_checks_pass"] = all(report["acceptance_checks"].values())
    print(json.dumps(report, indent=2))
    if not report["all_acceptance_checks_pass"]:
        raise SystemExit("Part D acceptance checks failed; inspect the report above.")


if __name__ == "__main__":
    main()
