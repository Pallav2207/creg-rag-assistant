"""Evaluate retrieval and grounded-answer behavior."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from src.answer import answer_question
from src.retrieve import HybridRetriever, load_chunks


def load_questions(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _reciprocal_rank(ranked_sources: list[str], expected: list[str]) -> float:
    for index, source in enumerate(ranked_sources, start=1):
        if source in expected:
            return 1 / index
    return 0.0


def evaluate(
    questions: list[dict[str, Any]],
    retriever: HybridRetriever,
    k: int = 5,
) -> dict[str, Any]:
    retrieval: dict[str, dict[str, float]] = {}
    answer_metrics: dict[str, float] = {
        "citation_correctness": 0.0,
        "unsupported_answer_rate": 0.0,
        "refusal_accuracy": 0.0,
    }
    answerable_count = 0
    refusal_count = 0
    by_mode: dict[str, list[dict[str, float]]] = {
        "bm25": [],
        "embedding": [],
        "hybrid": [],
    }

    for item in questions:
        expected = item.get("expected_sources", [])
        expected_refusal = item.get("expected_refusal", False)
        for mode in by_mode:
            hits = retriever.retrieve(item["question"], k=k, mode=mode)
            ranked_sources = [str(hit["source_id"]) for hit in hits]
            by_mode[mode].append(
                {
                    "recall": float(
                        bool(expected) and any(s in expected for s in ranked_sources)
                    ),
                    "mrr": _reciprocal_rank(ranked_sources, expected),
                }
            )

        result = answer_question(item["question"], retriever)
        valid_citations = [
            citation.source_id in expected for citation in result.citations
        ]
        if expected_refusal:
            refusal_count += 1
            answer_metrics["refusal_accuracy"] += float(result.refused)
        else:
            answerable_count += 1
            answer_metrics["citation_correctness"] += float(
                bool(valid_citations) and all(valid_citations)
            )
            answer_metrics["unsupported_answer_rate"] += float(
                not result.refused and not valid_citations
            )

    count = max(1, len(questions))
    for mode, rows in by_mode.items():
        retrieval[mode] = {
            "recall_at_k": sum(row["recall"] for row in rows) / count,
            "mrr_at_k": sum(row["mrr"] for row in rows) / count,
        }
    answer_metrics["citation_correctness"] /= max(1, answerable_count)
    answer_metrics["unsupported_answer_rate"] /= max(1, answerable_count)
    answer_metrics["refusal_accuracy"] /= max(1, refusal_count)

    return {
        "questions": len(questions),
        "k": k,
        "retrieval": retrieval,
        "answers": answer_metrics,
    }


def log_run(metrics: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp": datetime.now(timezone.utc).isoformat(), **metrics}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.yaml"))
    parser.add_argument("--chunks", type=Path, default=Path("data/processed/chunks.jsonl"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    metrics = evaluate(
        load_questions(args.questions),
        HybridRetriever(load_chunks(args.chunks)),
        args.k,
    )
    if args.log:
        log_run(metrics, args.log)
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()