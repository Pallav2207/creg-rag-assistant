from pathlib import Path

from src.evaluate import evaluate, load_questions
from src.retrieve import HybridRetriever, load_chunks


def test_evaluation_set_has_25_questions_and_runs() -> None:
    questions = load_questions(Path("eval/questions.yaml"))
    metrics = evaluate(
        questions,
        HybridRetriever(load_chunks(Path("data/processed/chunks.jsonl"))),
    )

    assert len(questions) == 25
    assert metrics["questions"] == 25
    assert set(metrics["retrieval"]) == {"bm25", "embedding", "hybrid"}
