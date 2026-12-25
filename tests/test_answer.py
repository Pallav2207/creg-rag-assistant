from pathlib import Path

from src.answer import answer_question
from src.retrieve import HybridRetriever, load_chunks


def test_answer_is_cited_and_refusal_is_evidence_gated() -> None:
    retriever = HybridRetriever(load_chunks(Path("data/processed/chunks.jsonl")))

    answer = answer_question(
        "How is expected credit loss defined under IFRS 9?", retriever
    )
    assert not answer.refused
    assert answer.citations
    assert answer.citations[0].source_id == "ifrs9_synthetic"

    refusal = answer_question(
        "What PD does ABN AMRO assign to its Dutch mortgage portfolio?", retriever
    )
    assert refusal.refused
    assert not refusal.citations
