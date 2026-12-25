from pathlib import Path

from src.retrieve import HybridRetriever, load_chunks


def test_all_retrieval_modes_find_expected_source() -> None:
    chunks = load_chunks(Path("data/processed/chunks.jsonl"))
    retriever = HybridRetriever(chunks)

    for mode in ("bm25", "embedding", "hybrid"):
        hits = retriever.retrieve(
            "What is expected credit loss under IFRS 9?", k=5, mode=mode
        )
        assert hits
        assert hits[0]["source_id"] == "ifrs9_synthetic"
