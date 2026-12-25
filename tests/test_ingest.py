from pathlib import Path

from src.ingest import chunk_document


def test_chunk_has_source_metadata(tmp_path: Path) -> None:
    document = tmp_path / "policy.md"
    document.write_text(
        "# Example policy\n\n## Rule\nA synthetic rule explains the outcome.",
        encoding="utf-8",
    )

    chunks = chunk_document(document)

    assert chunks
    assert chunks[0]["source_id"] == "policy"
    assert chunks[0]["source_type"] == "synthetic"
    assert chunks[0]["section"] == "Rule"
    assert chunks[0]["chunk_id"]
