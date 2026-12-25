"""Ingest markdown documents into source-attributed chunks."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Iterable


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def chunk_document(path: Path) -> list[dict[str, object]]:
    """Chunk one markdown document by heading and paragraph."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    title = next(
        (line.lstrip("#").strip() for line in lines if line.startswith("# ")),
        path.stem.replace("-", " ").title(),
    )
    source_id = path.stem
    section = title
    paragraphs: list[tuple[str, str]] = []
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            paragraphs.append((section, " ".join(buffer).strip()))
            buffer.clear()

    for line in lines:
        heading = re.match(r"^(#{1,3})\s+(.*)$", line)
        if heading:
            flush()
            section = heading.group(2).strip()
        elif line.strip():
            buffer.append(line.strip())
        else:
            flush()
    flush()

    chunks: list[dict[str, object]] = []
    for index, (chunk_section, chunk_text) in enumerate(paragraphs):
        chunk_id = hashlib.sha256(
            f"{source_id}:{chunk_section}:{chunk_text}".encode("utf-8")
        ).hexdigest()[:16]
        chunks.append(
            {
                "chunk_id": chunk_id,
                "source_id": source_id,
                "source_title": title,
                "source_type": "synthetic",
                "source_url": f"synthetic://{source_id}",
                "source_version": "1.0",
                "section": chunk_section,
                "chunk_index": index,
                "text": chunk_text,
            }
        )
    return chunks


def ingest_directory(raw_dir: Path) -> list[dict[str, object]]:
    """Ingest all markdown documents in a directory."""
    chunks: list[dict[str, object]] = []
    for path in sorted(raw_dir.glob("*.md")):
        chunks.extend(chunk_document(path))
    return chunks


def write_chunks(chunks: Iterable[dict[str, object]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for chunk in chunks:
            stream.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output", type=Path, default=Path("data/processed/chunks.jsonl")
    )
    args = parser.parse_args()
    chunks = ingest_directory(args.raw_dir)
    write_chunks(chunks, args.output)
    print(f"Wrote {len(chunks)} chunks to {args.output}")


if __name__ == "__main__":
    main()