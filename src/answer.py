"""Evidence-gated answer generation with a provider interface."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from src.retrieve import HybridRetriever, load_retriever, tokenize


REFUSAL = (
    "Insufficient evidence: the supplied documents do not contain enough "
    "information to answer this question."
)


@dataclass
class Citation:
    source_id: str
    source_title: str
    section: str
    chunk_id: str


@dataclass
class Answer:
    answer: str
    citations: list[Citation]
    refused: bool
    evidence_score: float
    evidence_coverage: float


class AnswerProvider(Protocol):
    def generate(self, question: str, evidence: list[dict[str, object]]) -> str:
        ...


class ExtractiveProvider:
    def generate(self, question: str, evidence: list[dict[str, object]]) -> str:
        query_terms = set(tokenize(question))
        best_sentence = ""
        best_overlap = -1
        for passage in evidence:
            for sentence in re.split(r"(?<=[.!?])\s+", str(passage["text"])):
                overlap = len(query_terms.intersection(tokenize(sentence)))
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_sentence = sentence
        return best_sentence or str(evidence[0]["text"])


class HostedLLMProvider:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = (
            base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for the hosted provider")

    def generate(self, question: str, evidence: list[dict[str, object]]) -> str:
        context = "\n\n".join(
            f"[{p['source_id']}:{p['section']}] {p['text']}" for p in evidence
        )
        prompt = (
            "Answer only from the supplied evidence. Cite source IDs inline. "
            "If the evidence is insufficient, say 'Insufficient evidence'.\n\n"
            f"Evidence:\n{context}\n\nQuestion: {question}"
        )
        body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.load(response)
        return payload["choices"][0]["message"]["content"]


def build_provider() -> AnswerProvider:
    if os.getenv("LLM_PROVIDER", "extractive").lower() == "hosted":
        return HostedLLMProvider()
    return ExtractiveProvider()


def _coverage(question: str, evidence: dict[str, object]) -> float:
    stop_words = {
        "a",
        "an",
        "are",
        "does",
        "for",
        "how",
        "in",
        "is",
        "of",
        "the",
        "to",
        "under",
        "what",
        "when",
        "which",
        "why",
    }
    query_terms = {
        term
        for term in tokenize(question)
        if term not in stop_words
    }
    passage_terms = set(
        tokenize(
            " ".join(
                str(evidence.get(field, ""))
                for field in ("text", "source_title", "section")
            )
        )
    )
    if not query_terms:
        return 0.0
    return len(query_terms.intersection(passage_terms)) / len(query_terms)


def answer_question(
    question: str,
    retriever: HybridRetriever,
    provider: AnswerProvider | None = None,
    k: int = 5,
    min_score: float = 0.15,
    min_coverage: float = 0.35,
) -> Answer:
    evidence = retriever.retrieve(question, k=k, mode="hybrid")
    top = (
        max(
            evidence,
            key=lambda passage: (
                _coverage(question, passage),
                float(passage["score"]),
            ),
        )
        if evidence
        else None
    )
    coverage = _coverage(question, top) if top else 0.0
    score = float(top["score"]) if top else 0.0
    if not top or score < min_score or coverage < min_coverage:
        return Answer(REFUSAL, [], True, score, coverage)

    selected_provider = provider or build_provider()
    evidence = [top] + [passage for passage in evidence if passage is not top]
    answer_text = selected_provider.generate(question, evidence[:3])
    citations = [
        Citation(
            source_id=str(passage["source_id"]),
            source_title=str(passage["source_title"]),
            section=str(passage["section"]),
            chunk_id=str(passage["chunk_id"]),
        )
        for passage in evidence[:1]
    ]
    return Answer(answer_text, citations, False, score, coverage)


def answer_from_path(
    question: str,
    chunks_path: Path = Path("data/processed/chunks.jsonl"),
) -> Answer:
    return answer_question(question, load_retriever(chunks_path))