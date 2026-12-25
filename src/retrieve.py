"""Dependency-light BM25, TF-IDF cosine, and hybrid retrieval."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable


TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _index_text(chunk: dict[str, object]) -> str:
    source_id = str(chunk.get("source_id", ""))
    source_title = str(chunk.get("source_title", ""))
    section = str(chunk.get("section", ""))
    text = str(chunk.get("text", ""))
    return " ".join(
        [text, section, source_title, source_title, source_id, source_id, source_id]
    )


def load_chunks(path: Path) -> list[dict[str, object]]:
    chunks = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                chunks.append(json.loads(line))
    return chunks


class BM25Index:
    def __init__(self, chunks: list[dict[str, object]], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.term_freqs = [Counter(tokenize(_index_text(c))) for c in chunks]
        self.doc_lens = [sum(freq.values()) for freq in self.term_freqs]
        self.avgdl = sum(self.doc_lens) / max(1, len(self.doc_lens))
        self.df: Counter[str] = Counter()
        for freq in self.term_freqs:
            self.df.update(freq.keys())

    def score(self, query: str, index: int) -> float:
        freq = self.term_freqs[index]
        length = self.doc_lens[index]
        score = 0.0
        for term in tokenize(query):
            tf = freq.get(term, 0)
            if not tf:
                continue
            df = self.df.get(term, 0)
            idf = math.log(1 + (len(self.chunks) - df + 0.5) / (df + 0.5))
            denominator = tf + self.k1 * (1 - self.b + self.b * length / self.avgdl)
            score += idf * tf * (self.k1 + 1) / denominator
        return score


class EmbeddingIndex:
    """TF-IDF sparse vectors with cosine similarity."""

    def __init__(self, chunks: list[dict[str, object]]):
        self.chunks = chunks
        self.term_freqs = [Counter(tokenize(_index_text(c))) for c in chunks]
        df: Counter[str] = Counter()
        for freq in self.term_freqs:
            df.update(freq.keys())
        self.idf = {
            term: math.log((len(chunks) + 1) / (count + 1)) + 1
            for term, count in df.items()
        }
        self.norms = [self._vector_norm(freq) for freq in self.term_freqs]

    def _vector_norm(self, freq: Counter[str]) -> float:
        return math.sqrt(sum((count * self.idf.get(term, 1)) ** 2 for term, count in freq.items()))

    def score(self, query: str, index: int) -> float:
        query_freq = Counter(tokenize(query))
        query_vector = {
            term: count * self.idf.get(term, 1)
            for term, count in query_freq.items()
            if term in self.idf
        }
        query_norm = math.sqrt(sum(value * value for value in query_vector.values()))
        if not query_norm or not self.norms[index]:
            return 0.0
        dot = sum(
            count * self.idf.get(term, 1) * query_vector.get(term, 0)
            for term, count in self.term_freqs[index].items()
        )
        return dot / (query_norm * self.norms[index])


def _normalize(scores: list[float]) -> list[float]:
    high = max(scores, default=0.0)
    low = min(scores, default=0.0)
    if high == low:
        return [0.0 for _ in scores]
    return [(score - low) / (high - low) for score in scores]


class HybridRetriever:
    def __init__(self, chunks: list[dict[str, object]], bm25_weight: float = 0.5):
        self.chunks = chunks
        self.bm25 = BM25Index(chunks)
        self.embedding = EmbeddingIndex(chunks)
        self.bm25_weight = bm25_weight

    def retrieve(
        self, query: str, k: int = 5, mode: str = "hybrid"
    ) -> list[dict[str, object]]:
        if mode not in {"bm25", "embedding", "hybrid"}:
            raise ValueError(f"Unknown retrieval mode: {mode}")
        bm25_scores = [self.bm25.score(query, i) for i in range(len(self.chunks))]
        embedding_scores = [
            self.embedding.score(query, i) for i in range(len(self.chunks))
        ]
        if mode == "bm25":
            scores = bm25_scores
        elif mode == "embedding":
            scores = embedding_scores
        else:
            normalized_bm25 = _normalize(bm25_scores)
            normalized_embedding = _normalize(embedding_scores)
            scores = [
                self.bm25_weight * bm25 + (1 - self.bm25_weight) * embedding
                for bm25, embedding in zip(normalized_bm25, normalized_embedding)
            ]
        ranked = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)
        results = []
        for index in ranked[:k]:
            result = dict(self.chunks[index])
            result["score"] = scores[index]
            result["bm25_score"] = bm25_scores[index]
            result["embedding_score"] = embedding_scores[index]
            result["mode"] = mode
            results.append(result)
        return results


def load_retriever(path: Path) -> HybridRetriever:
    return HybridRetriever(load_chunks(path))