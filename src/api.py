from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from src.answer import answer_question
from src.retrieve import load_retriever


class AnswerRequest(BaseModel):
    question: str


class CitationResponse(BaseModel):
    source_id: str
    source_title: str
    section: str
    chunk_id: str


class AnswerResponse(BaseModel):
    answer: str
    citations: list[CitationResponse]
    refused: bool
    evidence_score: float
    evidence_coverage: float


app = FastAPI(title="creg-rag-assistant", version="0.1.0")


@lru_cache
def get_retriever():
    chunks_path = Path("data/processed/chunks.jsonl")
    return load_retriever(chunks_path)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/answer", response_model=AnswerResponse)
def answer(request: AnswerRequest) -> AnswerResponse:
    result = answer_question(request.question, get_retriever())
    return AnswerResponse(
        answer=result.answer,
        citations=[
            CitationResponse(
                source_id=c.source_id,
                source_title=c.source_title,
                section=c.section,
                chunk_id=c.chunk_id,
            )
            for c in result.citations
        ],
        refused=result.refused,
        evidence_score=result.evidence_score,
        evidence_coverage=result.evidence_coverage,
    )
