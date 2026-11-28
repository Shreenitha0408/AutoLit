"""Core data structures shared across the pipeline."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class Paper:
    paper_id: str               # "arxiv:2106.09685" or "s2:<id>"
    title: str
    abstract: str
    authors: list[str]
    year: int
    url: str
    pdf_url: Optional[str] = None
    arxiv_id: Optional[str] = None
    venue: Optional[str] = None
    source: str = "arxiv"
    score: float = 0.0          # final retrieval score
    score_parts: dict = field(default_factory=dict)

    @property
    def cite_key(self) -> str:
        last = self.authors[0].split()[-1] if self.authors else "anon"
        last = re.sub(r"[^A-Za-z]", "", last).lower() or "anon"
        word = next((w for w in re.findall(r"[A-Za-z]+", self.title.lower())
                     if w not in {"a", "an", "the", "on", "of", "for", "and", "to"}), "paper")
        return f"{last}{self.year}{word}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Paper":
        return cls(**d)


@dataclass
class Claim:
    claim_id: str               # "P3.c2"
    paper_id: str
    field: str                  # problem | method | results | limitations
    text: str
    evidence: str               # verbatim quote the model says supports the claim
    grounded: bool = False      # evidence found in source text?
    match_score: float = 0.0    # fuzzy-match score of evidence vs source (0-100)
    judge_label: Optional[str] = None   # SUPPORTED | PARTIAL | UNSUPPORTED (LLM judge)
    judge_reason: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PaperSummary:
    paper: Paper
    claims: list[Claim]
    text_source: str            # "fulltext" | "abstract"
    not_stated: list[str] = field(default_factory=list)  # fields the paper does not address

    def grounded_claims(self, field_name: Optional[str] = None) -> list[Claim]:
        return [c for c in self.claims
                if c.grounded and (field_name is None or c.field == field_name)]

    def to_dict(self) -> dict:
        return {"paper": self.paper.to_dict(),
                "claims": [c.to_dict() for c in self.claims],
                "text_source": self.text_source,
                "not_stated": self.not_stated}

    @classmethod
    def from_dict(cls, d: dict) -> "PaperSummary":
        return cls(paper=Paper.from_dict(d["paper"]),
                   claims=[Claim(**c) for c in d["claims"]],
                   text_source=d["text_source"],
                   not_stated=d.get("not_stated", []))
