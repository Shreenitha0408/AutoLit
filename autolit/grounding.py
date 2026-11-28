"""Evidence grounding: does a quoted span actually occur in the source text?

This is a cheap, deterministic, model-free check. A claim whose evidence quote cannot be
found in the paper is never allowed into the review. It catches fabricated quotes; it does
NOT prove the claim follows from the quote — that is the job of the judge (verify.py)
and of the manual spot-check.
"""
from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz

MIN_EVIDENCE_WORDS = 5
MATCH_THRESHOLD = 90.0

_TRANS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                        "–": "-", "—": "-", "−": "-", "ﬁ": "fi",
                        "ﬂ": "fl", " ": " "})


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_TRANS).lower()
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)       # PDF line-break hyphenation
    text = re.sub(r"[^a-z0-9%.,;:()+\-=<>/' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def match_score(evidence: str, source: str) -> float:
    """0-100: how well the evidence quote matches some span of the source."""
    ev, src = normalize(evidence), normalize(source)
    if not ev:
        return 0.0
    if ev in src:
        return 100.0
    # Also try without spaces: PDF extraction often drops or adds spaces.
    if ev.replace(" ", "") in src.replace(" ", ""):
        return 99.0
    return float(fuzz.partial_ratio(ev, src))


def is_grounded(evidence: str, source: str, threshold: float = MATCH_THRESHOLD) -> tuple[bool, float]:
    """A quote may join passages with '...'; then every segment must match on its own
    (segments shorter than MIN_EVIDENCE_WORDS words count as a failed match)."""
    segments = [seg.strip() for seg in re.split(r"\[\.\.\.\]|\.\.\.|\u2026", evidence) if seg.strip()]
    if not segments or len(evidence.split()) < MIN_EVIDENCE_WORDS:
        return False, 0.0
    scores = [match_score(seg, source) if len(seg.split()) >= MIN_EVIDENCE_WORDS else 0.0
              for seg in segments]
    s = min(scores)
    return s >= threshold, s
