"""Compose a cited literature review from grounded claims only.

The writer model sees *only* claims that passed the grounding check, each with an ID such as
[P3.c2]. It must end every sentence with the IDs it relies on. A deterministic validator then
drops any sentence without a valid ID, and maps IDs to numbered references. The sentence ->
claim mapping is kept so each sentence can be audited (verify.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .llm import LLM
from .models import Claim, PaperSummary

TAG_RE = re.compile(r"\[(P\d+\.c\d+(?:\s*[,;]\s*P\d+\.c\d+)*)\]")


@dataclass
class Sentence:
    text: str                     # with numeric citations, e.g. "... [3, 5]."
    claim_ids: list[str]
    theme: str


@dataclass
class Review:
    topic: str
    themes: list[dict]            # [{"name", "paper_ids", "paragraphs": [[Sentence,...], ...]}]
    references: list[PaperSummary]
    dropped: list[dict] = field(default_factory=list)   # sentences removed by the validator
    organization: str = "theme"

    def sentences(self) -> list[Sentence]:
        return [s for t in self.themes for para in t["paragraphs"] for s in para]


def author_short(authors: list[str]) -> str:
    if not authors:
        return "Anon."
    last = authors[0].split()[-1]
    return f"{last} et al." if len(authors) > 2 else (
        last if len(authors) == 1 else f"{last} and {authors[1].split()[-1]}")


# ---------------------------------------------------------------- organisation

THEME_PROMPT = """You are organising a literature review on: "{topic}".
Group these papers into {k_min}-{k_max} coherent themes (by the kind of approach or question,
not by year). Every paper goes in exactly one theme. Theme names: 2-6 words.

{listing}

Return JSON: {{"themes": [{{"name": "...", "papers": [<paper numbers>]}}]}}"""


def group_by_theme(topic: str, summaries: list[PaperSummary], llm: LLM) -> list[dict]:
    listing = []
    for i, s in enumerate(summaries, 1):
        m = s.grounded_claims("method") or s.grounded_claims()
        hint = m[0].text if m else s.paper.abstract[:200]
        listing.append(f"[{i}] {s.paper.title} ({s.paper.year}) — {hint}")
    k_max = max(2, min(5, len(summaries) // 3))
    out = llm.chat_json([{"role": "user", "content": THEME_PROMPT.format(
        topic=topic, listing="\n".join(listing), k_min=min(2, k_max), k_max=k_max)}],
        max_tokens=1500)
    seen, themes = set(), []
    for t in out.get("themes", []):
        ids = [int(i) for i in t.get("papers", []) if str(i).isdigit()
               and 1 <= int(i) <= len(summaries) and int(i) not in seen]
        seen.update(ids)
        if ids:
            themes.append({"name": str(t.get("name", "Theme")).strip(), "idx": ids})
    missing = [i for i in range(1, len(summaries) + 1) if i not in seen]
    if missing:
        themes.append({"name": "Other related work", "idx": missing})
    return themes


def group_by_time(summaries: list[PaperSummary]) -> list[dict]:
    years = sorted({s.paper.year for s in summaries})
    if len(years) <= 3:
        buckets = [[y] for y in years]
    else:
        cut = [years[len(years) * k // 3] for k in range(1, 3)]
        buckets = [[y for y in years if y < cut[0]],
                   [y for y in years if cut[0] <= y < cut[1]],
                   [y for y in years if y >= cut[1]]]
    themes = []
    for b in buckets:
        if not b:
            continue
        idx = [i for i, s in enumerate(summaries, 1) if s.paper.year in b]
        name = f"{b[0]}" if b[0] == b[-1] else f"{b[0]}–{b[-1]}"
        themes.append({"name": name, "idx": idx})
    return themes


# ---------------------------------------------------------------- writing

WRITE_SYSTEM = """You write one section of an academic literature review.
Hard rules:
1. Use ONLY the claims provided. Add no facts, numbers, comparisons or judgements that the claims
   do not state. Do not use outside knowledge.
2. End EVERY sentence with the ID(s) of the claim(s) it relies on, e.g. "... [P2.c1]." or
   "... [P1.c3, P4.c2]." A sentence that combines two papers must cite claims from both.
3. You may compare or contrast papers only when the claims themselves support the comparison.
   If papers used different benchmarks, say so rather than ranking them.
4. Refer to papers by author and year as given (e.g. "Hu et al. (2021)"). Formal academic tone.
5. Write 1-3 paragraphs separated by a blank line. No headings, no bullet points."""

WRITE_USER = """Review topic: "{topic}"
Section theme: "{theme}"

Claims you may use:
{claims}

Write the section."""


def _claims_block(summaries: list[PaperSummary], idx: list[int],
                  fields=("problem", "method", "results", "limitations")) -> str:
    lines = []
    for i in idx:
        s = summaries[i - 1]
        who = f"{author_short(s.paper.authors)} ({s.paper.year})"
        for c in s.grounded_claims():
            if c.field in fields:
                lines.append(f"[{c.claim_id}] {who}, {c.field}: {c.text}")
    return "\n".join(lines)


_ABBREV = re.compile(r"\b(et al|e\.g|i\.e|cf|vs|Fig|Figs|Eq|Sec|Tab|approx|resp)\.", re.I)


def split_sentences(paragraph: str) -> list[str]:
    """Split on sentence-final punctuation followed by a capital, ignoring 'et al.', 'e.g.', etc."""
    protected = _ABBREV.sub(lambda m: m.group(0)[:-1] + "\x00", paragraph.strip())
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", protected)
    return [p.replace("\x00", ".").strip() for p in parts if p.strip()]


def validate_paragraph(paragraph: str, valid_ids: set[str], theme: str,
                       dropped: list[dict]) -> list[tuple[str, list[str]]]:
    """Keep only sentences that cite at least one valid claim ID. Returns (raw_text, ids)."""
    kept = []
    for sent in split_sentences(paragraph):
        ids = [i.strip() for grp in TAG_RE.findall(sent) for i in re.split(r"[,;]", grp)]
        good = [i for i in ids if i in valid_ids]
        bad = [i for i in ids if i not in valid_ids]
        if not good:
            dropped.append({"theme": theme, "sentence": sent,
                            "reason": "no citation" if not ids else f"unknown ids {bad}"})
            continue
        kept.append((sent, good))
    return kept


def render_citations(sent: str, ids: list[str], claim_to_ref: dict[str, int]) -> str:
    refs = sorted({claim_to_ref[i] for i in ids})
    body = TAG_RE.sub("", sent)
    body = re.sub(r"\s+([.,;:!?])", r"\1", body).strip()
    body = re.sub(r"\s{2,}", " ", body)
    cite = "[" + ", ".join(map(str, refs)) + "]"
    if body and body[-1] in ".!?":
        return f"{body[:-1]} {cite}{body[-1]}"
    return f"{body} {cite}."


def compose_review(topic: str, summaries: list[PaperSummary], llm: LLM,
                   organization: str = "theme") -> Review:
    summaries = [s for s in summaries if s.grounded_claims()]
    claim_to_ref = {c.claim_id: i for i, s in enumerate(summaries, 1) for c in s.grounded_claims()}
    # claim ids were assigned with the *retrieval* index; keep them stable
    groups = (group_by_theme(topic, summaries, llm) if organization == "theme"
              else group_by_time(summaries))
    dropped: list[dict] = []
    themes = []
    for g in groups:
        block = _claims_block(summaries, g["idx"])
        if not block:
            continue
        valid = set(re.findall(r"\[(P\d+\.c\d+)\]", block))
        text = llm.chat([{"role": "system", "content": WRITE_SYSTEM},
                         {"role": "user", "content": WRITE_USER.format(
                             topic=topic, theme=g["name"], claims=block)}],
                        max_tokens=3000)
        paragraphs = []
        for para in re.split(r"\n\s*\n", text.strip()):
            kept = validate_paragraph(para, valid, g["name"], dropped)
            if kept:
                paragraphs.append([Sentence(render_citations(s, ids, claim_to_ref), ids, g["name"])
                                   for s, ids in kept])
        themes.append({"name": g["name"],
                       "paper_ids": [summaries[i - 1].paper.paper_id for i in g["idx"]],
                       "paragraphs": paragraphs})

    # Cross-cutting section built only from author-stated limitations.
    lim_idx = [i for i, s in enumerate(summaries, 1) if s.grounded_claims("limitations")]
    if len(lim_idx) >= 2:
        block = _claims_block(summaries, lim_idx, fields=("limitations",))
        valid = set(re.findall(r"\[(P\d+\.c\d+)\]", block))
        name = "Limitations reported by the authors"
        text = llm.chat([{"role": "system", "content": WRITE_SYSTEM},
                         {"role": "user", "content": WRITE_USER.format(
                             topic=topic, theme=name, claims=block)}], max_tokens=2500)
        paragraphs = []
        for para in re.split(r"\n\s*\n", text.strip()):
            kept = validate_paragraph(para, valid, name, dropped)
            if kept:
                paragraphs.append([Sentence(render_citations(s, ids, claim_to_ref), ids, name)
                                   for s, ids in kept])
        themes.append({"name": name, "paper_ids": [summaries[i - 1].paper.paper_id for i in lim_idx],
                       "paragraphs": paragraphs})
    return Review(topic=topic, themes=themes, references=summaries, dropped=dropped,
                  organization=organization)
