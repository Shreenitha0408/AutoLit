"""Structured, evidence-backed per-paper summaries."""
from __future__ import annotations

from pathlib import Path

from .fulltext import chunk_text, paper_text, select_context
from .grounding import is_grounded
from .llm import LLM
from .models import Claim, Paper, PaperSummary

FIELDS = ("problem", "method", "results", "limitations")

SYSTEM = """You extract a structured summary of ONE research paper from the excerpts provided.
Rules:
- Every claim must be supported by a VERBATIM quote copied from the excerpts (8-40 words, copied
  exactly, including numbers). Do not paraphrase inside "evidence".
- Only state what the paper itself says. No outside knowledge, no guesses, no evaluation of your own.
- "limitations" means limitations the AUTHORS state (or failure cases they report). If the excerpts
  state none, return an empty list and add "limitations" to "not_stated". Never invent limitations.
- Results must keep the paper's own numbers, datasets and baselines. Do not round or generalise.
- Write each claim as one self-contained sentence about "the paper" / "the authors"."""

USER = """Paper: {title} ({year})

Excerpts:
\"\"\"
{context}
\"\"\"

Return JSON:
{{
  "problem":     [{{"claim": "...", "evidence": "..."}}],     // 1-2 claims
  "method":      [{{"claim": "...", "evidence": "..."}}],     // 1-3 claims
  "results":     [{{"claim": "...", "evidence": "..."}}],     // 1-3 claims
  "limitations": [{{"claim": "...", "evidence": "..."}}],     // 0-2 claims
  "not_stated":  []                                           // fields the excerpts do not cover
}}"""


def summarize_paper(paper: Paper, idx: int, llm: LLM, pdf_dir: Path,
                    use_fulltext: bool = True) -> PaperSummary:
    source, mode = paper_text(paper, pdf_dir, use_fulltext)
    if mode == "fulltext":
        context = select_context(paper, chunk_text(source))
        grounding_source = paper.abstract + "\n" + source
    else:
        context = f"[Abstract] {paper.abstract}"
        grounding_source = paper.abstract

    out = llm.chat_json([
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER.format(title=paper.title, year=paper.year, context=context)},
    ], max_tokens=3000)

    claims, n = [], 0
    for f in FIELDS:
        for item in out.get(f, []) or []:
            if not isinstance(item, dict):
                continue
            text, ev = str(item.get("claim", "")).strip(), str(item.get("evidence", "")).strip()
            if not text:
                continue
            n += 1
            ok, score = is_grounded(ev, grounding_source)
            claims.append(Claim(claim_id=f"P{idx}.c{n}", paper_id=paper.paper_id, field=f,
                                text=text, evidence=ev, grounded=ok, match_score=round(score, 1)))
    not_stated = [f for f in out.get("not_stated", []) or [] if f in FIELDS]
    for f in FIELDS:  # a field with no grounded claim counts as not stated
        if f not in not_stated and not any(c.field == f and c.grounded for c in claims):
            not_stated.append(f)
    return PaperSummary(paper=paper, claims=claims, text_source=mode, not_stated=not_stated)


def source_for(summary: PaperSummary, pdf_dir: Path) -> str:
    """The text a summary was grounded against (re-derived from the cached PDF)."""
    if summary.text_source == "fulltext":
        text, mode = paper_text(summary.paper, pdf_dir, True)
        if mode == "fulltext":
            return summary.paper.abstract + "\n" + text
    return summary.paper.abstract
