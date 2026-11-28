"""Second-model verification, at two levels.

1. Claim level  — is each per-paper claim supported by the paper text around its evidence?
2. Review level — is each review sentence supported by the claims it cites?

The judge is a different model family from the writer, to reduce self-preference bias.
Judge labels are an automatic *estimate*; the reportable faithfulness number comes from the
blinded human spot-check (evaluation/faithfulness.py), which also measures judge-human agreement.
"""
from __future__ import annotations

from rapidfuzz import fuzz

from .compose import Review
from .grounding import normalize
from .llm import LLM
from .models import Claim, PaperSummary

LABELS = ("SUPPORTED", "PARTIAL", "UNSUPPORTED")

CLAIM_PROMPT = """You check whether a summary claim about a research paper is faithful to the paper.

Paper excerpt:
\"\"\"
{window}
\"\"\"

Claim: "{claim}"

Labels:
SUPPORTED   - everything in the claim is stated in or directly implied by the excerpt.
PARTIAL     - the gist is right but some detail (number, scope, condition, attribution) is
              missing from, overstated relative to, or different from the excerpt.
UNSUPPORTED - the excerpt does not say this, or contradicts it.

Return JSON: {{"label": "SUPPORTED|PARTIAL|UNSUPPORTED", "reason": "<one sentence>"}}"""

SENTENCE_PROMPT = """You check sentences from a literature review against the claims they cite.
A sentence is SUPPORTED only if every factual element (including comparisons, numbers and
attributions to specific papers) is backed by its cited claims. PARTIAL if mostly backed but
something is added, overstated or mis-attributed. UNSUPPORTED otherwise.

{items}

Return JSON: {{"results": [{{"id": <number>, "label": "SUPPORTED|PARTIAL|UNSUPPORTED", "reason": "..."}}]}}"""


def evidence_window(evidence: str, source: str, radius: int = 1200) -> str:
    """Return the part of `source` around the best match for `evidence`."""
    src = normalize(source)
    ev = normalize(evidence)
    if not ev:
        return src[: 2 * radius]
    pos = src.find(ev)
    if pos == -1:
        al = fuzz.partial_ratio_alignment(ev, src)
        pos = al.dest_start if al else 0
    lo = max(0, pos - radius)
    return src[lo: pos + len(ev) + radius]


def _label(x) -> str:
    x = str(x).upper().strip()
    return x if x in LABELS else "UNSUPPORTED"


def judge_claim(claim: Claim, source: str, judge: LLM) -> None:
    window = evidence_window(claim.evidence, source)
    out = judge.chat_json([{"role": "user", "content": CLAIM_PROMPT.format(
        window=window, claim=claim.text)}], max_tokens=1200)
    claim.judge_label = _label(out.get("label"))
    claim.judge_reason = str(out.get("reason", ""))[:400]


def verify_review(review: Review, judge: LLM, batch: int = 6) -> list[dict]:
    claims = {c.claim_id: c for s in review.references for c in s.claims}
    sents = review.sentences()
    results = []
    for i in range(0, len(sents), batch):
        group = sents[i:i + batch]
        items = []
        for j, s in enumerate(group):
            cited = "\n".join(f"    - {claims[c].text}" for c in s.claim_ids if c in claims)
            items.append(f"[{j}] Sentence: {s.text}\n    Cited claims:\n{cited}")
        out = judge.chat_json([{"role": "user", "content": SENTENCE_PROMPT.format(
            items="\n\n".join(items))}], max_tokens=2500)
        got = {int(r.get("id", -1)): r for r in out.get("results", []) if isinstance(r, dict)}
        for j, s in enumerate(group):
            r = got.get(j, {})
            results.append({"sentence": s.text, "theme": s.theme, "claim_ids": s.claim_ids,
                            "label": _label(r.get("label")),
                            "reason": str(r.get("reason", "judge returned no verdict"))[:400]})
    return results
