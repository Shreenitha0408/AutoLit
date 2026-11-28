"""End-to-end run: retrieve -> summarise -> verify claims -> compose -> verify review -> render."""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

from .compose import compose_review
from .llm import LLM
from .models import PaperSummary
from .render import to_bibtex, to_markdown
from .retrieval import RetrievalConfig, retrieve
from .summarize import source_for, summarize_paper
from .verify import judge_paper_claims, verify_review


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


def run(topic: str, out_dir: Path | None = None, n_papers: int = 12,
        cfg: RetrievalConfig | None = None, fulltext: bool = True,
        organization: str = "theme", judge: bool = True) -> Path:
    t0 = time.time()
    out_dir = out_dir or Path("runs") / slugify(topic)
    out_dir.mkdir(parents=True, exist_ok=True)
    gen, jdg, ret = LLM(), (LLM.judge() if judge else None), LLM.retrieval()
    cfg = cfg or RetrievalConfig()

    print(f"[1/5] Retrieving papers for: {topic}")
    ranked, info = retrieve(topic, ret, cfg)
    papers = ranked[:n_papers]
    (out_dir / "papers.json").write_text(json.dumps(
        {"topic": topic, "info": info, "papers": [p.to_dict() for p in ranked[:cfg.top_k]]}, indent=2), encoding="utf-8")
    for i, p in enumerate(papers, 1):
        print(f"   {i:2d}. ({p.year}) {p.title[:90]}  [score {p.score:.2f}]")

    print(f"[2/5] Summarising {len(papers)} papers ({'full text' if fulltext else 'abstracts'})")
    pdf_dir = Path(".cache/pdfs")
    summaries: list[PaperSummary] = []
    for i, p in enumerate(papers, 1):
        s = summarize_paper(p, i, gen, pdf_dir, use_fulltext=fulltext)
        g = len(s.grounded_claims())
        print(f"   P{i}: {g}/{len(s.claims)} claims grounded ({s.text_source})")
        summaries.append(s)

    if jdg:
        print("[3/5] Judging each grounded claim against the paper text")
        for s in summaries:
            judge_paper_claims(s.grounded_claims(), source_for(s, pdf_dir), s.paper.title, jdg)
    (out_dir / "summaries.json").write_text(json.dumps([s.to_dict() for s in summaries], indent=2), encoding="utf-8")

    print(f"[4/5] Composing review (organised by {organization})")
    review = compose_review(topic, summaries, gen, organization)

    checks = []
    if jdg:
        print("[5/5] Checking every review sentence against its cited claims")
        checks = verify_review(review, jdg)
    (out_dir / "review.md").write_text(to_markdown(review, checks, info), encoding="utf-8")
    (out_dir / "references.bib").write_text(to_bibtex(review), encoding="utf-8")

    all_claims = [c for s in summaries for c in s.claims]
    grounded = [c for c in all_claims if c.grounded]
    stats = {
        "topic": topic, "n_papers": len(papers), "pool_size": info["pool_size"],
        "fulltext_papers": sum(s.text_source == "fulltext" for s in summaries),
        "claims_total": len(all_claims), "claims_grounded": len(grounded),
        "grounding_rate": round(len(grounded) / max(1, len(all_claims)), 3),
        "claim_judge_labels": dict(Counter(c.judge_label for c in grounded if c.judge_label)),
        "review_sentences": len(review.sentences()),
        "sentences_dropped_by_validator": len(review.dropped),
        "sentence_judge_labels": dict(Counter(c["label"] for c in checks)),
        "llm_calls": gen.calls + ret.calls + (jdg.calls if jdg else 0),
        "llm_tokens": {"retrieval": ret.tokens, "generator": gen.tokens,
                       "judge": jdg.tokens if jdg else 0},
        "seconds": round(time.time() - t0, 1),
        "models": {"retrieval": ret.model, "generator": gen.model,
                   "judge": jdg.model if jdg else None},
    }
    (out_dir / "checks.json").write_text(json.dumps(
        {"sentences": checks, "dropped": review.dropped}, indent=2), encoding="utf-8")
    (out_dir / "run.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"Review written to {out_dir / 'review.md'}")
    return out_dir
