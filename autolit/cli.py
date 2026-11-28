"""Command-line interface.

  autolit review "efficient fine-tuning methods for large language models" --papers 12
  autolit search "..."                      # retrieval only, prints the ranked list
  autolit eval-retrieval gold/*.json        # P/R/nDCG vs gold sets, with ablations
  autolit rater runs/<slug> --n 40          # blinded human spot-check page
  autolit faithfulness runs/<slug> [--labels labels.csv]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .retrieval import RetrievalConfig


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env reader (KEY=VALUE lines); real environment variables take precedence."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():   # utf-8-sig: Notepad BOM
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if v.strip():
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main(argv=None):
    # Windows consoles and redirected output default to cp1252; paper titles contain
    # Greek letters, maths symbols and accents. Never crash on printing them.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    load_dotenv()
    ap = argparse.ArgumentParser(prog="autolit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("review", help="full pipeline: retrieve, summarise, compose, verify")
    r.add_argument("topic")
    r.add_argument("--papers", type=int, default=12)
    r.add_argument("--out", type=Path)
    r.add_argument("--abstract-only", action="store_true", help="skip PDF download/parsing")
    r.add_argument("--chronological", action="store_true", help="organise by time, not theme")
    r.add_argument("--no-judge", action="store_true", help="skip second-model verification")
    r.add_argument("--semantic-scholar", action="store_true", help="also search Semantic Scholar")
    r.add_argument("--recency", type=float, default=0.0,
                   help="weight of a recency prior, e.g. 0.1 for a 'recent advances' review")

    s = sub.add_parser("search", help="retrieval only")
    s.add_argument("topic")
    s.add_argument("--k", type=int, default=20)
    s.add_argument("--no-llm", action="store_true", help="no query expansion or LLM rerank")
    s.add_argument("--semantic-scholar", action="store_true")

    e = sub.add_parser("eval-retrieval", help="evaluate retrieval against gold sets")
    e.add_argument("gold", nargs="+", type=Path)
    e.add_argument("--out", type=Path, default=Path("results/retrieval"))

    rt = sub.add_parser("rater", help="build the blinded spot-check page for a run")
    rt.add_argument("run_dir", type=Path)
    rt.add_argument("--n", type=int, default=40)
    rt.add_argument("--seed", type=int, default=0)

    f = sub.add_parser("faithfulness", help="faithfulness report for a run")
    f.add_argument("run_dir", type=Path)
    f.add_argument("--labels", type=Path)

    a = ap.parse_args(argv)

    if a.cmd == "review":
        from .pipeline import run
        cfg = RetrievalConfig(w_recency=a.recency,
                              sources=("arxiv", "semantic_scholar") if a.semantic_scholar else ("arxiv",))
        run(a.topic, a.out, a.papers, cfg, fulltext=not a.abstract_only,
            organization="time" if a.chronological else "theme", judge=not a.no_judge)

    elif a.cmd == "search":
        from .llm import LLM
        from .retrieval import retrieve
        cfg = RetrievalConfig(top_k=a.k, expand_queries=not a.no_llm, llm_rerank=not a.no_llm,
                              sources=("arxiv", "semantic_scholar") if a.semantic_scholar else ("arxiv",))
        ranked, _ = retrieve(a.topic, None if a.no_llm else LLM.retrieval(), cfg)
        for i, p in enumerate(ranked[:a.k], 1):
            parts = " ".join(f"{k}={v:.2f}" for k, v in p.score_parts.items() if isinstance(v, float))
            print(f"{i:2d}. ({p.year}) {p.title}\n    {p.url}  score={p.score:.3f}  {parts}")

    elif a.cmd == "eval-retrieval":
        from .evaluation.retrieval_eval import evaluate_topic, format_table
        from .llm import LLM
        llm = LLM.retrieval()
        a.out.mkdir(parents=True, exist_ok=True)
        results = []
        for g in a.gold:
            print(f"Evaluating {g} ...")
            results.append(evaluate_topic(g, llm))
        (a.out / "retrieval_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        table = format_table(results)
        (a.out / "retrieval_results.md").write_text(
            f"Retrieval model: `{llm.model}` · LLM calls: {llm.calls} · tokens: {llm.tokens}\n\n" + table, encoding="utf-8")
        print(table)

    elif a.cmd == "rater":
        from .evaluation.faithfulness import build_rater
        print(f"Wrote {build_rater(a.run_dir, a.n, a.seed)}")

    elif a.cmd == "faithfulness":
        from .evaluation.faithfulness import report
        rep = report(a.run_dir, a.labels)
        (a.run_dir / "faithfulness.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
