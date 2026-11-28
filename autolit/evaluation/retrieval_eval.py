"""Retrieval evaluation against hand-curated gold sets, with ablations.

Gold files live in gold/*.json:
  {"topic": "...", "relevant": [{"arxiv_id": "2106.09685", "title": "..."}, ...]}

Systems compared (each of A-E adds one component; F and G vary the final system E):
  A  arxiv_native              raw topic -> arXiv's own relevance ranking (top 100)
  B  +pool+hybrid_rerank       raw topic, pool = relevance + title-only + earliest papers,
                               reranked by dense + BM25 + influence prior
  C  +query_expansion          LLM-generated generic queries (no named methods) enlarge the pool
  D  +llm_rerank               C, then the LLM rates the top 50
  E  +named_methods (final)    expansion may also name specific methods/benchmarks
  F  final + recency 0.1       E with a recency prior
  G  final - influence prior   E without the citation / in-pool-mention prior
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from ..llm import LLM
from ..retrieval import RetrievalConfig, candidate_pool, expand_queries, hybrid_scores, llm_rerank
from ..sources import arxiv
from .metrics import average_precision, ndcg_at_k, precision_at_k, recall_at_k

KS = (10, 20)


def load_gold(path: Path) -> tuple[str, set[str]]:
    g = json.loads(Path(path).read_text(encoding="utf-8"))
    return g["topic"], {f"arxiv:{r['arxiv_id']}" for r in g["relevant"]}


def _metrics(ranked_ids: list[str], gold: set[str], pool_ids: set[str]) -> dict:
    m = {"pool_size": len(pool_ids), "pool_recall": round(len(gold & pool_ids) / len(gold), 3),
         "MAP@20": round(average_precision(ranked_ids, gold, 20), 3)}
    for k in KS:
        m[f"P@{k}"] = round(precision_at_k(ranked_ids, gold, k), 3)
        m[f"R@{k}"] = round(recall_at_k(ranked_ids, gold, k), 3)
        m[f"nDCG@{k}"] = round(ndcg_at_k(ranked_ids, gold, k), 3)
    return m


def evaluate_topic(gold_path: Path, llm: LLM, base: RetrievalConfig | None = None) -> dict:
    topic, gold = load_gold(gold_path)
    base = base or RetrievalConfig()
    results, rankings = {}, {}

    def record(key, label, ranked, pool):
        ids = [p.paper_id for p in ranked]
        results[label] = _metrics(ids, gold, {p.paper_id for p in pool})
        rankings[key] = ids

    # A: arXiv's own relevance ranking for the raw topic.
    native = arxiv.search(topic, max_results=base.per_query)
    record("A", "A arxiv_native", native, native)

    # B: raw-topic pool (relevance + title + earliest), reranked by dense + BM25 + recency.
    pool_b = candidate_pool([topic], base)
    record("B", "B +pool+hybrid_rerank", hybrid_scores(topic, pool_b, base), pool_b)

    # C: + generic query expansion (no named methods).
    generic = expand_queries(topic, llm, base.n_expansions, 0)
    q_c = [topic] + generic
    pool_c = candidate_pool(q_c, base)
    rc = hybrid_scores(topic, pool_c, base)
    record("C", "C +query_expansion", rc, pool_c)

    # D: + LLM rerank of the top 40.
    record("D", "D +llm_rerank", llm_rerank(topic, list(rc), llm, base), pool_c)

    # E: + named methods/benchmarks in the expansion  ==  the final default system.
    q_e = [topic] + expand_queries(topic, llm, base.n_expansions, base.n_named)
    pool_e = candidate_pool(q_e, base)
    re_ = llm_rerank(topic, hybrid_scores(topic, pool_e, base), llm, base)
    record("E", "E +named_methods (final)", re_, pool_e)

    # F: final system + a recency prior (what "relevance and recency" ranking would do).
    cfg_f = replace(base, w_recency=0.1)
    rf = llm_rerank(topic, hybrid_scores(topic, list(pool_e), cfg_f), llm, cfg_f)
    record("F", "F final + recency 0.1", rf, pool_e)

    # G: final system without the influence prior (isolates its contribution).
    cfg_g = replace(base, w_influence=0.0)
    rg = llm_rerank(topic, hybrid_scores(topic, list(pool_e), cfg_g), llm, cfg_g)
    record("G", "G final - influence prior", rg, pool_e)

    return {"topic": topic, "gold_size": len(gold), "queries_generic": q_c, "queries_full": q_e,
            "results": results,
            "full_top20_hits": sorted(set(rankings["E"][:20]) & gold),
            "gold_not_in_full_pool": sorted(gold - {p.paper_id for p in pool_e}),
            "full_top20": rankings["E"][:20]}


def format_table(all_results: list[dict]) -> str:
    cols = ["pool_recall", "P@10", "R@10", "nDCG@10", "P@20", "R@20", "nDCG@20", "MAP@20"]
    out = []
    for r in all_results:
        out += [f"### {r['topic']}  (gold = {r['gold_size']} papers)", "",
                "| System | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for name, m in r["results"].items():
            out.append(f"| {name} | " + " | ".join(f"{m[c]:.2f}" for c in cols) + " |")
        out.append("")
    # macro average
    names = list(all_results[0]["results"].keys())
    out += ["### Macro-average over topics", "",
            "| System | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for name in names:
        vals = [sum(r["results"][name][c] for r in all_results) / len(all_results) for c in cols]
        out.append(f"| {name} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    return "\n".join(out) + "\n"
