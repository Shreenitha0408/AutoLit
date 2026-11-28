"""Retrieval: query expansion -> candidate pool -> hybrid rerank -> (optional) LLM rerank.

Each stage can be switched off so its contribution can be measured (see evaluation/retrieval_eval.py).
"""
from __future__ import annotations

import datetime as dt
import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .llm import LLM
from .models import Paper
from .sources import arxiv, semantic_scholar

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
STOP = set("a an the of for and or in on to with by from via is are be as at we our this that "
           "these using based towards toward into its their".split())


@dataclass
class RetrievalConfig:
    expand_queries: bool = True
    n_expansions: int = 6
    named_methods: bool = True       # let expansion name specific methods/benchmarks (see README)
    n_named: int = 4
    per_query: int = 100             # arXiv relevance-ranked results per query (all fields)
    per_query_title: int = 50        # title-only results per query
    per_query_oldest: int = 25       # earliest papers per query: originators of a term
    sources: tuple = ("arxiv",)
    w_dense: float = 0.45
    w_bm25: float = 0.2
    w_recency: float = 0.0           # 0 by default: recency demotes foundational papers
                                     # (see results/retrieval); use --recency for "recent advances"
    w_influence: float = 0.25        # citation count if known, else in-pool mention count
    recency_half_life: float = 4.0   # years
    llm_rerank: bool = True
    llm_rerank_top: int = 50
    w_llm: float = 0.5               # weight of LLM relevance in the final mix
    top_k: int = 20
    extra: dict = field(default_factory=dict)


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device="cpu")


_EMB_CACHE: dict[str, np.ndarray] = {}


def embed(texts: list[str]) -> np.ndarray:
    """Normalised embeddings, memoised per text so repeated scoring of a pool is cheap."""
    missing = list(dict.fromkeys(t for t in texts if t not in _EMB_CACHE))
    if missing:
        vecs = _embedder().encode(missing, normalize_embeddings=True, batch_size=32,
                                  show_progress_bar=False)
        _EMB_CACHE.update(zip(missing, vecs))
    return np.stack([_EMB_CACHE[t] for t in texts])


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1]


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi - lo < 1e-9 else (x - lo) / (hi - lo)


# --------------------------------------------------------------------------- stages

EXPAND_PROMPT = """You help a researcher search arXiv for a literature review.
Topic: "{topic}"

Write {n} short search queries (2-5 words each) that together cover the topic:
synonyms and alternative phrasings, the main sub-families of methods, and key technical terms.
Wrap multi-word technical terms in double quotes, e.g. "prompt tuning".
Use general technical vocabulary only: no paper titles, author names or named systems.
Return JSON: {{"queries": ["...", "..."]}}"""

NAMED_PROMPT = """You help a researcher search arXiv for a literature review.
Topic: "{topic}"

List up to {n} names of specific, widely used methods, models or benchmarks that a survey of
this topic would have to discuss (e.g. acronyms or system names). One name per entry, 1-3 words.
Return JSON: {{"names": ["...", "..."]}}"""


def expand_queries(topic: str, llm: LLM, n: int = 6, named: int = 0) -> list[str]:
    out = llm.chat_json([{"role": "user", "content": EXPAND_PROMPT.format(topic=topic, n=n)}],
                        max_tokens=1200)
    qs = [q.strip() for q in out.get("queries", []) if isinstance(q, str) and q.strip()][:n]
    if named:
        out = llm.chat_json([{"role": "user", "content": NAMED_PROMPT.format(topic=topic, n=named)}],
                            max_tokens=1200)
        qs += [f'"{q.strip()}"' if " " in q.strip() else q.strip()
               for q in out.get("names", []) if isinstance(q, str) and q.strip()][:named]
    return qs


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", t.lower())


def candidate_pool(queries: list[str], cfg: RetrievalConfig,
                   cache_root: Path = Path(".cache")) -> list[Paper]:
    seen_ids, seen_titles, pool = set(), set(), []
    for q in queries:
        found = []
        if "arxiv" in cfg.sources:
            ac = cache_root / "arxiv"
            found += arxiv.search(q, max_results=cfg.per_query, cache_dir=ac)
            if cfg.per_query_title:
                found += arxiv.search(q, max_results=cfg.per_query_title, field="ti", cache_dir=ac)
            if cfg.per_query_oldest:
                found += arxiv.search(q, max_results=cfg.per_query_oldest, sort_by="submittedDate",
                                      ascending=True, cache_dir=ac)
        if "semantic_scholar" in cfg.sources:
            try:
                found += semantic_scholar.search(q, max_results=cfg.per_query,
                                                 cache_dir=cache_root / "s2")
            except RuntimeError as e:
                print(f"  [warn] {e}")
        for p in found:
            t = _norm_title(p.title)
            if p.paper_id in seen_ids or t in seen_titles:
                continue
            seen_ids.add(p.paper_id); seen_titles.add(t)
            pool.append(p)
    return pool


def short_name(title: str) -> str | None:
    """The system name a title introduces, e.g. "LoRA" from "LoRA: Low-Rank Adaptation ..."."""
    if ":" not in title:
        return None
    name = title.split(":")[0].strip()
    if not (2 <= len(name) <= 30) or len(name.split()) > 3 or not re.search(r"[A-Z]", name):
        return None
    return name


def influence_scores(pool: list[Paper]) -> np.ndarray:
    """Influence prior in [0, 1].

    With citation counts (Semantic Scholar) we use log citations. Without them we use an
    in-pool proxy: how many *other* retrieved papers mention the name this paper's title
    introduces ("LoRA", "Grad-CAM", ...). Papers whose titles introduce no name get 0, so the
    prior only ever lifts named methods; descriptive titles rely on the text scores.
    """
    cites = np.array([float(p.score_parts.get("citations", 0) or 0) for p in pool])
    if cites.max() > 0:
        return _minmax(np.log1p(cites))
    texts = [f"{p.title} {p.abstract}" for p in pool]
    counts = np.zeros(len(pool))
    for i, p in enumerate(pool):
        name = short_name(p.title)
        if not name:
            continue
        pat = re.compile(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])")
        counts[i] = sum(1 for j, t in enumerate(texts) if j != i and pat.search(t))
    return _minmax(np.log1p(counts))


def hybrid_scores(topic: str, pool: list[Paper], cfg: RetrievalConfig,
                  now_year: int | None = None) -> list[Paper]:
    if not pool:
        return []
    docs = [f"{p.title}. {p.abstract}" for p in pool]
    q = embed([BGE_QUERY_PREFIX + topic])[0]
    dense = embed(docs) @ q
    bm = np.array(BM25Okapi([tokenize(d) for d in docs]).get_scores(tokenize(topic)))
    now_year = now_year or dt.date.today().year
    rec = np.array([math.exp(-math.log(2) * max(0, now_year - p.year) / cfg.recency_half_life)
                    for p in pool])
    dense_n, bm_n = _minmax(dense), _minmax(bm)
    infl = influence_scores(pool) if cfg.w_influence else np.zeros(len(pool))
    score = (cfg.w_dense * dense_n + cfg.w_bm25 * bm_n + cfg.w_recency * rec
             + cfg.w_influence * infl)
    for p, s, d, b, r, f in zip(pool, score, dense, bm_n, rec, infl):
        p.score = float(s)
        p.score_parts.update(dense=float(d), bm25=float(b), recency=float(r), influence=float(f))
    return sorted(pool, key=lambda p: p.score, reverse=True)


RERANK_PROMPT = """Topic of a literature review: "{topic}"

Rate how relevant each paper is to that topic:
3 = core paper on the topic (proposes, evaluates or surveys methods squarely on it,
    including the foundational papers that introduced the main methods)
2 = clearly related (applies or extends such methods, closely adjacent problem)
1 = tangential (mentions the topic but its focus is elsewhere)
0 = not relevant

Papers:
{papers}

Return JSON: {{"ratings": [{{"id": <number>, "score": <0-3>}}, ...]}} with one entry per paper."""


def _ratings_cache(topic: str, llm: LLM) -> Path:
    import hashlib
    d = Path(".cache/ratings") / re.sub(r"[^\w.-]", "_", llm.model)
    d.mkdir(parents=True, exist_ok=True)
    return d / (hashlib.sha256(topic.encode()).hexdigest()[:20] + ".json")


def llm_rerank(topic: str, ranked: list[Paper], llm: LLM, cfg: RetrievalConfig,
               batch: int = 12) -> list[Paper]:
    """Rate the top `llm_rerank_top` papers 0-3 for relevance and mix that into the score.

    Ratings are cached per (model, topic, paper), so re-ranking an overlapping list
    (e.g. in ablations) only pays for papers that have not been rated yet.
    """
    import json
    head, tail = ranked[:cfg.llm_rerank_top], ranked[cfg.llm_rerank_top:]
    cache_path = _ratings_cache(topic, llm)
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    todo = [p for p in head if p.paper_id not in cache]
    for i in range(0, len(todo), batch):
        group = todo[i:i + batch]
        listing = "\n".join(f"[{j}] {p.title} — {p.abstract[:350]}" for j, p in enumerate(group))
        out = llm.chat_json([{"role": "user",
                              "content": RERANK_PROMPT.format(topic=topic, papers=listing)}],
                            max_tokens=2000)
        ratings = {}
        for r in out.get("ratings", []):
            try:
                ratings[int(r["id"])] = max(0.0, min(3.0, float(r["score"])))
            except (KeyError, TypeError, ValueError):
                continue
        for j, p in enumerate(group):
            if j in ratings:
                cache[p.paper_id] = ratings[j]
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
    for p in head:
        p.score_parts["llm"] = cache.get(p.paper_id, 0.0) / 3.0
        p.score = (1 - cfg.w_llm) * p.score + cfg.w_llm * p.score_parts["llm"]
    head.sort(key=lambda p: p.score, reverse=True)
    # Anything the LLM saw ranks above anything it did not.
    return head + tail


def retrieve(topic: str, llm: LLM | None, cfg: RetrievalConfig | None = None,
             verbose: bool = True) -> tuple[list[Paper], dict]:
    cfg = cfg or RetrievalConfig()
    queries = [topic]
    if cfg.expand_queries and llm is not None:
        queries += expand_queries(topic, llm, cfg.n_expansions,
                                  cfg.n_named if cfg.named_methods else 0)
    if verbose:
        print("Queries:", *[f"  - {q}" for q in queries], sep="\n")
    pool = candidate_pool(queries, cfg)
    if verbose:
        print(f"Candidate pool: {len(pool)} unique papers")
    ranked = hybrid_scores(topic, pool, cfg)
    if cfg.llm_rerank and llm is not None:
        ranked = llm_rerank(topic, ranked, llm, cfg)
    info = {"queries": queries, "pool_size": len(pool)}
    return ranked, info   # full ranking; callers take [:cfg.top_k]
