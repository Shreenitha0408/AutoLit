"""Semantic Scholar Graph API client (https://api.semanticscholar.org/api-docs/graph).

Works without a key at a low shared rate limit; set SEMANTIC_SCHOLAR_API_KEY for more.
Papers that also exist on arXiv get an arxiv: id so they dedupe against arXiv results.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import requests

from ..models import Paper

API = "https://api.semanticscholar.org/graph/v1/paper/search"
FIELDS = "title,abstract,authors,year,venue,externalIds,openAccessPdf,url,citationCount"


def search(query: str, max_results: int = 50,
           cache_dir: Path = Path(".cache/s2")) -> list[Paper]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / (hashlib.sha256(f"{query}|{max_results}".encode()).hexdigest()[:24] + ".json")
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        headers = {}
        if os.environ.get("SEMANTIC_SCHOLAR_API_KEY"):
            headers["x-api-key"] = os.environ["SEMANTIC_SCHOLAR_API_KEY"]
        data = None
        for attempt in range(5):
            r = requests.get(API, params={"query": query, "limit": min(max_results, 100),
                                          "fields": FIELDS}, headers=headers, timeout=60)
            if r.status_code == 200:
                data = r.json(); break
            time.sleep(3 * (attempt + 1))
        if data is None:
            raise RuntimeError("Semantic Scholar request failed (rate-limited or unreachable)")
        path.write_text(json.dumps(data), encoding="utf-8")

    papers = []
    for d in data.get("data", []):
        if not d.get("abstract") or not d.get("year"):
            continue
        ext = d.get("externalIds") or {}
        arxiv_id = ext.get("ArXiv")
        pdf = (d.get("openAccessPdf") or {}).get("url")
        papers.append(Paper(
            paper_id=f"arxiv:{arxiv_id}" if arxiv_id else f"s2:{d['paperId']}",
            title=d["title"], abstract=d["abstract"],
            authors=[a["name"] for a in d.get("authors", [])],
            year=int(d["year"]),
            url=f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else d.get("url", ""),
            pdf_url=f"https://arxiv.org/pdf/{arxiv_id}" if arxiv_id else pdf,
            arxiv_id=arxiv_id, venue=d.get("venue") or None, source="semantic_scholar",
            score_parts={"citations": d.get("citationCount", 0)},
        ))
    return papers
