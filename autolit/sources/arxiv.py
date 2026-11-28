"""arXiv API client (https://info.arxiv.org/help/api/user-manual.html).

arXiv asks clients to wait ~3 s between requests; we respect that and cache responses.
"""
from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

import feedparser
import requests

from ..models import Paper

API = "https://export.arxiv.org/api/query"
_last_call = [0.0]


def _get(params: dict, cache_dir: Path) -> str:
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(repr(sorted(params.items())).encode()).hexdigest()[:24]
    path = cache_dir / f"{key}.xml"
    if path.exists() and path.stat().st_size > 0:
        text = path.read_text(encoding="utf-8", errors="replace")
        if text.rstrip().endswith("</feed>"):        # ignore half-written cache files
            return text
    for attempt in range(4):
        wait = 3.1 - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()
        try:
            r = requests.get(API, params=params, timeout=60)
            if r.status_code == 200:
                tmp = path.with_suffix(".tmp")
                tmp.write_text(r.text, encoding="utf-8")
                tmp.replace(path)                         # atomic: never a partial file
                return r.text
        except requests.RequestException:
            pass
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"arXiv request failed: {params}")


STOP = set("a an the of for and or in on to with by from via is are be as at its their "
           "into towards toward using based methods method approach approaches".split())


def build_query(text: str, field: str = "all") -> str:
    """Turn free text into an arXiv boolean query.

    Quoted phrases stay phrases; other content words are ANDed. Stop-words are dropped:
    arXiv treats `all:and` as a literal term, so leaving them in returns nothing.
    `field` is "all" (title+abstract+...) or "ti" (title only).
    """
    phrases = re.findall(r'"([^"]+)"', text)
    rest = re.sub(r'"[^"]+"', " ", text)
    words = [w for w in re.findall(r"[A-Za-z0-9\-]+", rest)
             if len(w) > 1 and w.lower() not in STOP]
    terms = [f'{field}:"{p}"' for p in phrases] + [f"{field}:{w}" for w in words]
    return " AND ".join(terms) if terms else "all:*"


def parse_feed(xml: str) -> list[Paper]:
    feed = feedparser.parse(xml)
    papers = []
    for e in feed.entries:
        raw_id = e.id.split("/abs/")[-1]
        arxiv_id = re.sub(r"v\d+$", "", raw_id)
        pdf = next((l.href for l in e.get("links", []) if l.get("type") == "application/pdf"), None)
        papers.append(Paper(
            paper_id=f"arxiv:{arxiv_id}",
            title=" ".join(e.title.split()),
            abstract=" ".join(e.summary.split()),
            authors=[a.name for a in e.get("authors", [])],
            year=int(e.published[:4]),
            url=f"https://arxiv.org/abs/{arxiv_id}",
            pdf_url=pdf or f"https://arxiv.org/pdf/{arxiv_id}",
            arxiv_id=arxiv_id,
            venue=e.get("arxiv_journal_ref"),
            source="arxiv",
        ))
    return papers


def search(query: str, max_results: int = 50, sort_by: str = "relevance",
           field: str = "all", ascending: bool = False,
           cache_dir: Path = Path(".cache/arxiv")) -> list[Paper]:
    params = {"search_query": build_query(query, field), "start": 0,
              "max_results": max_results, "sortBy": sort_by,
              "sortOrder": "ascending" if ascending else "descending"}
    return parse_feed(_get(params, cache_dir))


def fetch_ids(ids: list[str], cache_dir: Path = Path(".cache/arxiv")) -> list[Paper]:
    out = []
    for i in range(0, len(ids), 50):
        chunk = ids[i:i + 50]
        out += parse_feed(_get({"id_list": ",".join(chunk), "max_results": len(chunk)}, cache_dir))
    return out
