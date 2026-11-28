"""PDF download, text extraction, section-aware chunking and context selection."""
from __future__ import annotations

import io
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests
from pypdf import PdfReader

from .models import Paper

SECTION_RE = re.compile(
    r"^\s*(?:(?:\d{1,2}|[IVX]{1,4})(?:\.\d{1,2})*\.?\s+)?"
    r"(abstract|introduction|related work|background|preliminaries|method(?:s|ology)?|approach|"
    r"proposed method|model|experiments?|experimental (?:setup|results)|evaluation|results|"
    r"analysis|discussion|ablations?(?: stud(?:y|ies))?|limitations?(?: and future work)?|"
    r"broader impacts?|conclusions?(?: and future work)?|future work)\b",
    re.I)
REFS_RE = re.compile(r"^\s*(?:\d{1,2}\.?\s+)?(references|bibliography)\s*$", re.I | re.M)


@dataclass
class Chunk:
    text: str
    section: str
    index: int


def download_pdf(paper: Paper, cache_dir: Path) -> bytes | None:
    if not paper.pdf_url:
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / (re.sub(r"[^\w.-]", "_", paper.paper_id) + ".pdf")
    if path.exists():
        return path.read_bytes()
    for attempt in range(3):
        try:
            r = requests.get(paper.pdf_url, timeout=90,
                             headers={"User-Agent": "AutoLit/0.1 (research tool)"})
            if r.status_code == 200 and r.content[:4] == b"%PDF":
                path.write_bytes(r.content)
                time.sleep(1.0)  # be polite to arxiv.org
                return r.content
        except requests.RequestException:
            pass
        time.sleep(3 * (attempt + 1))
    return None


def pdf_to_text(data: bytes, max_pages: int = 30) -> str:
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for page in reader.pages[:max_pages]:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return clean_text("\n".join(pages))


def clean_text(text: str) -> str:
    text = text.replace("­", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)           # de-hyphenate line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    m = REFS_RE.search(text)
    if m and m.start() > len(text) * 0.4:                  # drop the bibliography
        text = text[:m.start()]
    return text.strip()


def chunk_text(text: str, size: int = 1400, overlap: int = 200) -> list[Chunk]:
    """Split into overlapping chunks, remembering the section each chunk starts in."""
    lines = text.split("\n")
    section, spans = "front", []          # (char_offset, section)
    offset = 0
    for line in lines:
        if len(line) < 60:
            m = SECTION_RE.match(line)
            if m:
                section = m.group(1).lower()
        spans.append((offset, section))
        offset += len(line) + 1
    flat = text
    chunks, start, i = [], 0, 0
    while start < len(flat):
        end = min(len(flat), start + size)
        if end < len(flat):                                 # break at a sentence end
            cut = flat.rfind(". ", start + size // 2, end)
            end = cut + 1 if cut != -1 else end
        sec = next((s for off, s in reversed(spans) if off <= start), "front")
        piece = " ".join(flat[start:end].split())
        if piece:
            chunks.append(Chunk(piece, sec, i)); i += 1
        if end >= len(flat):
            break
        start = max(end - overlap, start + 1)
    return chunks


FIELD_QUERIES = {
    "problem": "the problem, gap or motivation this paper addresses",
    "method": "the proposed method, model architecture or approach and how it works",
    "results": "main experimental results, benchmarks, numbers and improvements over baselines",
    "limitations": "limitations, weaknesses, failure cases, assumptions and future work",
}


def select_context(paper: Paper, chunks: list[Chunk], budget_chars: int = 11000) -> str:
    """Abstract + the chunks most relevant to each summary field, within a character budget."""
    from .retrieval import BGE_QUERY_PREFIX, embed
    parts = [f"[Abstract] {paper.abstract}"]
    used = len(parts[0])
    if not chunks:
        return parts[0]
    emb = embed([c.text for c in chunks])
    q = embed([BGE_QUERY_PREFIX + v for v in FIELD_QUERIES.values()])
    sims = emb @ q.T                                         # (n_chunks, 4)
    picked: list[int] = []
    # Always try to include explicit limitations/conclusion sections.
    for c in chunks:
        if c.section.startswith(("limitation", "conclusion")) and len(picked) < 2:
            picked.append(c.index)
    # Then round-robin over fields, best chunk first.
    order = [list(np.argsort(-sims[:, j])) for j in range(sims.shape[1])]
    total = used + sum(len(chunks[k].text) for k in picked)
    full = False
    for rank in range(len(chunks)):
        for j in range(len(order)):
            idx = int(order[j][rank])
            if idx in picked:
                continue
            if total + len(chunks[idx].text) > budget_chars:
                full = True
                break
            picked.append(idx)
            total += len(chunks[idx].text)
        if full:
            break
    for k in sorted(picked):
        parts.append(f"[Section: {chunks[k].section}] {chunks[k].text}")
    return "\n\n".join(parts)


def paper_text(paper: Paper, cache_dir: Path, use_fulltext: bool = True) -> tuple[str, str]:
    """Returns (source_text_for_grounding, mode) where mode is 'fulltext' or 'abstract'."""
    if use_fulltext:
        data = download_pdf(paper, cache_dir)
        if data:
            try:
                text = pdf_to_text(data)
                if len(text) > 2000:
                    return text, "fulltext"
            except Exception as e:
                print(f"  [warn] PDF parse failed for {paper.paper_id}: {e}")
    return paper.abstract, "abstract"
