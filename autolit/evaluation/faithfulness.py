"""Summary-faithfulness evaluation.

Workflow
  1. `autolit rater runs/<topic>`  -> writes rater.html: a blinded spot-check of a random,
     field-stratified sample of grounded claims (judge labels hidden). Open it in a browser,
     label each claim against the paper excerpt (and the PDF link if needed), export CSV.
  2. `autolit faithfulness runs/<topic> --labels labels.csv` -> accuracy with 95% Wilson CI,
     per-field breakdown, and agreement between the judge model and the human (Cohen's kappa).

Without human labels the report falls back to judge-only numbers, clearly marked as automatic.
"""
from __future__ import annotations

import csv
import html
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from rapidfuzz import fuzz

from ..grounding import normalize
from ..models import PaperSummary
from ..summarize import source_for
from ..verify import evidence_window
from .metrics import cohen_kappa, wilson_ci

PDF_DIR = Path(".cache/pdfs")


def load_summaries(run_dir: Path) -> list[PaperSummary]:
    return [PaperSummary.from_dict(d) for d in json.loads((run_dir / "summaries.json").read_text())]


def sample_claims(summaries: list[PaperSummary], n: int, seed: int = 0) -> list:
    rng = random.Random(seed)
    by_field = defaultdict(list)
    for s in summaries:
        for c in s.grounded_claims():
            by_field[c.field].append((s, c))
    for v in by_field.values():
        rng.shuffle(v)
    picked, fields = [], sorted(by_field)
    while len(picked) < n and any(by_field.values()):          # round-robin = stratified
        for f in fields:
            if by_field[f] and len(picked) < n:
                picked.append(by_field[f].pop())
    rng.shuffle(picked)
    return picked


def build_rater(run_dir: Path, n: int = 40, seed: int = 0) -> Path:
    items = []
    for s, c in sample_claims(load_summaries(run_dir), n, seed):
        src = source_for(s, PDF_DIR)
        excerpt = evidence_window(c.evidence, src, radius=900)
        ev = normalize(c.evidence)
        start = excerpt.find(ev)
        if start == -1:
            al = fuzz.partial_ratio_alignment(ev, excerpt)
            start, end = (al.dest_start, al.dest_end) if al else (0, 0)
        else:
            end = start + len(ev)
        items.append({"claim_id": c.claim_id, "field": c.field, "claim": c.text,
                      "title": s.paper.title, "url": s.paper.url,
                      "excerpt": excerpt, "hl": [start, end]})
    page = RATER_HTML.replace("__ITEMS__", json.dumps(items).replace("</", "<\\/")) \
                     .replace("__TITLE__", html.escape(run_dir.name))
    out = run_dir / "rater.html"
    out.write_text(page)
    return out


def report(run_dir: Path, labels_csv: Path | None = None) -> dict:
    summaries = load_summaries(run_dir)
    all_claims = [c for s in summaries for c in s.claims]
    grounded = [c for c in all_claims if c.grounded]
    judge = Counter(c.judge_label for c in grounded if c.judge_label)
    n_j = sum(judge.values())
    rep = {
        "claims_generated": len(all_claims),
        "claims_failing_grounding": len(all_claims) - len(grounded),
        "grounding_pass_rate": round(len(grounded) / max(1, len(all_claims)), 3),
        "judge": {"n": n_j, "labels": dict(judge),
                  "supported_rate": round(judge["SUPPORTED"] / max(1, n_j), 3),
                  "supported_95ci": [round(x, 3) for x in wilson_ci(judge["SUPPORTED"], n_j)]},
    }
    if labels_csv and labels_csv.exists():
        by_id = {c.claim_id: c for c in grounded}
        rows = [r for r in csv.DictReader(labels_csv.open()) if r.get("label")]
        human = [r["label"].upper() for r in rows]
        n = len(human)
        sup = human.count("SUPPORTED")
        lenient = sup + human.count("PARTIAL")
        per_field = defaultdict(Counter)
        for r in rows:
            c = by_id.get(r["claim_id"])
            if c:
                per_field[c.field][r["label"].upper()] += 1
        paired = [(r["label"].upper(), by_id[r["claim_id"]].judge_label) for r in rows
                  if r["claim_id"] in by_id and by_id[r["claim_id"]].judge_label]
        rep["human"] = {
            "n": n, "labels": dict(Counter(human)),
            "strict_accuracy": round(sup / max(1, n), 3),
            "strict_95ci": [round(x, 3) for x in wilson_ci(sup, n)],
            "lenient_accuracy": round(lenient / max(1, n), 3),
            "lenient_95ci": [round(x, 3) for x in wilson_ci(lenient, n)],
            "per_field": {f: dict(v) for f, v in per_field.items()},
            "judge_human_agreement": round(sum(a == b for a, b in paired) / max(1, len(paired)), 3),
            "judge_human_kappa": round(cohen_kappa([a for a, _ in paired], [b for _, b in paired]), 3)
            if paired else None,
        }
    return rep


RATER_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AutoLit spot-check</title>
<style>
:root{--bg:#fafaf8;--fg:#1d1d1f;--muted:#6b6b70;--card:#fff;--line:#e3e3e0;--acc:#2f5bd3;--hl:#fff1a8}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--fg:#ececee;--muted:#9a9aa2;--card:#1e1e22;--line:#333338;--acc:#7c9bff;--hl:#5a4d10}}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,sans-serif}
main{max-width:860px;margin:0 auto;padding:24px 16px 80px}
h1{font-size:20px;margin:0 0 4px}.muted{color:var(--muted);font-size:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px;margin:18px 0}
.claim{font-size:18px;font-weight:600;margin:8px 0 12px}
.excerpt{font:14px/1.6 ui-monospace,monospace;white-space:pre-wrap;background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:12px;max-height:340px;overflow:auto}
mark{background:var(--hl);color:inherit}
.btns{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px}
button{font:inherit;padding:9px 14px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
button.on{background:var(--acc);border-color:var(--acc);color:#fff}
textarea{width:100%;box-sizing:border-box;margin-top:10px;font:inherit;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--fg);padding:8px}
.bar{position:sticky;top:0;background:var(--bg);padding:10px 0;border-bottom:1px solid var(--line);display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
a{color:var(--acc)}
</style></head><body><main>
<div class="bar"><div><h1>Faithfulness spot-check · __TITLE__</h1>
<div class="muted">Is the claim supported by the paper? Judge against the excerpt (open the paper if the excerpt is not enough). Model verdicts are hidden.</div></div>
<div><span id="prog" class="muted"></span> <button id="exp">Export CSV</button></div></div>
<div class="muted" style="margin-top:12px">SUPPORTED = fully backed · PARTIAL = gist right, a detail missing/overstated/wrong · UNSUPPORTED = not said or contradicted. Labels are saved in this browser as you go.</div>
<div id="list"></div></main>
<script>
const ITEMS=__ITEMS__;const KEY="autolit-rater-"+document.title;
let L={};try{L=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
const save=()=>{try{localStorage.setItem(KEY,JSON.stringify(L))}catch(e){};prog()};
const esc=s=>s.replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
function hl(ex,[a,b]){return b>a?esc(ex.slice(0,a))+"<mark>"+esc(ex.slice(a,b))+"</mark>"+esc(ex.slice(b)):esc(ex)}
function prog(){document.getElementById("prog").textContent=Object.values(L).filter(x=>x.label).length+" / "+ITEMS.length+" labelled"}
const list=document.getElementById("list");
ITEMS.forEach((it,i)=>{const d=document.createElement("div");d.className="card";
 d.innerHTML=`<div class="muted">#${i+1} · ${it.field} · <a href="${it.url}" target="_blank" rel="noopener">${esc(it.title)}</a></div>
 <div class="claim">${esc(it.claim)}</div><div class="muted">Paper excerpt (normalised text; the passage the summariser quoted is highlighted):</div>
 <div class="excerpt">${hl(it.excerpt,it.hl)}</div>
 <div class="btns">${["SUPPORTED","PARTIAL","UNSUPPORTED"].map(l=>`<button data-l="${l}">${l}</button>`).join("")}</div>
 <textarea rows="2" placeholder="Optional note"></textarea>`;
 const cur=L[it.claim_id]||{};const bs=d.querySelectorAll("button");
 const paint=()=>bs.forEach(b=>b.classList.toggle("on",b.dataset.l===(L[it.claim_id]||{}).label));
 bs.forEach(b=>b.onclick=()=>{L[it.claim_id]={...(L[it.claim_id]||{}),label:b.dataset.l};paint();save()});
 const ta=d.querySelector("textarea");ta.value=cur.note||"";ta.oninput=()=>{L[it.claim_id]={...(L[it.claim_id]||{}),note:ta.value};save()};
 paint();list.appendChild(d)});
document.getElementById("exp").onclick=()=>{const rows=[["claim_id","label","note"]].concat(ITEMS.map(it=>[it.claim_id,(L[it.claim_id]||{}).label||"",((L[it.claim_id]||{}).note||"").replace(/"/g,'""')]));
 const csv=rows.map(r=>r.map(x=>`"${x}"`).join(",")).join("\n");const a=document.createElement("a");
 a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv"}));a.download="labels.csv";a.click()};
prog();
</script></body></html>"""
