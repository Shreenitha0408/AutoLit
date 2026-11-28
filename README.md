# AutoLit — grounded, citation-checked literature reviews

![tests](https://github.com/Shreenitha0408/autolit/actions/workflows/tests.yml/badge.svg)

AutoLit takes a research topic and returns a draft literature review in which **every sentence
cites the paper it comes from, and every claim from a paper is tied to a verbatim quote from
that paper**. It searches arXiv (and Semantic Scholar if you want), reads the papers (full-text
PDF or abstract), extracts structured summaries (problem, method, results and limitations the authors
state), groups them by theme or by time, and writes the review.

Two things set it apart from "an LLM summariser in a loop". Both are measured, not assumed:

1. **Retrieval quality.** Precision, recall and nDCG against hand-curated gold sets for
   three development topics and one held-out topic, with an ablation of each retrieval component.
2. **Faithfulness.** Three layers of checking, plus a blinded human spot-check:
   - *Deterministic grounding*: the quote behind each claim must actually occur in the paper
     (fuzzy match ≥ 90 after normalisation). Claims with a fabricated quote never reach the review.
   - *Citation validation*: the writer may only use grounded claims and must end every sentence with
     claim IDs; sentences without a valid ID are deleted, not printed.
   - *Independent judge*: a model from a **different family** than the writer checks each claim
     against the paper text and each review sentence against its cited claims.
   - *Human spot-check*: a blinded rater page (`autolit rater`) samples claims; the human labels
     give the reportable accuracy and measure how far the judge model can be trusted.

```
topic ─► query expansion (LLM: concepts + named methods) ─► arXiv / S2 pool (relevance, title-only, earliest)
      ─► hybrid rerank (bge-small dense + BM25 + influence prior) ─► LLM relevance rerank ─► top-N papers
      ─► PDF → text → section-aware chunks ─► field-targeted context
      ─► structured claims + verbatim evidence ─► grounding check ─► judge (claim vs paper)
      ─► theme grouping ─► cited writing (claim IDs only) ─► citation validator ─► judge (sentence vs claims)
      ─► review.md + references.bib + evidence appendix
```

## Results

Full report with per-topic tables, design history and caveats: **[docs/EVALUATION.md](docs/EVALUATION.md)**.

**Retrieval** (gold sets of 14–18 papers; three development topics plus one held-out topic that was
frozen before the last design change and evaluated once):

| System | Dev nDCG@10 | Dev P@10 | Dev pool recall | Held-out nDCG@10 | Held-out P@10 |
|---|---|---|---|---|---|
| arXiv's own ranking | 0.00 | 0.00 | 0.02 | 0.10 | 0.10 |
| + query expansion + LLM rerank | 0.30 | 0.23 | 0.42 | 0.20 | 0.20 |
| **AutoLit (final)** | **0.34** | **0.27** | **0.57** | **0.44** | **0.30** |
| final + recency prior | 0.22 | 0.17 | 0.57 | 0.07 | 0.10 |
| final − influence prior | 0.08 | 0.10 | 0.57 | 0.30 | 0.20 |

What these numbers show:
- Query expansion is what gets the right papers into the candidate pool.
- An **influence prior** is what gets them to the top. Without citation data, AutoLit counts how
  many other retrieved papers mention the name a title introduces ("LoRA:", "Grad-CAM:").
  Text similarity alone ranks recent LoRA *variants* above LoRA itself.
- A **recency prior hurts** this task, so it is off by default.
- The absolute numbers are modest. The hallucination topic is the weakest (nDCG@10 0.07), because its
  key papers have descriptive titles that the name-based proxy cannot score.

**Faithfulness** (showcase run on efficient fine-tuning, 12 papers, all read in full text):

| Check | Result |
|---|---|
| Claims whose verbatim quote is found in the paper | 100 / 100 |
| Independent judge: claim supported by the paper | **95%** (95% CI 89–98%); 4 partial, 1 unsupported |
| Review sentences with a citation | 57 / 57 (6 uncited sentences were deleted by the validator) |
| Independent judge: sentence supported by its cited claims | 53 / 57; the other 4 are partial and flagged ⚠️ inline |

The judge caught a real error that grounding could not. A claim quoted a genuine table row but
reported the wrong cell (86.50 instead of 86.62). A real quote does not make a correct claim, which is
why there are two layers of checks. The blinded human spot-check (`autolit rater`) is built; its labels are pending.

Example output: [`runs/efficient-fine-tuning-methods-for-large-language-models/review.md`](runs/efficient-fine-tuning-methods-for-large-language-models/review.md).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"     # or: pip install -r requirements.txt
cp .env.example .env   # then put your Groq key in it (free at console.groq.com), and export the variables
```

Run a review:

```bash
python -m autolit review "efficient fine-tuning methods for large language models" --papers 12
```

Output goes to `runs/<topic-slug>/`: `review.md`, `references.bib`, `summaries.json` (every claim,
its quote, grounding score and judge verdict), `checks.json` (sentence-level verdicts and anything the
validator dropped) and `run.json` (summary statistics).

Other commands:

```bash
python -m autolit search "your topic" --k 20                # retrieval only
python -m autolit eval-retrieval gold/*.json                # retrieval metrics + ablations
python -m autolit rater runs/<slug> --n 40                  # blinded spot-check page
python -m autolit faithfulness runs/<slug> --labels labels.csv
python -m pytest -q                                         # unit tests (offline)
```

Useful flags for `review`: `--abstract-only`, `--chronological`, `--semantic-scholar`,
`--recency 0.1` (for a "recent advances" review), `--no-judge`.

Any OpenAI-compatible endpoint works (`AUTOLIT_LLM_BASE_URL`). Three roles take separate models:
`AUTOLIT_RETRIEVAL_MODEL` (query expansion and relevance rating; default `gpt-oss-20b`),
`AUTOLIT_GEN_MODEL` (summaries and writing; default `gpt-oss-120b`) and `AUTOLIT_JUDGE_MODEL`
(verification; default `qwen3.8-27b`, a different family on purpose). Every LLM response is cached in
`.cache/llm` and relevance ratings in `.cache/ratings`, so re-running an experiment gives identical
output and costs nothing. A full 12-paper review used about 150k tokens spread over the three models (each model has its own daily quota on Groq's free tier);
if a daily quota runs out, AutoLit stops with a clear message instead of retrying forever.

## Layout

| Path | What it does |
|---|---|
| `autolit/sources/` | arXiv (Atom API, 3 s politeness delay) and Semantic Scholar clients |
| `autolit/retrieval.py` | query expansion, candidate pool, hybrid scoring, LLM rerank |
| `autolit/fulltext.py` | PDF download, text cleaning, bibliography removal, section-aware chunking, context selection |
| `autolit/summarize.py` | structured claims with verbatim evidence |
| `autolit/grounding.py` | deterministic quote-in-source check |
| `autolit/compose.py` | theme/time grouping, cited writing, citation validator |
| `autolit/verify.py` | judge model: claim vs paper, sentence vs cited claims |
| `autolit/render.py` | Markdown review, BibTeX, evidence appendix |
| `autolit/evaluation/` | retrieval metrics and ablations, faithfulness report, rater page |
| `gold/` | gold sets: three development topics + one held-out topic |
| `results/retrieval/` | evaluation outputs (`dev/`, `heldout/`, and earlier versions in `history/`) |
| `runs/` | showcase review: review, BibTeX, claims, checks, rater page |
| `docs/EVALUATION.md` | full evaluation report |

## Honest limitations

- **The gold sets are small** (14–18 papers per topic) and were drafted from well-known papers.
  They measure whether AutoLit finds the canonical work, not whether it finds every relevant
  paper. Precision is a lower bound: a paper outside the gold set can still be relevant.
- **LLM prior knowledge.** The query-expansion model has read these papers during training, so it
  can steer the search toward canonical terms. That is what a human expert does too, but it
  means the numbers may be optimistic for well-known topics and worse for niche or very recent ones.
- **Grounding is not entailment.** A quote that exists in the paper can still be over-generalised
  in the claim. The judge and the human spot-check are there to measure that.
- **The judge is an LLM.** Its verdicts are an estimate; judge–human agreement (Cohen's κ) says how far
  to trust it.
- **PDF extraction is imperfect.** Tables, equations and two-column layouts come out garbled, so
  numeric results inside tables are often not quotable and get dropped rather than guessed.
- **arXiv only by default.** Semantic Scholar is implemented (and supplies real citation counts to the
  influence prior) but is rate-limited without a key; the reported numbers use arXiv only.
  Work published only at venues that don't post to arXiv is missed.
- **One held-out topic** is suggestive evidence of generalisation, not proof.
- It is a drafting aid. The review says so at the top, and a human must read the sources.
