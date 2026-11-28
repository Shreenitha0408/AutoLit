# AutoLit — grounded, citation-checked literature reviews

AutoLit takes a research topic and returns a draft literature review in which **every sentence
cites the paper it comes from, and every claim from a paper is tied to a verbatim quote from
that paper**. It searches arXiv (and Semantic Scholar if you want), reads the papers (full-text
PDF or abstract), extracts structured summaries (problem, method, results and limitations the authors
state), groups them by theme or by time, and writes the review.

Two things set it apart from "an LLM summariser in a loop". Both are measured, not assumed:

1. **Retrieval quality.** Precision, recall and nDCG against hand-curated gold sets for
   three topics, with an ablation of each retrieval component.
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
topic ─► query expansion (LLM) ─► arXiv / S2 candidate pool ─► hybrid rerank (bge-small dense + BM25 + recency)
      ─► LLM relevance rerank ─► top-N papers ─► PDF → text → section-aware chunks ─► field-targeted context
      ─► structured claims + verbatim evidence ─► grounding check ─► judge (claim vs paper)
      ─► theme grouping ─► cited writing (claim IDs only) ─► citation validator ─► judge (sentence vs claims)
      ─► review.md + references.bib + evidence appendix
```

## Results

*Evaluation in progress — numbers will be filled in here once the runs finish.*

So far (see `results/retrieval/v2_before_influence_prior.md`): with a text-only ranker, query
expansion lifts **pool recall** (the share of gold papers that are retrieved at all) from 0.02 to
0.48 averaged over three topics, but almost none reach the top 20. Among ~1,000 candidates,
hundreds of follow-up papers match the topic text as well as the foundational paper does. An
influence prior (citation counts, or in-pool mentions when citations are unavailable) is being
evaluated to address this, with a fourth topic (`gold/heldout_rag.json`) frozen beforehand as a
held-out test.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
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
`--recency 0`, `--no-judge`.

Any OpenAI-compatible endpoint works (`AUTOLIT_LLM_BASE_URL`, `AUTOLIT_GEN_MODEL`,
`AUTOLIT_JUDGE_MODEL`). Every LLM response is cached in `.cache/llm`, so re-running an
experiment gives identical output and costs nothing.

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
| `gold/` | gold sets for the three evaluation topics |

## Honest limitations

- **The gold sets are small and hand-built** (14–18 papers per topic) from well-known papers.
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
- **arXiv only by default.** Semantic Scholar is implemented but rate-limited without a key.
  Work published only at venues that don't post to arXiv is missed.
- It is a drafting aid. The review says so at the top, and a human must read the sources.
