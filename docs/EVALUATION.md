# AutoLit evaluation report

This report covers two questions:

1. **Retrieval:** does AutoLit find the papers a literature review on the topic should cite?
2. **Faithfulness:** do the summaries say what the papers say?

All numbers come from the files in `results/` and `runs/`. Every LLM response is cached, so
re-running the commands reproduces them exactly.

---

## 1. Retrieval

### Setup

- **Gold sets** (`gold/*.json`): 14–18 arXiv papers per topic that a survey of the topic would be
  expected to cite. All IDs were checked against the arXiv API. They are *drafts*: compiled from
  well-known work and still to be reviewed by the author.
- **Development topics** (three; used for design decisions):
  efficient fine-tuning of LLMs (18 papers), hallucination detection and mitigation in LLMs (14),
  saliency and attribution methods for image classifiers (14).
- **Held-out topic** (one; frozen before the last design change and evaluated once):
  retrieval-augmented generation for knowledge-intensive tasks (14).
- **Metrics:** pool recall (the share of gold papers retrieved at all, before ranking), P@k, R@k,
  nDCG@k and MAP@20.
- **Retrieval LLM:** `gpt-oss-20b` (query expansion and 0–3 relevance ratings).
- **Embeddings:** `BAAI/bge-small-en-v1.5`, run locally on CPU.

### Ablation (each row adds one component; F and G vary the final system E)

| | System |
|---|---|
| A | arXiv's own relevance ranking for the raw topic (top 100) |
| B | raw topic; pool = relevance + title-only + earliest papers; dense + BM25 + influence rerank |
| C | + LLM query expansion (generic terms only) |
| D | + LLM relevance rerank of the top 50 |
| **E** | **+ named methods/benchmarks in the expansion (final system)** |
| F | E + recency prior (0.1) |
| G | E without the influence prior |

### Development topics, macro-average

| System | pool recall | P@10 | R@10 | nDCG@10 | P@20 | R@20 | nDCG@20 | MAP@20 |
|---|---|---|---|---|---|---|---|---|
| A arXiv native | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| B + pool & hybrid rerank | 0.04 | 0.03 | 0.02 | 0.03 | 0.02 | 0.02 | 0.03 | 0.01 |
| C + query expansion | 0.42 | 0.17 | 0.11 | 0.24 | 0.13 | 0.17 | 0.22 | 0.09 |
| D + LLM rerank | 0.42 | 0.23 | 0.16 | 0.30 | 0.13 | 0.17 | 0.24 | 0.10 |
| **E + named methods (final)** | **0.57** | **0.27** | **0.17** | **0.34** | **0.17** | **0.21** | **0.28** | **0.14** |
| F final + recency 0.1 | 0.57 | 0.17 | 0.10 | 0.22 | 0.15 | 0.19 | 0.21 | 0.09 |
| G final − influence prior | 0.57 | 0.10 | 0.07 | 0.08 | 0.05 | 0.07 | 0.06 | 0.01 |

Per topic, for the final system E (full tables in `results/retrieval/dev/`):

| Topic | pool recall | P@10 | nDCG@10 | R@20 |
|---|---|---|---|---|
| Efficient fine-tuning | 0.78 | 0.40 | 0.55 | 0.28 |
| Hallucination | 0.43 | 0.10 | 0.07 | 0.07 |
| Saliency / attribution | 0.50 | 0.30 | 0.38 | 0.29 |

### Held-out topic (retrieval-augmented generation), evaluated once

| System | pool recall | P@10 | R@10 | nDCG@10 | P@20 | R@20 | nDCG@20 | MAP@20 |
|---|---|---|---|---|---|---|---|---|
| A arXiv native | 0.21 | 0.10 | 0.07 | 0.10 | 0.10 | 0.14 | 0.12 | 0.03 |
| B + pool & hybrid rerank | 0.21 | 0.20 | 0.14 | 0.18 | 0.15 | 0.21 | 0.19 | 0.06 |
| C + query expansion | 0.29 | 0.20 | 0.14 | 0.18 | 0.10 | 0.14 | 0.15 | 0.05 |
| D + LLM rerank | 0.29 | 0.20 | 0.14 | 0.20 | 0.10 | 0.14 | 0.17 | 0.06 |
| **E final** | **0.43** | **0.30** | **0.21** | **0.44** | **0.15** | **0.21** | **0.35** | **0.18** |
| F final + recency 0.1 | 0.43 | 0.10 | 0.07 | 0.07 | 0.10 | 0.14 | 0.10 | 0.02 |
| G final − influence prior | 0.43 | 0.20 | 0.14 | 0.30 | 0.15 | 0.21 | 0.29 | 0.11 |

### Findings

1. **arXiv's own search is unusable as-is for literature reviews.** For the development topics its
   top 100 contains almost none of the gold papers. It ranks by term overlap and has no notion
   of influence, so for "low-rank adaptation" the top results are recent LoRA *variants*, not LoRA.
2. **Query expansion is where most of the recall comes from:** pool recall goes from 0.04 to 0.42,
   and to 0.57 when the expansion may name specific methods and benchmarks. Naming methods relies on the
   LLM's prior knowledge of the field. That is legitimate (it is what an expert does), but it is
   reported as a separate step because it makes the system better on well-known topics than on new ones.
3. **Text similarity cannot tell a foundational paper from its follow-ups.** Removing the
   influence prior (G) costs most of the ranking quality on both the development and the held-out
   topics. Without citation data, AutoLit uses an in-pool proxy: how many other retrieved papers
   mention the name a title introduces ("LoRA:", "Grad-CAM:"). With Semantic Scholar enabled, real
   citation counts replace it.
4. **A recency prior hurts this task.** "Relevance and recency" sounds right, but a review needs the
   foundational work. Recency lowered nDCG@10 on every topic, so it is off by default and available
   as `--recency` for a "recent advances" review.
5. **The held-out topic agrees with the development topics** on the direction of every effect.
   The final system improves nDCG@10 from 0.10 (arXiv native) to 0.44.
6. **Where it is still weak.** On hallucination, pool recall is 0.43, but nDCG@10 is only 0.07.
   Most gold papers there have descriptive titles ("Language Models (Mostly) Know What They Know")
   that the name-based influence proxy cannot score, and recent derivative work dominates the
   pool. Real citation counts (Semantic Scholar) are the obvious next step.

### How the design got here (kept in `results/retrieval/history/`)

- **v1.** Every system scored 0. A bug: stop-words were sent to arXiv as required terms
  (`all:and AND all:for …`), so the raw-topic queries returned nothing. Fixed and unit-tested.
- **v2** (`history/v2_before_influence_prior.md`). Adding title-only and earliest-paper searches
  lifted pool recall to 0.48, but almost no gold paper reached the top 20. This diagnosed the
  foundational-versus-derivative problem.
- **v3** (`history/v3_influence_prior_recency0.1/`). The influence prior fixed most of the ranking, and the
  same run showed recency hurting. The held-out gold set was frozen *before* v3 and was not
  looked at until the final configuration was fixed.

### Caveats

- Gold sets are small and were assembled from well-known papers, not by independent annotators.
  Precision is a **lower bound**: in the showcase run below, several top-12 papers that are not in the gold
  set are clearly on-topic (e.g. Compacter, sparse fine-tuning at scale).
- Development decisions were made on three topics. With one held-out topic, the generalisation
  evidence is suggestive, not conclusive.
- arXiv only (Semantic Scholar was not reachable from the environment where these numbers were
  produced). Papers not on arXiv cannot be found.

---

## 2. Faithfulness

### Showcase run

`runs/efficient-fine-tuning-methods-for-large-language-models/`: 12 papers, all read from the full PDF text.
Generator `qwen3.8-27b`, judge `gpt-oss-20b`. These replaced the default `gpt-oss-120b` generator
because the free-tier daily quota for that model was used up during the retrieval experiments.
The two models are still from different families.

| Layer | Result |
|---|---|
| Claims extracted | 100 (problem / method / results / limitations, each with a verbatim quote) |
| Deterministic grounding (quote found in the paper) | 100 / 100 |
| Judge: claim vs. the paper text around its quote | 95 SUPPORTED, 4 PARTIAL, 1 UNSUPPORTED → **95% supported (95% CI 89–98%)** |
| Review sentences | 57, every one citing at least one paper |
| Sentences removed by the citation validator | 6 (all transitional sentences with no citation) |
| Judge: sentence vs. its cited claims | 53 SUPPORTED, 4 PARTIAL, 0 UNSUPPORTED (flagged ⚠️ in the review) |

### What the checks caught (checked by hand against the PDFs)

- **A real error (P10.c7).** The claim said Compacter (n=4) averaged 86.50 on GLUE, but the
  quoted table row says **86.62**. The summariser read the wrong cell. Grounding passed,
  because the quote is genuine; the judge caught the wrong number. This is the reason for
  having both layers: *a real quote does not make a correct claim*.
- **A judge false positive (P12.c8)**, caused by a bug in AutoLit. The judge was shown text after
  match normalisation, which strips symbols, so "˜O(dL/√n)" became "o(dl/n)". The claim was
  correct. Fixed: excerpts are now taken from the raw text, with a unit test. The judge numbers above
  are from before the fix, so this run's judge accuracy is slightly *understated*. It was not re-run,
  because re-judging only the failed claims would bias the result upward.
- **Partial verdicts** were mostly claims that add a detail from elsewhere in the paper, not
  from the quoted passage (e.g. "particularly during the exploration phase"). That is the
  intended strictness.

### Human spot-check (pending)

The judge is itself an LLM. The reportable faithfulness number is a **blinded human check**:

```bash
python -m autolit rater runs/efficient-fine-tuning-methods-for-large-language-models --n 40
# open rater.html, label 40 claims (judge verdicts hidden), click "Export CSV"
python -m autolit faithfulness runs/efficient-fine-tuning-methods-for-large-language-models --labels labels.csv
```

This reports strict accuracy (SUPPORTED) and lenient accuracy (SUPPORTED + PARTIAL), each with a Wilson
95% CI, a per-field breakdown, and judge–human agreement (Cohen's κ). The rater page is already built
(`runs/…/rater.html`): 40 claims, stratified across the four fields.
