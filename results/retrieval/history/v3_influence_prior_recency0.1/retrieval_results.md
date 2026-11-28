Retrieval model: `openai/gpt-oss-20b` · LLM calls: 31 · tokens: 39360

### efficient fine-tuning methods for large language models  (gold = 18 papers)

| System | pool_recall | P@10 | R@10 | nDCG@10 | P@20 | R@20 | nDCG@20 | MAP@20 |
|---|---|---|---|---|---|---|---|---|
| A arxiv_native | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| B +pool+hybrid_rerank | 0.06 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C +query_expansion | 0.61 | 0.20 | 0.11 | 0.36 | 0.10 | 0.11 | 0.25 | 0.11 |
| D +llm_rerank | 0.61 | 0.20 | 0.11 | 0.36 | 0.10 | 0.11 | 0.25 | 0.11 |
| E +named_methods (full) | 0.78 | 0.30 | 0.17 | 0.45 | 0.25 | 0.28 | 0.40 | 0.19 |
| G full, w_influence=0 | 0.78 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| F full, w_recency=0 | 0.78 | 0.40 | 0.22 | 0.55 | 0.25 | 0.28 | 0.42 | 0.24 |

### detecting and mitigating hallucinations in large language models  (gold = 14 papers)

| System | pool_recall | P@10 | R@10 | nDCG@10 | P@20 | R@20 | nDCG@20 | MAP@20 |
|---|---|---|---|---|---|---|---|---|
| A arxiv_native | 0.07 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| B +pool+hybrid_rerank | 0.07 | 0.10 | 0.07 | 0.09 | 0.05 | 0.07 | 0.07 | 0.01 |
| C +query_expansion | 0.21 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| D +llm_rerank | 0.21 | 0.00 | 0.00 | 0.00 | 0.05 | 0.07 | 0.04 | 0.00 |
| E +named_methods (full) | 0.43 | 0.00 | 0.00 | 0.00 | 0.05 | 0.07 | 0.04 | 0.00 |
| G full, w_influence=0 | 0.43 | 0.00 | 0.00 | 0.00 | 0.05 | 0.07 | 0.04 | 0.00 |
| F full, w_recency=0 | 0.43 | 0.10 | 0.07 | 0.07 | 0.05 | 0.07 | 0.06 | 0.01 |

### saliency and attribution methods for explaining deep image classifiers  (gold = 14 papers)

| System | pool_recall | P@10 | R@10 | nDCG@10 | P@20 | R@20 | nDCG@20 | MAP@20 |
|---|---|---|---|---|---|---|---|---|
| A arxiv_native | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| B +pool+hybrid_rerank | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C +query_expansion | 0.43 | 0.20 | 0.14 | 0.16 | 0.10 | 0.14 | 0.13 | 0.03 |
| D +llm_rerank | 0.43 | 0.20 | 0.14 | 0.20 | 0.15 | 0.21 | 0.20 | 0.07 |
| E +named_methods (full) | 0.50 | 0.20 | 0.14 | 0.20 | 0.15 | 0.21 | 0.20 | 0.07 |
| G full, w_influence=0 | 0.50 | 0.00 | 0.00 | 0.00 | 0.05 | 0.07 | 0.05 | 0.01 |
| F full, w_recency=0 | 0.50 | 0.30 | 0.21 | 0.38 | 0.20 | 0.29 | 0.36 | 0.16 |

### Macro-average over topics

| System | pool_recall | P@10 | R@10 | nDCG@10 | P@20 | R@20 | nDCG@20 | MAP@20 |
|---|---|---|---|---|---|---|---|---|
| A arxiv_native | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| B +pool+hybrid_rerank | 0.04 | 0.03 | 0.02 | 0.03 | 0.02 | 0.02 | 0.02 | 0.00 |
| C +query_expansion | 0.42 | 0.13 | 0.08 | 0.17 | 0.07 | 0.08 | 0.13 | 0.05 |
| D +llm_rerank | 0.42 | 0.13 | 0.08 | 0.18 | 0.10 | 0.13 | 0.16 | 0.06 |
| E +named_methods (full) | 0.57 | 0.17 | 0.10 | 0.22 | 0.15 | 0.19 | 0.21 | 0.09 |
| G full, w_influence=0 | 0.57 | 0.00 | 0.00 | 0.00 | 0.03 | 0.05 | 0.03 | 0.00 |
| F full, w_recency=0 | 0.57 | 0.27 | 0.17 | 0.34 | 0.17 | 0.21 | 0.28 | 0.14 |
