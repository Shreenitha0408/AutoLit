### efficient fine-tuning methods for large language models  (gold = 18 papers)

| System | pool_recall | P@10 | R@10 | nDCG@10 | P@20 | R@20 | nDCG@20 | MAP@20 |
|---|---|---|---|---|---|---|---|---|
| A arxiv_native | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| B +pool+hybrid_rerank | 0.06 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C +query_expansion | 0.67 | 0.10 | 0.06 | 0.07 | 0.05 | 0.06 | 0.05 | 0.01 |
| D +llm_rerank | 0.67 | 0.10 | 0.06 | 0.07 | 0.05 | 0.06 | 0.05 | 0.01 |
| E +named_methods (full) | 0.72 | 0.10 | 0.06 | 0.09 | 0.05 | 0.06 | 0.06 | 0.01 |
| F full, w_recency=0 | 0.72 | 0.10 | 0.06 | 0.07 | 0.05 | 0.06 | 0.05 | 0.01 |

### detecting and mitigating hallucinations in large language models  (gold = 14 papers)

| System | pool_recall | P@10 | R@10 | nDCG@10 | P@20 | R@20 | nDCG@20 | MAP@20 |
|---|---|---|---|---|---|---|---|---|
| A arxiv_native | 0.07 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| B +pool+hybrid_rerank | 0.07 | 0.10 | 0.07 | 0.10 | 0.05 | 0.07 | 0.08 | 0.02 |
| C +query_expansion | 0.14 | 0.00 | 0.00 | 0.00 | 0.05 | 0.07 | 0.04 | 0.00 |
| D +llm_rerank | 0.14 | 0.00 | 0.00 | 0.00 | 0.05 | 0.07 | 0.04 | 0.00 |
| E +named_methods (full) | 0.36 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| F full, w_recency=0 | 0.36 | 0.10 | 0.07 | 0.08 | 0.05 | 0.07 | 0.06 | 0.01 |

### saliency and attribution methods for explaining deep image classifiers  (gold = 14 papers)

| System | pool_recall | P@10 | R@10 | nDCG@10 | P@20 | R@20 | nDCG@20 | MAP@20 |
|---|---|---|---|---|---|---|---|---|
| A arxiv_native | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| B +pool+hybrid_rerank | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C +query_expansion | 0.14 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| D +llm_rerank | 0.14 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| E +named_methods (full) | 0.36 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| F full, w_recency=0 | 0.36 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### Macro-average over topics

| System | pool_recall | P@10 | R@10 | nDCG@10 | P@20 | R@20 | nDCG@20 | MAP@20 |
|---|---|---|---|---|---|---|---|---|
| A arxiv_native | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| B +pool+hybrid_rerank | 0.04 | 0.03 | 0.02 | 0.03 | 0.02 | 0.02 | 0.03 | 0.01 |
| C +query_expansion | 0.32 | 0.03 | 0.02 | 0.02 | 0.03 | 0.04 | 0.03 | 0.00 |
| D +llm_rerank | 0.32 | 0.03 | 0.02 | 0.02 | 0.03 | 0.04 | 0.03 | 0.00 |
| E +named_methods (full) | 0.48 | 0.03 | 0.02 | 0.03 | 0.02 | 0.02 | 0.02 | 0.00 |
| F full, w_recency=0 | 0.48 | 0.07 | 0.04 | 0.05 | 0.03 | 0.04 | 0.04 | 0.01 |
