Retrieval model: `openai/gpt-oss-20b` · LLM calls: 10 · tokens: 11869

### retrieval-augmented generation for knowledge-intensive language tasks  (gold = 14 papers)

| System | pool_recall | P@10 | R@10 | nDCG@10 | P@20 | R@20 | nDCG@20 | MAP@20 |
|---|---|---|---|---|---|---|---|---|
| A arxiv_native | 0.21 | 0.10 | 0.07 | 0.10 | 0.10 | 0.14 | 0.12 | 0.03 |
| B +pool+hybrid_rerank | 0.21 | 0.20 | 0.14 | 0.18 | 0.15 | 0.21 | 0.19 | 0.06 |
| C +query_expansion | 0.29 | 0.20 | 0.14 | 0.18 | 0.10 | 0.14 | 0.15 | 0.05 |
| D +llm_rerank | 0.29 | 0.20 | 0.14 | 0.20 | 0.10 | 0.14 | 0.17 | 0.06 |
| E +named_methods (final) | 0.43 | 0.30 | 0.21 | 0.44 | 0.15 | 0.21 | 0.35 | 0.18 |
| F final + recency 0.1 | 0.43 | 0.10 | 0.07 | 0.07 | 0.10 | 0.14 | 0.10 | 0.02 |
| G final - influence prior | 0.43 | 0.20 | 0.14 | 0.30 | 0.15 | 0.21 | 0.29 | 0.11 |

### Macro-average over topics

| System | pool_recall | P@10 | R@10 | nDCG@10 | P@20 | R@20 | nDCG@20 | MAP@20 |
|---|---|---|---|---|---|---|---|---|
| A arxiv_native | 0.21 | 0.10 | 0.07 | 0.10 | 0.10 | 0.14 | 0.12 | 0.03 |
| B +pool+hybrid_rerank | 0.21 | 0.20 | 0.14 | 0.18 | 0.15 | 0.21 | 0.19 | 0.06 |
| C +query_expansion | 0.29 | 0.20 | 0.14 | 0.18 | 0.10 | 0.14 | 0.15 | 0.05 |
| D +llm_rerank | 0.29 | 0.20 | 0.14 | 0.20 | 0.10 | 0.14 | 0.17 | 0.06 |
| E +named_methods (final) | 0.43 | 0.30 | 0.21 | 0.44 | 0.15 | 0.21 | 0.35 | 0.18 |
| F final + recency 0.1 | 0.43 | 0.10 | 0.07 | 0.07 | 0.10 | 0.14 | 0.10 | 0.02 |
| G final - influence prior | 0.43 | 0.20 | 0.14 | 0.30 | 0.15 | 0.21 | 0.29 | 0.11 |
