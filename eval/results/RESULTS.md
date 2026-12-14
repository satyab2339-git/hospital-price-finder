# Evaluation results

Embedder `BAAI/bge-small-en-v1.5`, reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`. Runtime 2679.0 s on a GitHub-hosted CPU runner.

## Price lookups (gold answers computed by SQL)

| Check | Result |
|---|---|
| Questions | 67 |
| Price tool matches SQL gold | 100.0% |
| Rule-based answer correct, end to end | 91.0% |
| Plain words mapped to the right code | 83.6% |
| Price tool latency p50 / p95 | 13.9 / 24.3 ms |

## Code search (plain words to CPT / HCPCS / DRG)

| Method | Top-1 | Top-3 | p50 latency |
|---|---|---|---|
| bm25 | 83.8% | 93.8% | 21.8 ms |
| vector | 91.2% | 98.8% | 20.9 ms |
| hybrid | 88.7% | 96.3% | 21.9 ms |

## Plan-document retrieval (96 questions over 5 plans)

| Config | Hit@1 | Hit@3 | Hit@5 | MRR@10 | p50 latency |
|---|---|---|---|---|---|
| bm25 | 47.9% | 54.2% | 61.5% | 0.531 | 0.4 ms |
| vector | 79.2% | 95.8% | 99.0% | 0.867 | 24.6 ms |
| hybrid | 63.5% | 76.0% | 83.3% | 0.721 | 25.5 ms |
| hybrid+rerank (bge-reranker-base) | 63.5% | 83.3% | 88.5% | 0.743 | 7421.7 ms |
| bm25+rerank (bge-reranker-base) | 53.1% | 75.0% | 78.1% | 0.633 | not timed |
| vector+rerank (bge-reranker-base) | 61.5% | 83.3% | 87.5% | 0.732 | not timed |
| hybrid+rerank (ms-marco-MiniLM-L-6-v2) | 75.0% | 85.4% | 92.7% | 0.819 | 1020.8 ms |
| bm25+rerank (ms-marco-MiniLM-L-6-v2) | 74.0% | 74.0% | 78.1% | 0.749 | not timed |
| vector+rerank (ms-marco-MiniLM-L-6-v2) | 79.2% | 90.6% | 92.7% | 0.852 | not timed |

Best config: `vector`. Top-k sweep (hit@k): k=1: 79.2%, k=2: 86.5%, k=3: 95.8%, k=4: 96.9%, k=5: 99.0%, k=6: 99.0%, k=7: 99.0%, k=8: 100.0%. Chosen k = 5.

Candidate pool for `BAAI/bge-reranker-base` (hybrid + rerank, hit@3): 10 candidates: 84.4%, 20 candidates: 83.3%, 40 candidates: 76.0%

Candidate pool for `cross-encoder/ms-marco-MiniLM-L-6-v2` (hybrid + rerank, hit@3): 10 candidates: 91.7%, 20 candidates: 85.4%, 40 candidates: 81.2%

## Plan-term extraction vs. values read by hand from the PDFs

| Reranker | Deductible / OOP max | Copay, coinsurance, deductible rule | Cited page correct |
|---|---|---|---|
| no_rerank | 100.0% | 96.9% | 100.0% |
| rerank | 100.0% | 100.0% | 100.0% |

Out-of-pocket estimate latency: p50 2869.5 ms, p95 3197.5 ms (25 of 30 hospital and plan pairs had a negotiated rate).
