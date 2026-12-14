# Evaluation results

Embedder `hash-384`, reranker `token-overlap`. Runtime 4.0 s on a GitHub-hosted CPU runner.

## Price lookups (gold answers computed by SQL)

| Check | Result |
|---|---|
| Questions | 67 |
| Price tool matches SQL gold | 100.0% |
| Rule-based answer correct, end to end | 86.6% |
| Plain words mapped to the right code | 85.1% |
| Price tool latency p50 / p95 | 14.1 / 25.6 ms |

## Code search (plain words to CPT / HCPCS / DRG)

| Method | Top-1 | Top-3 | p50 latency |
|---|---|---|---|
| bm25 | 83.8% | 93.8% | 0.1 ms |
| vector | 68.8% | 88.7% | 0.0 ms |
| hybrid | 72.5% | 90.0% | 0.1 ms |

## Plan-document retrieval (96 questions over 5 plans)

| Config | Hit@1 | Hit@3 | Hit@5 | MRR@10 | p50 latency |
|---|---|---|---|---|---|
| bm25 | 47.9% | 54.2% | 61.5% | 0.531 | 0.3 ms |
| vector | 20.8% | 34.4% | 42.7% | 0.309 | 0.1 ms |
| hybrid | 34.4% | 49.0% | 54.2% | 0.442 | 0.4 ms |
| hybrid+rerank | 32.3% | 37.5% | 50.0% | 0.396 | 0.6 ms |
| bm25+rerank | 37.5% | 42.7% | 45.8% | 0.424 | not timed |
| vector+rerank | 28.1% | 41.7% | 50.0% | 0.381 | not timed |

Best config: `bm25`. Top-k sweep (hit@k): k=1: 47.9%, k=2: 50.0%, k=3: 54.2%, k=4: 61.5%, k=5: 61.5%, k=6: 63.5%, k=7: 64.6%, k=8: 65.6%. Chosen k = 7.

Candidate pool for `token-overlap` (hybrid + rerank, hit@3): 10 candidates: 40.6%, 20 candidates: 37.5%, 40 candidates: 37.5%

## Plan-term extraction vs. values read by hand from the PDFs

| Reranker | Deductible / OOP max | Copay, coinsurance, deductible rule | Cited page correct |
|---|---|---|---|
| no_rerank | 100.0% | 96.9% | 100.0% |
| rerank | 100.0% | 100.0% | 100.0% |

Out-of-pocket estimate latency: p50 21.5 ms, p95 38.8 ms (25 of 30 hospital and plan pairs had a negotiated rate).
