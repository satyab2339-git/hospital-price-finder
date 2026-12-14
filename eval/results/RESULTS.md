# Evaluation results

Embedder `BAAI/bge-small-en-v1.5`, reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`. Runtime 656.5 s on a GitHub-hosted CPU runner.

## Price lookups (gold answers computed by SQL)

| Check | Result |
|---|---|
| Questions | 67 |
| Price tool matches SQL gold | 100.0% |
| Rule-based answer correct, end to end | 88.1% |
| Plain words mapped to the right code | 80.6% |
| Price tool latency p50 / p95 | 17.1 / 29.2 ms |

## Code search (plain words to CPT / HCPCS / DRG)

| Method | Top-1 | Top-3 | p50 latency |
|---|---|---|---|
| bm25 | 83.8% | 93.8% | 25.2 ms |
| vector | 91.2% | 98.8% | 25.0 ms |
| hybrid | 88.7% | 96.3% | 24.3 ms |
| hybrid (BM25 weight 0.5) | 90.0% | 96.3% | 25.3 ms |
| hybrid (BM25 weight 0.25) | 90.0% | 97.5% | 25.4 ms |
| app | 88.7% | 96.3% | 25.1 ms |

## Plan-document retrieval (96 questions over 5 plans)

| Config | Hit@1 | Hit@3 | Hit@5 | MRR@10 | p50 latency |
|---|---|---|---|---|---|
| bm25 | 47.9% | 54.2% | 61.5% | 0.531 | 0.5 ms |
| vector | 79.2% | 95.8% | 99.0% | 0.867 | 28.2 ms |
| hybrid | 63.5% | 76.0% | 83.3% | 0.721 | 28.6 ms |
| hybrid (BM25 weight 0.5) | 67.7% | 78.1% | 83.3% | 0.751 | not timed |
| hybrid (BM25 weight 0.25) | 68.8% | 79.2% | 85.4% | 0.763 | not timed |
| hybrid (BM25 weight 0.1) | 69.8% | 85.4% | 95.8% | 0.795 | not timed |
| hybrid+rerank | 75.0% | 85.4% | 92.7% | 0.819 | 1156.5 ms |
| bm25+rerank | 74.0% | 74.0% | 78.1% | 0.749 | not timed |
| vector+rerank | 79.2% | 90.6% | 92.7% | 0.852 | not timed |

Best config: `vector`. Top-k sweep (hit@k): k=1: 79.2%, k=2: 86.5%, k=3: 95.8%, k=4: 96.9%, k=5: 99.0%, k=6: 99.0%, k=7: 99.0%, k=8: 100.0%. Chosen k = 5.

Candidate pool for `cross-encoder/ms-marco-MiniLM-L-6-v2` (hybrid + rerank, hit@3): 10 candidates: 91.7%, 20 candidates: 85.4%, 40 candidates: 81.2%

## Plan-term extraction vs. values read by hand from the PDFs

| Retrieval | Deductible / OOP max | Copay, coinsurance, deductible rule | Cited page correct |
|---|---|---|---|
| app | 100.0% | 100.0% | 100.0% |
| hybrid | 100.0% | 96.9% | 100.0% |
| hybrid+rerank | 100.0% | 100.0% | 100.0% |
| vector | 100.0% | 90.8% | 100.0% |
| vector+rerank | 100.0% | 100.0% | 100.0% |

Out-of-pocket estimate latency: p50 703.6 ms, p95 968.7 ms (25 of 30 hospital and plan pairs had a negotiated rate).
