# Evaluation results

Embedder `BAAI/bge-small-en-v1.5`, reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`. Runtime 1561.6 s on a GitHub-hosted CPU runner.

## Price lookups (gold answers computed by SQL)

| Check | Result |
|---|---|
| Questions | 67 |
| Price tool matches SQL gold | 100.0% |
| Rule-based answer correct, end to end | 88.1% |
| Plain words mapped to the right code | 79.1% |
| Price tool latency p50 / p95 | 14.0 / 25.1 ms |

## Code search (plain words to CPT / HCPCS / DRG)

| Method | Top-1 | Top-3 | p50 latency |
|---|---|---|---|
| bm25 | 83.8% | 93.8% | 20.3 ms |
| vector | 91.2% | 98.8% | 19.8 ms |
| hybrid | 88.7% | 96.3% | 19.9 ms |
| hybrid (BM25 weight 0.5) | 90.0% | 96.3% | 19.7 ms |
| hybrid (BM25 weight 0.25) | 90.0% | 97.5% | 19.9 ms |
| app | 91.2% | 98.8% | 19.5 ms |

## Plan-document retrieval (96 questions over 5 plans)

| Config | Hit@1 | Hit@3 | Hit@5 | MRR@10 | p50 latency |
|---|---|---|---|---|---|
| bm25 | 47.9% | 54.2% | 61.5% | 0.531 | 0.3 ms |
| vector | 79.2% | 95.8% | 99.0% | 0.867 | 19.8 ms |
| hybrid | 63.5% | 76.0% | 83.3% | 0.721 | 20.7 ms |
| hybrid (BM25 weight 0.5) | 67.7% | 78.1% | 83.3% | 0.751 | not timed |
| hybrid (BM25 weight 0.25) | 68.8% | 79.2% | 85.4% | 0.763 | not timed |
| hybrid (BM25 weight 0.1) | 69.8% | 85.4% | 95.8% | 0.795 | not timed |
| hybrid+rerank (bge-reranker-base) | 63.5% | 83.3% | 88.5% | 0.743 | 4051.1 ms |
| bm25+rerank (bge-reranker-base) | 53.1% | 75.0% | 78.1% | 0.633 | not timed |
| vector+rerank (bge-reranker-base) | 61.5% | 83.3% | 87.5% | 0.732 | not timed |
| hybrid+rerank (ms-marco-MiniLM-L-6-v2) | 75.0% | 85.4% | 92.7% | 0.819 | 642.9 ms |
| bm25+rerank (ms-marco-MiniLM-L-6-v2) | 74.0% | 74.0% | 78.1% | 0.749 | not timed |
| vector+rerank (ms-marco-MiniLM-L-6-v2) | 79.2% | 90.6% | 92.7% | 0.852 | not timed |

Best config: `vector`. Top-k sweep (hit@k): k=1: 79.2%, k=2: 86.5%, k=3: 95.8%, k=4: 96.9%, k=5: 99.0%, k=6: 99.0%, k=7: 99.0%, k=8: 100.0%. Chosen k = 5.

Candidate pool for `BAAI/bge-reranker-base` (hybrid + rerank, hit@3): 10 candidates: 84.4%, 20 candidates: 83.3%, 40 candidates: 76.0%

Candidate pool for `cross-encoder/ms-marco-MiniLM-L-6-v2` (hybrid + rerank, hit@3): 10 candidates: 91.7%, 20 candidates: 85.4%, 40 candidates: 81.2%

## Plan-term extraction vs. values read by hand from the PDFs

| Retrieval | Deductible / OOP max | Copay, coinsurance, deductible rule | Cited page correct |
|---|---|---|---|
| app | 100.0% | 100.0% | 100.0% |
| hybrid | 100.0% | 96.9% | 100.0% |
| hybrid+rerank | 100.0% | 100.0% | 100.0% |
| vector | 100.0% | 90.8% | 100.0% |
| vector+rerank | 100.0% | 100.0% | 100.0% |

Out-of-pocket estimate latency: p50 409.4 ms, p95 557.7 ms (25 of 30 hospital and plan pairs had a negotiated rate).

## LLM agent (openai/gpt-oss-120b, tools over MCP, 26 questions)

| Metric | LLM agent | Rule-based baseline |
|---|---|---|
| Price answers correct | 80.0% | 70.0% |
| Out-of-pocket answers correct | 100.0% | 100.0% |
| Answers with a citation | 96.2% | – |
| Guardrail rewrote an answer | 0.0% | – |
| Hit the tool-call budget | 0.0% | – |
| Questions that errored | 0 | – |
| Latency p50 / p95 | 2.4 / 9.4 s | – |
| LLM calls per question | 2.88 | – |
| Tokens per question (in / out) | 4113 / 465 | – |
| Cost per question | $0 (free tier); paid-tier equivalent $0.00169 | – |

This run resumed an earlier one: 18 answers come from the earlier run and the rest were asked again.

RAGAS (16 plan answers): faithfulness 0.9, answer_relevancy 0.855, llm_context_precision_without_reference 1.0
