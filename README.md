# Dallas Hospital Price Finder

Ask "what does a knee MRI cost at Baylor with my plan?" and get the hospital's own published price,
the insurer's negotiated rate, and an out-of-pocket estimate from your plan's Summary of Benefits,
with every number traced to a file row or a document page.

The project joins a **structured data side** (multi-GB federal price-transparency files streamed into
a normalized price table) with a **RAG side** (plan documents chunked by their own structure, embedded,
and searched with a retrieval setup chosen by ablation: BM25, vector and hybrid search, two
cross-encoder rerankers). A **LangGraph agent** connects the two, and its tools are served over
**MCP**. Everything runs on free tiers.

<!-- RESULTS:START -->
## Results

Measured on GitHub-hosted CPU runners with the free models; every figure below comes from
[eval/results/RESULTS.md](eval/results/RESULTS.md), which the `index and eval` workflow writes.

**Data.** 6 Dallas hospitals, 6.26 GB of price files, 19.0 million records streamed into 140,186
normalized price rows for 138 common procedures and 129 insurers.

| What was measured | Result |
|---|---|
| Price tool vs. SQL gold answers (67 questions) | 100% match, 14 ms p50 |
| Plain words to billing code, vector search (80 queries) | 91.2% top-1, 98.8% top-3 (BM25: 83.8% / 93.8%) |
| Plan-document retrieval, vector top-5 (96 questions over 5 plans) | 99.0% hit@5, MRR 0.867, 20 ms p50 |
| Plan terms read from the PDFs (deductible, out-of-pocket limit, cited page) | 100% |
| Service cost-share (copay, coinsurance, deductible rule) | 100% with reranking, 90.8% without |
| Out-of-pocket estimate, end to end | 409 ms p50, 558 ms p95 |

**Retrieval ablation.** On these short, templated documents plain vector search beat hybrid search:
BM25 reached 61.5% hit@5 and pulled hybrid down to 83.3% (95.8% with the BM25 weight cut to 0.1).
Reranking did not help open questions on top of vector search, but it fixed the benefit-row lookup
behind estimates (90.8% to 100% correct cost-share), so only that lookup reranks.

| Reranker on hybrid search | Hit@5 | MRR | Latency p50 |
|---|---|---|---|
| None | 83.3% | 0.721 | 21 ms |
| `BAAI/bge-reranker-base` | 88.5% | 0.743 | 4,051 ms |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | 92.7% | 0.819 | 643 ms |

A smaller candidate pool helped both rerankers (MiniLM hit@3: 91.7% with 10 candidates, 81.2% with 40).

**Agent** (GPT-OSS 120B on Groq's free tier, tools over MCP, 26 questions):

| Metric | LLM agent | Rule-based baseline |
|---|---|---|
| Price answers correct (10) | 80% | 70% |
| Out-of-pocket answers correct (8) | 100% | 100% |
| Answers with a file-row or page citation | 96.2% | |
| RAGAS faithfulness / answer relevancy / context precision (16 plan answers) | 0.90 / 0.86 / 1.00 | |
| Latency p50 / p95 | 2.4 s / 9.4 s | |
| LLM calls and tokens per question | 2.9 calls, 4,113 in / 465 out | |
| Cost per question | $0 on the free tier ($0.0017 at paid rates) | |

Both price misses were "brain MRI" questions where the agent chose the with-and-without-contrast code
(70553) instead of the plain one (70551). The eval run found and fixed three other problems first: a
tool-calling loop, a referral question refused as medical advice, and the agent picking a hospital
the user had not named. The 8 plan questions were asked again after those fixes; the other 18 answers
come from the run before them.
<!-- RESULTS:END -->

## Architecture

```mermaid
flowchart LR
  subgraph Ingest["Data refresh (GitHub Actions)"]
    A[cms-hpt.txt discovery<br/>6 Dallas hospitals] --> B[Resumable download<br/>0.5 to 2.2 GB per file]
    B --> C[Streaming parse<br/>DuckDB CSV / ijson JSON]
    C --> D[(prices.parquet<br/>normalized rows)]
    P[Plan SBC PDFs] --> Q[Structure-aware chunking<br/>question, table row, prose]
    Q --> R[bge-small-en-v1.5<br/>embeddings]
    R --> S[(NumPy store or<br/>Postgres + pgvector)]
  end
  subgraph App["FastAPI app in Docker, or the Streamlit demo"]
    UI[Chat UI] --> API[/api/chat/]
    API --> L{Daily limit}
    L -- under --> G[LangGraph agent<br/>Groq GPT-OSS 120B or Gemini]
    L -- over or no key --> F[Rule-based lookup]
    G --> IG[Input guard:<br/>PII, injection, medical advice]
    G <--> MCP[MCP server<br/>6 tools]
    G --> OG[Output guard:<br/>every $ grounded and cited]
    MCP --> T1[search_procedure_codes<br/>bge-small vector search]
    MCP --> T2[get_hospital_prices<br/>DuckDB over Parquet]
    MCP --> T3[search_plan_documents<br/>vector top-5]
    MCP --> T4[estimate_out_of_pocket<br/>benefit row via MiniLM rerank,<br/>deterministic math]
  end
  D --> T2
  S --> T3
  G -.traces.-> LF[Langfuse]
```

## How it works

**1. Price files.** Under the CMS hospital price transparency rule, hospitals publish machine-readable
price files and list them in a `cms-hpt.txt` file at their site root. `scripts/ingest.py` reads that
file, downloads each hospital's file with HTTP range resume (the largest is 2.2 GB), and parses it
without loading it into memory: DuckDB's CSV reader for the tall and wide CSV templates, `ijson` for
the JSON template. Only rows for a 139-code catalog are kept (office visits, labs, imaging, common
procedures and surgeries, births, and inpatient DRGs). Payer names are normalized across files, so
"BCBS TX PPO" and "BLUE CROSS BLUE SHIELD OF TEXAS" become one insurer. Every row keeps its source
file and row number for citations.

**2. Prices that mean something.** A code often appears on several line items: professional and
facility fees, different settings, many contracts. The price tool uses the facility line (modifier 26
professional rows excluded, outpatient for CPT and HCPCS, inpatient for DRGs), takes each contract's
rate, and reports the median across the insurer's contracts. Rates under 10% of the code's median at
that hospital are dropped, because some files store relative weights or per-unit factors in the
dollar column. Percent-of-charges rates are converted with the gross charge.

**3. Code search.** People say "knee MRI", files say `73721`. The catalog carries my own plain-language
names (official CPT descriptors are AMA-copyrighted) plus the descriptions hospitals use in their
files. A code typed directly ("73721", "DRG 470") is matched exactly; anything else goes to
bge-small vector search. BM25 and weighted reciprocal rank fusion are implemented and evaluated, and
vector search alone scored best, so it is the default.

**4. Plan documents (RAG).** Summary of Benefits and Coverage PDFs follow a federal template, and the
chunker follows that structure. Each "Important Question" becomes a chunk, each row of the "What you
will pay" table becomes a chunk with its in-network and out-of-network terms, and remaining text
becomes 120-word windows with a 25-word overlap.

The retriever supports BM25, vector and hybrid search (weighted RRF), each with an optional
cross-encoder reranker, and the defaults come from the ablation in [Results](#results):

- Open questions about a plan use vector search with k = 5 (the top-k sweep's knee).
- The benefit-table lookup behind cost estimates reranks 10 vector candidates with
  `cross-encoder/ms-marco-MiniLM-L-6-v2`. The table has look-alike rows (emergency room and urgent
  care), and the reranker is what picks the right one.
- `BAAI/bge-reranker-base` was evaluated too. It was less accurate here and about 6 times slower on
  a 2-core CPU (4.1 s against 0.6 s a query), the kind of machine free hosting provides.

**5. Out-of-pocket estimate.** The language model never does money math. The estimator takes the
insurer's negotiated rate from the hospital file, reads the deductible, out-of-pocket limit, copay and
coinsurance from the retrieved plan rows with small parsers, and applies deductible, then copay, then
coinsurance, capped at the out-of-pocket limit. The answer lists the steps, the assumptions and the
page each term came from.

**6. Agent and guardrails.** A LangGraph graph runs an input guard, then the LLM with tools, then an
output guard. The input guard redacts personal identifiers, flags prompt injection, and declines
questions that ask for medical advice. The output guard checks that every dollar amount in the answer
appears in a tool result (within rounding) and that prices carry a citation. An ungrounded answer gets
one rewrite; if it is still ungrounded, it is replaced by the verified figures only. The tools are
served by an MCP server (`python -m hpf.mcp_server`), so the same tools work in any MCP client.

**7. Free-tier safety.** Groq's free tier allows about 200K tokens a day per model, and an agent
answer uses about 4.6K, so the demo allows 30 AI answers a day and 8 per visitor by default. When the limit is reached, or the provider returns a quota error, the app
says so in plain words and answers with the rule-based lookup, which needs no LLM.

## Data

| Hospital | Found via | File | Records scanned | Rows kept |
|---|---|---|---:|---:|
| Parkland Memorial Hospital | cms-hpt.txt | CSV tall, 522 MB | 1,517,377 | 27,560 |
| UT Southwestern | cms-hpt.txt | CSV tall, 1.48 GB | 5,431,906 | 25,013 |
| Texas Health Presbyterian Dallas | cms-hpt.txt | CSV tall, 2.23 GB | 8,350,874 | 22,586 |
| Baylor University Medical Center | cms-hpt.txt | CSV tall, 593 MB | 2,181,021 | 16,274 |
| Methodist Dallas Medical Center | cms-hpt.txt | CSV tall, 574 MB | 1,171,521 | 13,661 |
| Medical City Dallas | fallback URL | JSON, 857 MB | 394,806 | 35,092 |
| **Total** | | **6.26 GB** | **19,047,505** | **140,186** |

All six files use CMS template version 3.0.0. The result covers 138 codes and 129 normalized payers.

Plans: TRS-ActiveCare HD, Primary, Primary+ and 2, and HealthSelect of Texas In-Area, all
administered by Blue Cross Blue Shield of Texas. Estimates use BCBSTX PPO rates from the hospital
files as the closest published proxy for each plan's network rate.

All data is public and contains no patient information. `data/ingest_report.json` records each file's
URL, size, template version and parse stats.

## Run it

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/build_index.py              # embeds the plan documents into data/index
export GROQ_API_KEY=...                    # optional; without it the app uses the rule-based lookup
PYTHONPATH=src uvicorn hpf.api.app:app --port 7860
```

Or with Docker:

```bash
docker build -t hpf . && docker run -p 7860:7860 -e GROQ_API_KEY hpf
```

Optional settings: `GOOGLE_API_KEY` (Gemini instead of Groq), `LANGFUSE_PUBLIC_KEY` and
`LANGFUSE_SECRET_KEY` (tracing), `DATABASE_URL` (Postgres with pgvector, such as a free Supabase
project, instead of the in-process vector store), `HPF_DAILY_LIMIT`.

### Free public demo

Hugging Face now needs a paid plan to host Docker and Gradio Spaces, so the free demo runs on
[Streamlit Community Cloud](https://streamlit.io/cloud) from `demo/streamlit_app.py`. It uses the same agent,
tools, guardrails and daily limit as the FastAPI app, with the tools called in-process. It installs
`demo/requirements.txt` (CPU-only torch) and peaks at about 0.96 GB of memory with both models loaded,
as measured by the `demo` CI job. To run it locally:

```bash
pip install -r demo/requirements.txt
streamlit run demo/streamlit_app.py
```

To use the tools from any MCP client:

```bash
PYTHONPATH=src python -m hpf.mcp_server
```

## Tests and CI

- `pytest` (43 tests): parsers on synthetic tall CSV, wide CSV and JSON files, `cms-hpt.txt`
  discovery, pricing rules, cost-share parsing and the estimator, guardrails, the daily limiter, the
  LangGraph agent with a scripted model (tool routing, the grounding retry and the tool-call budget),
  the evaluation scorers, the Streamlit demo, the API, the MCP server, and pgvector against a real Postgres service container.
- CI also lints with ruff, builds the Docker image and smoke-tests it, installs and runs the Streamlit
  demo with the real models, and validates the Terraform.
- `data refresh` workflow: monthly re-download and parse, committed back to `data/`.
- `index and eval` workflow: builds the bge index and runs the evaluation below on a CPU runner.

## Evaluation method

The evaluation sets are in `eval/gold/`:

- `price_questions.yaml`: 67 plain-language price questions. Each stores the SQL that computes its
  answer directly from the Parquet file, so the gold answers follow the data.
- `code_queries.csv`: 80 everyday descriptions ("scan of my knee with a magnet machine") with the
  acceptable codes.
- `rag_questions.yaml`: 20 questions asked of every plan. Relevance comes from the document's own
  structure (which table row or question a chunk is), not from any retriever.
- `plan_terms.yaml`: deductibles, out-of-pocket limits and 35 service cost-shares, read by hand from
  the PDFs.

`eval/run_offline.py` scores prices, code search, retrieval (BM25, vector and weighted hybrid, each
with and without two rerankers, plus top-k and candidate-pool sweeps) and plan-term extraction. `eval/run_agent.py` runs the LLM
agent over MCP against the rule-based baseline and scores plan answers with RAGAS. Full numbers are
in [eval/results/RESULTS.md](eval/results/RESULTS.md).

## Additions beyond the original plan

- SQL-checked gold answers that regenerate with each data refresh.
- A rule-based baseline that is also the no-LLM fallback, so the demo keeps working when the free quota runs out.
- An output guard that checks every dollar figure against tool results, with one retry.
- A tool-call budget: after 5 tool rounds the agent must answer from what it has, and a graph that
  still loops falls back to the rule-based answer instead of failing.
- A retrieval ablation (BM25, vector, weighted hybrid, two rerankers, candidate-pool and top-k sweeps)
  that sets the app's defaults, including per-tool settings.
- Token-aware pacing in the agent evaluation, a second free model as the RAGAS judge, and a resumable
  run that keeps its answers if the free daily quota runs out.
- Facility-line pricing and an outlier floor for non-dollar values in dollar columns.
- A Docker smoke test and a real pgvector test in CI.

## Limitations

- Prices are facility charges; physician, anesthesia and pathology fees are billed separately.
- Negotiated rates are contract rates, not a quote. Plan names in hospital files rarely match employer
  plan names, so estimates use the insurer's PPO contracts as a proxy.
- Some hospitals publish no gross charge or cash price for some codes, so those fields stay empty.
- Plan terms come from the two-tier SBC layout. Three-tier layouts (such as UT SELECT) and per-day
  copay maximums are not modeled, and HealthSelect's separate coinsurance limit is not applied.
- The daily limit is stored on the app's local disk, so it resets if the app restarts.

## Repository layout

```
config/           hospitals, plans, 139-code catalog
scripts/          ingest.py, fetch_plans.py, build_index.py
src/hpf/ingest    discovery, resumable download, streaming parsers, normalization
src/hpf/pricedb.py price queries (DuckDB over Parquet)
src/hpf/tools.py   the six tools shared by the agent and the MCP server
src/hpf/codes     plain words to billing codes
src/hpf/rag       chunking, embeddings, hybrid retrieval, reranking, plan terms, estimator
src/hpf/agent     LangGraph graph, guardrails, daily limit, rule-based fallback
src/hpf/api       FastAPI app and chat UI
demo/             Streamlit demo for Streamlit Community Cloud
src/hpf/mcp_server.py
eval/             gold sets, evaluation scripts, results
infra/terraform   AWS reference stack (App Runner, RDS with pgvector, S3); validated in CI, never applied
```
