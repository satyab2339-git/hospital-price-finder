"""End-to-end evaluation of the LangGraph agent (needs a free LLM key: GROQ_API_KEY or GOOGLE_API_KEY).

- Price questions (SQL gold) and out-of-pocket questions (gold = the deterministic estimator):
  answer accuracy, citation rate, guardrail retries, latency, tokens and what each question would
  cost on the provider's paid tier. The rule-based baseline answers the same questions.
- Plan-document questions scored with RAGAS (faithfulness, response relevancy, context precision),
  using the same free LLM as judge and bge-small embeddings.
Traces go to Langfuse when LANGFUSE_* keys are set. Writes eval/results/agent.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import time

import duckdb
import yaml

from common import GOLD, RESULTS, lat, mentions_amount, plain_text, write
from hpf import config, tools
from hpf.agent import fallback
from hpf.agent.graph import Agent, direct_tools, mcp_tools_session
from hpf.agent.llm import is_quota_error, model_name, paid_cost_usd, provider

ALIASES = {"parkland": ["parkland"], "utsw": ["ut southwestern", "utsw", "clements"],
           "thr_dallas": ["presbyterian", "texas health"], "bumc": ["baylor"],
           "methodist_dallas": ["methodist"], "medical_city_dallas": ["medical city"]}
PHRASES = {"73721": "a knee MRI", "70450": "a CT scan of the head", "45378": "a diagnostic colonoscopy",
           "47562": "gallbladder removal surgery", "93306": "an echocardiogram", "72148": "a lower back MRI"}


def first_hospital(text: str) -> str | None:
    tl = plain_text(text).lower()
    pos = {hid: min((tl.find(a) for a in al if a in tl), default=10**9) for hid, al in ALIASES.items()}
    hid, p = min(pos.items(), key=lambda x: x[1])
    return hid if p < 10**9 else None


def build_questions(n_price: int, n_oop: int, n_doc: int, seed: int = 1) -> list[dict]:
    rnd = random.Random(seed)
    con = duckdb.connect()
    con.execute(f"CREATE VIEW prices AS SELECT * FROM read_parquet('{config.PRICES_PARQUET}')")
    price = yaml.safe_load((GOLD / "price_questions.yaml").read_text())["questions"]
    rnd.shuffle(price)
    out = []
    for q in price[:n_price]:
        out.append({"kind": "price", "type": q["type"], "question": q["question"], "plan_id": None,
                    "expected": con.execute(q["sql"]).fetchone()[0]})
    plans = [p for p in config.plans() if (config.PLANS_DIR / f"{p['id']}.pdf").exists()]
    hosp = {h["id"]: h["name"] for h in config.hospitals()}
    combos = [(c, h, p) for c in PHRASES for h in hosp for p in plans]
    rnd.shuffle(combos)
    for code, hid, p in combos:
        if sum(1 for x in out if x["kind"] == "oop") >= n_oop:
            break
        e = tools.estimate_out_of_pocket(code, hid, p["id"])
        if "estimate" not in e:
            continue
        out.append({"kind": "oop", "type": "estimate", "plan_id": p["id"], "expected": e["estimate"]["patient_pays"],
                    "question": f"What would I pay for {PHRASES[code]} at {hosp[hid]}? I haven't paid any of my "
                                f"deductible this year."})
    docs = yaml.safe_load((GOLD / "rag_questions.yaml").read_text())["questions"]
    for i in range(n_doc):
        p = plans[i % len(plans)]
        out.append({"kind": "doc", "type": "plan_document", "plan_id": p["id"], "expected": None,
                    "question": docs[(i * 7) % len(docs)]["q"]})
    return out


def score(q: dict, answer: str) -> bool | None:
    if q["expected"] is None:
        return None
    if q["type"] == "cheapest_cash":
        return first_hospital(answer) == q["expected"]
    return mentions_amount(answer, float(q["expected"]))


def contexts(tool_results: list) -> list[str]:
    """Everything the agent's answer could rest on, as short text, so RAGAS judges faithfulness fairly:
    plan passages, the price rows and the plan terms used by an estimate."""
    ctx = []
    for t in tool_results:
        if not isinstance(t, dict):
            continue
        for p in t.get("passages", []):
            ctx.append(f"{p['text']} ({p['citation']})")
        for r in t.get("results", [])[:6]:
            bits = [f"{label} ${r[k]:,.2f}" for k, label in (("cash_price", "cash price"), ("gross_charge", "gross charge"),
                                                             ("payer_negotiated_median", "negotiated median"))
                    if r.get(k) is not None]
            ctx.append(f"{t.get('procedure', '')} (code {t.get('code', '')}) at {r['hospital']}: "
                       + ", ".join(bits) + f" ({r.get('payer_citation') or r['citation']})")
        if t.get("estimate"):
            pt, aa, e = t["plan_terms"], t["allowed_amount"], t["estimate"]
            ctx.append(f"{t['procedure']} (code {t['code']}) at {aa.get('hospital_name', t['hospital_id'])}: "
                       f"negotiated rate ${aa['amount']:,.2f} for {t['payer']} ({aa['citation']})")
            ctx.append(f"{pt['plan_name']}: deductible ${pt['deductible']:,.2f} ({pt['deductible_cite']}); "
                       f"out-of-pocket maximum ${pt['oop_max']:,.2f} ({pt['oop_cite']})")
            if pt.get("service_text"):
                ctx.append(f"{pt['service_text']} ({pt.get('service_cite')})")
            ctx.append(f"Estimate: patient pays ${e['patient_pays']:,.2f}, plan pays ${e['plan_pays']:,.2f}. "
                       + " ".join(e.get("steps", [])))
    return ctx


def run_ragas(samples: list[dict]) -> dict:
    try:
        from langchain_core.embeddings import Embeddings
        from ragas import EvaluationDataset, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import Faithfulness, LLMContextPrecisionWithoutReference, ResponseRelevancy

        from hpf.agent.llm import get_chat_model
        from hpf.rag.embed import get_embedder

        class BgeLC(Embeddings):
            def __init__(self):
                self.e = get_embedder()

            def embed_documents(self, texts):
                return self.e.embed_documents(texts).tolist()

            def embed_query(self, text):
                return self.e.embed_query(text).tolist()

        from ragas.run_config import RunConfig

        ds = EvaluationDataset.from_list([{**s, "retrieved_contexts": s["retrieved_contexts"][:5]}
                                          for s in samples if s["retrieved_contexts"]])
        # The judge runs on a different free model than the agent, so it has its own daily token budget.
        judge = get_chat_model(model=os.environ.get("HPF_RAGAS_MODEL", "openai/gpt-oss-20b"))
        res = evaluate(ds, metrics=[Faithfulness(), ResponseRelevancy(strictness=1), LLMContextPrecisionWithoutReference()],
                       llm=LangchainLLMWrapper(judge), embeddings=LangchainEmbeddingsWrapper(BgeLC()),
                       run_config=RunConfig(max_workers=2, max_retries=6, max_wait=90, timeout=180),
                       show_progress=False, raise_exceptions=False)
        df = res.to_pandas()
        cols = [c for c in df.columns if c not in ("user_input", "response", "retrieved_contexts")]
        return {"n": len(df), **{c: round(float(df[c].mean()), 3) for c in cols if df[c].dtype.kind == "f"}}
    except Exception as e:  # RAGAS is best effort on a free judge with rate limits
        return {"error": f"{type(e).__name__}: {e}"[:300]}


def ragas_from_rows(rows: list[dict]) -> dict:
    return run_ragas([{"user_input": x["question"], "response": x["answer"], "retrieved_contexts": x["contexts"]}
                      for x in rows if x["kind"] in ("doc", "oop") and x["answer"]])


async def main_async(args) -> dict:
    qs = build_questions(args.price, args.oop, args.doc)
    rows_path = RESULTS / "agent_rows.jsonl"
    rows, stopped, prior = [], None, 0
    if args.resume and rows_path.exists():  # carry on from an earlier run that ran out of free quota
        rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
        done = {(x["question"], x["plan_id"]) for x in rows}
        qs = [q for q in qs if (q["question"], q["plan_id"]) not in done]
        prior = len(rows)
        print(f"resuming: {len(rows)} answered, {len(qs)} to go", flush=True)
    else:
        RESULTS.mkdir(parents=True, exist_ok=True)
        rows_path.write_text("")
    async with (await mcp_tools_session()) if args.mcp else _null() as mcp_tools:
        agent = Agent(mcp_tools or direct_tools())
        for i, q in enumerate(qs):
            if stopped:
                break
            err = None
            for attempt in range(3):
                try:
                    r = await agent.aask(q["question"], plan_id=q["plan_id"], session_id=f"eval-{i}")
                    break
                except Exception as e:
                    if is_quota_error(e) and attempt < 2:
                        await asyncio.sleep(30 * (attempt + 1))
                        continue
                    if is_quota_error(e):  # out of free quota: stop and keep what we have
                        stopped = _clean_error(e)
                    else:  # any other failure counts against the agent and the run goes on
                        err = _clean_error(e)
                    r = None
                    break
            if r is None and stopped:
                break
            b = fallback.answer(q["question"], plan_id=q["plan_id"])
            if r is None:
                rows.append({**q, "answer": "", "correct": False if q["expected"] is not None else None,
                             "baseline_correct": score(q, b["answer"]), "cited": False,
                             "retried": False, "error": True, "latency_s": 0.0, "llm_calls": 0, "tools": [],
                             "in_tokens": 0, "out_tokens": 0, "paid_cost_usd": None, "contexts": [],
                             "error_msg": err})
                _append(rows_path, rows[-1])
                continue
            u = r["usage"]
            rows.append({**q, "answer": r["answer"], "correct": score(q, r["answer"]),
                         "baseline_correct": score(q, b["answer"]),
                         "cited": bool(re.search(r"data row \d+|page \d+", r["answer"], re.I)),
                         "retried": bool(r["guard"].get("ungrounded")) or "couldn't verify" in r["answer"],
                         "tool_budget_hit": bool(r["guard"].get("tool_budget_hit")),
                         "rule_fallback": bool(r["guard"].get("recursion_fallback")), "error": False,
                         "latency_s": r["latency_s"], "llm_calls": u["llm_calls"], "tools": u["tools_called"],
                         "tool_calls": u.get("tool_calls", []),
                         "in_tokens": u["input_tokens"], "out_tokens": u["output_tokens"],
                         "paid_cost_usd": paid_cost_usd(model_name(), u["input_tokens"], u["output_tokens"]),
                         "contexts": contexts(r["tool_results"])})
            _append(rows_path, rows[-1])
            print(f"[{i + 1}/{len(qs)}] {q['kind']:5} correct={rows[-1]['correct']} {r['latency_s']}s "
                  f"{u['input_tokens'] + u['output_tokens']} tokens", flush=True)
            # stay under the free tier's tokens-per-minute limit
            budget_s = (u["input_tokens"] + u["output_tokens"]) / args.tpm * 60
            await asyncio.sleep(max(args.sleep, budget_s - r["latency_s"]))

    out = summarize(rows, stopped, args)
    if prior:
        out["answers_kept_from_earlier_run"] = prior
    return out


def _clean_error(e: Exception) -> str:
    """Short error text for the results, without account identifiers the provider puts in messages."""
    return re.sub(r"\borg_[A-Za-z0-9]+", "org_[redacted]", f"{type(e).__name__}: {str(e)[:200]}")


def _append(path, row: dict) -> None:
    with open(path, "a") as fh:  # written as we go, so a stopped run keeps its answers
        fh.write(json.dumps(row, default=str) + "\n")


def summarize(rows: list[dict], stopped: str | None, args) -> dict:
    def acc(kind, key):
        xs = [x[key] for x in rows if x["kind"] == kind and x[key] is not None]
        return round(sum(xs) / len(xs), 3) if xs else None

    ok = [x for x in rows if not x.get("error")]
    priced = [x for x in ok if x["paid_cost_usd"] is not None]
    out = {"provider": provider(), "model": model_name(), "tools_via": "mcp" if args.mcp else "direct",
           "questions": len(rows), "questions_planned": args.price + args.oop + args.doc, "stopped_early": stopped,
           "errors": [{"question": x["question"], "error": x.get("error_msg")} for x in rows if x.get("error")],
           "tool_budget_hit_rate": round(sum(x.get("tool_budget_hit", False) for x in ok) / max(len(ok), 1), 3),
           "rule_fallback_count": sum(x.get("rule_fallback", False) for x in ok),
           "accuracy": {"price": acc("price", "correct"), "out_of_pocket": acc("oop", "correct")},
           "baseline_accuracy": {"price": acc("price", "baseline_correct"),
                                 "out_of_pocket": acc("oop", "baseline_correct")},
           "citation_rate": round(sum(x["cited"] for x in rows) / max(len(rows), 1), 3),
           "guardrail_retry_rate": round(sum(x["retried"] for x in rows) / max(len(rows), 1), 3),
           "latency": lat([x["latency_s"] * 1000 for x in ok]),
           "avg_llm_calls": round(sum(x["llm_calls"] for x in ok) / max(len(ok), 1), 2),
           "avg_tokens": {"input": round(sum(x["in_tokens"] for x in ok) / max(len(ok), 1)),
                          "output": round(sum(x["out_tokens"] for x in ok) / max(len(ok), 1))},
           "cost_per_question_usd": {"free_tier": 0.0,
                                     "paid_tier_equivalent": round(sum(x["paid_cost_usd"] for x in priced) /
                                                                   len(priced), 5) if priced else None}}
    if args.ragas:
        out["ragas"] = ragas_from_rows(rows)
    out["examples"] = [{k: x[k] for k in ("question", "answer", "correct", "expected")} for x in rows[:6]]
    return out


class _null:
    async def __aenter__(self):
        return None

    async def __aexit__(self, *a):
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    # Sized to fit Groq's free daily token limit for one model (about 6K tokens per question).
    ap.add_argument("--price", type=int, default=10)
    ap.add_argument("--oop", type=int, default=8)
    ap.add_argument("--doc", type=int, default=8)
    ap.add_argument("--sleep", type=float, default=float(os.environ.get("HPF_EVAL_SLEEP", "3")))
    ap.add_argument("--tpm", type=float, default=float(os.environ.get("HPF_EVAL_TPM", "7000")),
                    help="tokens per minute to stay under")
    ap.add_argument("--no-mcp", dest="mcp", action="store_false")
    ap.add_argument("--resume", action="store_true",
                    help="keep the answers in agent_rows.jsonl and ask only the questions not yet answered")
    ap.add_argument("--no-ragas", dest="ragas", action="store_false")
    ap.add_argument("--ragas-only", action="store_true",
                    help="re-score the saved answers in agent_rows.jsonl with RAGAS, without asking the agent again")
    args = ap.parse_args()
    if not provider():
        print("No LLM key set (GROQ_API_KEY or GOOGLE_API_KEY); skipping the agent evaluation.")
        return 0
    if args.ragas_only:
        rows = [json.loads(line) for line in (RESULTS / "agent_rows.jsonl").read_text().splitlines() if line.strip()]
        out = json.loads((RESULTS / "agent.json").read_text())
        out["ragas"] = ragas_from_rows(rows)
        print(json.dumps(out["ragas"]))
        write("agent.json", out)
        return 0
    t0 = time.time()
    out = asyncio.run(main_async(args))
    out["runtime_s"] = round(time.time() - t0, 1)
    p = write("agent.json", out)
    print(p.read_text()[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
