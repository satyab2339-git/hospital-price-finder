"""Evaluation that needs no LLM: price lookups vs SQL gold, code mapping, plan-document retrieval
(BM25 vs vector vs hybrid, rerank on vs off, top-k sweep), plan-term extraction vs hand-read gold,
and latency. Writes eval/results/offline.json.

    HPF_EMBEDDER=bge python eval/run_offline.py          # real models (CI)
    HPF_EMBEDDER=hash python eval/run_offline.py --quick # offline smoke run
"""
from __future__ import annotations

import argparse
import csv
import faulthandler
import json
import os
import re
import time

import duckdb
import yaml

from common import GOLD, RESULTS, Timer, lat, mentions_amount, write
from hpf import config, tools
from hpf.agent import fallback
from hpf.codes.search import get_code_search
from hpf.rag.benefits import parse_amount_for_individual, parse_cost_share, plan_terms
from hpf.rag.embed import get_embedder, get_reranker
from hpf.rag.retriever import get_retriever

HOSPITAL_NAMES = {h["id"]: h["name"] for h in config.hospitals()}


# ----------------------------------------------------------------------------------- prices
def eval_prices() -> dict:
    gold = yaml.safe_load((GOLD / "price_questions.yaml").read_text())["questions"]
    con = duckdb.connect()
    con.execute(f"CREATE VIEW prices AS SELECT * FROM read_parquet('{config.PRICES_PARQUET}')")
    tool_ok, base_ok, base_code_ok, by_type, t_tool, t_base, fails = 0, 0, 0, {}, [], [], []
    for q in gold:
        exp = con.execute(q["sql"]).fetchone()[0]
        with Timer() as t:
            if q["type"] == "cheapest_cash":
                res = tools.get_hospital_prices(q["code"])["results"]
                cash = [r for r in res if r["cash_price"] is not None]
                got = min(cash, key=lambda r: r["cash_price"])["hospital_id"] if cash else None
            else:
                res = tools.get_hospital_prices(q["code"], payer=q.get("payer"), hospitals=[q["hospital"]])["results"]
                key = "cash_price" if q["type"] == "cash_price" else "payer_negotiated_median"
                got = res[0][key] if res else None
        t_tool.append(t.ms)
        ok = got == exp if q["type"] == "cheapest_cash" else (got is not None and abs(got - exp) < 0.011)
        tool_ok += ok
        # rule-based baseline, end to end from the question text
        with Timer() as t:
            ans = fallback.answer(q["question"])
        t_base.append(t.ms)
        text = ans["answer"]
        code_hit = f"code {q['code']}" in text
        base_code_ok += code_hit
        if q["type"] == "cheapest_cash":
            first = re.search(r"^- (.+?):", text, re.M)
            bok = bool(first) and first.group(1) == HOSPITAL_NAMES.get(exp)
        else:
            bok = mentions_amount(text, exp, tol=0.0001)
        base_ok += bok
        d = by_type.setdefault(q["type"], {"n": 0, "tool": 0, "baseline": 0})
        d["n"] += 1
        d["tool"] += ok
        d["baseline"] += bok
        if not ok:
            fails.append({"id": q["id"], "expected": exp, "got": got})
    n = len(gold)
    return {"n": n, "tool_accuracy": round(tool_ok / n, 3), "baseline_answer_accuracy": round(base_ok / n, 3),
            "baseline_code_mapping_accuracy": round(base_code_ok / n, 3), "by_type": by_type,
            "tool_latency": lat(t_tool), "baseline_latency": lat(t_base), "tool_failures": fails[:10]}


# ----------------------------------------------------------------------------------- codes
def eval_codes() -> dict:
    rows = list(csv.DictReader(open(GOLD / "code_queries.csv")))
    cs = get_code_search()
    out = {"n": len(rows)}
    for name, mode, w in (("bm25", "bm25", 1.0), ("vector", "vector", 1.0), ("hybrid", "hybrid", 1.0),
                          ("hybrid (BM25 weight 0.5)", "hybrid", 0.5), ("hybrid (BM25 weight 0.25)", "hybrid", 0.25),
                          ("app", None, None)):
        top1 = top3 = 0
        ms = []
        for r in rows:
            ok = set(r["acceptable_codes"].split("|"))
            with Timer() as t:
                got = [m["code"] for m in cs.search(r["query"], k=3, mode=mode, bm25_weight=w)]
            ms.append(t.ms)
            top1 += bool(got) and got[0] in ok
            top3 += bool(ok & set(got))
        out[name] = {"top1": round(top1 / len(rows), 3), "top3": round(top3 / len(rows), 3), "latency": lat(ms)}
    return out


# ----------------------------------------------------------------------------------- retrieval
def _relevant(chunk: dict, rx: re.Pattern) -> bool:
    f = chunk.get("fields", {})
    key = " ".join(str(f.get(k, "")) for k in ("question", "service", "event"))
    if chunk["kind"] == "prose":
        key = chunk["text"][:200]
    return bool(rx.search(key))


class CachedReranker:
    """Remembers cross-encoder scores for (query, chunk) pairs. The six retrieval configurations
    and the candidate-pool sweep rerank largely the same pairs, so scoring each pair once keeps the
    evaluation inside the CI time budget. Latency is measured separately, without this cache."""

    def __init__(self, inner):
        self.inner, self.name, self.cache = inner, inner.name, {}

    def score(self, query: str, docs: list[str]) -> list[float]:
        todo = [d for d in dict.fromkeys(docs) if (query, d) not in self.cache]
        if todo:
            for d, s in zip(todo, self.inner.score(query, todo)):
                self.cache[(query, d)] = s
        return [self.cache[(query, d)] for d in docs]


def _short(model: str) -> str:
    return model.split("/")[-1]


def eval_retrieval(quick: bool = False) -> dict:
    """BM25 vs vector vs hybrid, each without and with each reranker in HPF_EVAL_RERANKERS
    (default: the configured one), plus a top-k sweep and a candidate-pool sweep."""
    r = get_retriever()
    default_reranker = r.reranker
    names = [n.strip() for n in os.environ.get("HPF_EVAL_RERANKERS", "").split(",") if n.strip()]
    if names == ["none"]:
        rerankers = []
    else:
        rerankers = [get_reranker(n) for n in names] if names else [default_reranker]
    qs = yaml.safe_load((GOLD / "rag_questions.yaml").read_text())["questions"]
    plans = sorted({c["plan_id"] for c in r.chunks})
    cases = []
    for pid in plans:
        for q in qs:
            rx = re.compile(q["relevant"], re.I)
            rel = {i for i, c in enumerate(r.chunks) if c["plan_id"] == pid and _relevant(c, rx)}
            if rel:
                cases.append((pid, q["q"], rel))
    if quick:
        cases = cases[:30]
    idx = {id(c): i for i, c in enumerate(r.chunks)}
    # latency is timed on one case per question with real, uncached models
    timing_cases = list({q: (pid, q, rel) for pid, q, rel in cases}.values())
    out = {"cases": len(cases), "plans": plans, "latency_cases": len(timing_cases),
           "rerankers": [x.name for x in rerankers], "configs": {}, "rerank_candidates_hit@3": {}}
    ranks_store = {}

    def run(name: str, mode: str, rerank: bool, timed: bool, w: float = 1.0) -> None:
        ms = []
        if timed:
            for pid, q, _ in timing_cases:
                with Timer() as t:
                    r.retrieve(q, plan_id=pid, k=10, mode=mode, rerank=rerank, candidates=20, bm25_weight=w)
                ms.append(t.ms)
        t0, ranks = time.time(), []
        for pid, q, rel in cases:
            hits = r.retrieve(q, plan_id=pid, k=10, mode=mode, rerank=rerank, candidates=20, bm25_weight=w)
            order = [idx[id(h.chunk)] for h in hits]
            ranks.append(next((n + 1 for n, i in enumerate(order) if i in rel), None))
        print(f"{name}: {len(cases)} cases in {time.time() - t0:.1f}s", flush=True)
        ranks_store[name] = ranks
        out["configs"][name] = {
            **{f"hit@{k}": round(sum(1 for x in ranks if x and x <= k) / len(ranks), 3) for k in (1, 3, 5)},
            "mrr@10": round(sum(1 / x for x in ranks if x) / len(ranks), 3),
            "reranker": None, "latency": lat(ms) if ms else None}

    for mode in ("bm25", "vector", "hybrid"):
        run(mode, mode, False, timed=True)
    for w in (0.5, 0.25, 0.1):  # weighted RRF: BM25 counts w, vector counts 1
        run(f"hybrid (BM25 weight {w})", "hybrid", False, timed=False, w=w)
    for rk in rerankers:
        label = "" if len(rerankers) == 1 else f" ({_short(rk.name)})"
        r._reranker = rk
        run(f"hybrid+rerank{label}", "hybrid", True, timed=True)  # timed uncached: the app's config
        r._reranker = CachedReranker(rk)
        for mode in ("bm25", "vector"):
            run(f"{mode}+rerank{label}", mode, True, timed=False)
        for n in out["configs"]:
            if n.endswith(f"+rerank{label}"):
                out["configs"][n]["reranker"] = rk.name
        if not quick:
            pool = {}
            for n_c in (10, 20, 40):
                hits_at3 = 0
                for pid, q, rel in cases:
                    hits = r.retrieve(q, plan_id=pid, k=3, mode="hybrid", rerank=True, candidates=n_c)
                    hits_at3 += any(idx[id(h.chunk)] in rel for h in hits)
                pool[n_c] = round(hits_at3 / len(cases), 3)
            out["rerank_candidates_hit@3"][rk.name] = pool
        print(f"{rk.name}: done", flush=True)
    r._reranker = default_reranker
    best = max(out["configs"], key=lambda n: (out["configs"][n]["mrr@10"], out["configs"][n]["hit@3"]))
    sweep = {k: round(sum(1 for x in ranks_store[best] if x and x <= k) / len(cases), 3) for k in range(1, 9)}
    top = max(sweep.values())
    out["best_config"] = best
    out["topk_sweep"] = sweep
    out["chosen_k"] = min(k for k, v in sweep.items() if v >= top - 0.02)
    return out


def eval_plan_terms() -> dict:
    g = yaml.safe_load((GOLD / "plan_terms.yaml").read_text())
    r = get_retriever()
    have = {c["plan_id"] for c in r.chunks}
    out = {}
    configs = [("app", {}), ("hybrid", {"mode": "hybrid", "rerank": False}),
               ("hybrid+rerank", {"mode": "hybrid", "rerank": True}), ("vector", {"mode": "vector", "rerank": False}),
               ("vector+rerank", {"mode": "vector", "rerank": True})]
    for label, kw in configs:
        fields_ok = fields_n = amounts_ok = amounts_n = pages_ok = 0
        misses = []
        for pid, gp in g["plans"].items():
            if pid not in have:
                continue
            for name, q in (("deductible", "What is the overall deductible?"),
                            ("oop_max", "What is the out-of-pocket limit for this plan?")):
                hits = r.retrieve(q, plan_id=pid, k=4, **kw)
                h = next((h for h in hits if h.chunk["kind"] == "question"), hits[0] if hits else None)
                v = parse_amount_for_individual(h.chunk["fields"].get("answer", h.chunk["text"])) if h else None
                amounts_n += 1
                amounts_ok += v == gp[name]
                if v != gp[name]:
                    misses.append({"plan": pid, "field": name, "expected": gp[name], "got": v})
            for svc, exp in gp["services"].items():
                t = plan_terms(r, pid, g["service_queries"][svc], **kw)
                cs = t.cost_share or parse_cost_share("")
                got = {"copay": cs.copay, "coinsurance": cs.coinsurance, "deductible_applies": cs.deductible_applies}
                for k in ("copay", "coinsurance", "deductible_applies"):
                    if exp.get(k) is None and k == "deductible_applies":
                        continue
                    fields_n += 1
                    good = got[k] == exp.get(k)
                    fields_ok += good
                    if not good:
                        misses.append({"plan": pid, "service": svc, "field": k, "expected": exp.get(k), "got": got[k],
                                       "row": t.service})
                pages_ok += bool(t.service_cite) and t.service_cite.endswith(f"page {exp['page']}")
        out[label] = {
            "deductible_oop_accuracy": round(amounts_ok / max(amounts_n, 1), 3),
            "cost_share_field_accuracy": round(fields_ok / max(fields_n, 1), 3),
            "citation_page_accuracy": round(pages_ok / max(sum(len(p["services"]) for k, p in g["plans"].items()
                                                                if k in have), 1), 3),
            "fields_checked": fields_n + amounts_n, "misses": misses[:15]}
    return out


# ----------------------------------------------------------------------------------- latency
def eval_estimates() -> dict:
    ms = []
    ok = 0
    cases = [("73721", "bumc"), ("70450", "utsw"), ("45378", "methodist_dallas"), ("47562", "thr_dallas"),
             ("66984", "medical_city_dallas"), ("93306", "parkland")]
    plans = [p["id"] for p in config.plans() if (config.PLANS_DIR / f"{p['id']}.pdf").exists()]
    for code, hid in cases:
        for pid in plans:
            with Timer() as t:
                e = tools.estimate_out_of_pocket(code, hid, pid)
            ms.append(t.ms)
            ok += "estimate" in e
    return {"estimates": len(ms), "with_result": ok, "latency": lat(ms)}


SECTIONS = ("prices", "codes", "retrieval", "plan_terms", "estimates")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", choices=SECTIONS, action="append",
                    help="run only these sections and merge them into an existing offline.json")
    args = ap.parse_args()
    if os.environ.get("HPF_EVAL_WATCHDOG"):  # print every thread's stack if a section runs long
        faulthandler.dump_traceback_later(int(os.environ["HPF_EVAL_WATCHDOG"]), repeat=True)
    fns = {"prices": eval_prices, "codes": eval_codes, "retrieval": lambda: eval_retrieval(args.quick),
           "plan_terms": eval_plan_terms, "estimates": eval_estimates}
    path = RESULTS / "offline.json"
    res = json.loads(path.read_text()) if args.only and path.exists() else {}
    res.update({"embedder": get_embedder().name, "reranker": get_retriever().reranker.name})
    runtimes = res.setdefault("section_runtime_s", {})
    for name in args.only or SECTIONS:
        t = time.time()
        res[name] = fns[name]()
        runtimes[name] = round(time.time() - t, 1)
        print(f"{name}: done in {runtimes[name]}s", flush=True)
    res["runtime_s"] = round(sum(runtimes.values()), 1)
    p = write("offline.json", res)
    print(p.read_text()[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
