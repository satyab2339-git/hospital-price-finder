"""Render eval/results/*.json as Markdown tables (eval/results/RESULTS.md), used in the README."""
from __future__ import annotations

import json

from common import RESULTS


def table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join("–" if v is None else str(v) for v in r) + " |" for r in rows]
    return "\n".join(out)


def pct(v):
    return None if v is None else f"{v * 100:.1f}%"


def main() -> int:
    md = ["# Evaluation results", ""]
    off = RESULTS / "offline.json"
    if off.exists():
        o = json.loads(off.read_text())
        md += [f"Embedder `{o['embedder']}`, reranker `{o['reranker']}`. Runtime {o['runtime_s']} s on a GitHub-hosted CPU runner.", ""]
        p = o["prices"]
        md += ["## Price lookups (gold answers computed by SQL)", "",
               table(["Check", "Result"], [
                   ["Questions", p["n"]],
                   ["Price tool matches SQL gold", pct(p["tool_accuracy"])],
                   ["Rule-based answer correct, end to end", pct(p["baseline_answer_accuracy"])],
                   ["Plain words mapped to the right code", pct(p["baseline_code_mapping_accuracy"])],
                   ["Price tool latency p50 / p95", f"{p['tool_latency']['p50_ms']} / {p['tool_latency']['p95_ms']} ms"]]), ""]
        c = o["codes"]
        md += ["## Code search (plain words to CPT / HCPCS / DRG)", "",
               table(["Method", "Top-1", "Top-3", "p50 latency"],
                     [[m, pct(c[m]["top1"]), pct(c[m]["top3"]), f"{c[m]['latency']['p50_ms']} ms"]
                      for m in c if m != "n"]), ""]
        r = o["retrieval"]
        md += [f"## Plan-document retrieval ({r['cases']} questions over {len(r['plans'])} plans)", "",
               table(["Config", "Hit@1", "Hit@3", "Hit@5", "MRR@10", "p50 latency"],
                     [[n, pct(v["hit@1"]), pct(v["hit@3"]), pct(v["hit@5"]), v["mrr@10"],
                       f"{v['latency']['p50_ms']} ms" if v.get("latency") else "not timed"]
                      for n, v in r["configs"].items()]), "",
               f"Best config: `{r['best_config']}`. Top-k sweep (hit@k): " +
               ", ".join(f"k={k}: {pct(v)}" for k, v in r["topk_sweep"].items()) + f". Chosen k = {r['chosen_k']}.", ""]
        for model, pool in (r.get("rerank_candidates_hit@3") or {}).items():
            md += [f"Candidate pool for `{model}` (hybrid + rerank, hit@3): " +
                   ", ".join(f"{k} candidates: {pct(v)}" for k, v in pool.items()), ""]
        t = o["plan_terms"]
        md += ["## Plan-term extraction vs. values read by hand from the PDFs", "",
               table(["Retrieval", "Deductible / OOP max", "Copay, coinsurance, deductible rule", "Cited page correct"],
                     [[k, pct(v["deductible_oop_accuracy"]), pct(v["cost_share_field_accuracy"]),
                       pct(v["citation_page_accuracy"])] for k, v in t.items()]), ""]
        e = o["estimates"]
        md += [f"Out-of-pocket estimate latency: p50 {e['latency']['p50_ms']} ms, p95 {e['latency']['p95_ms']} ms "
               f"({e['with_result']} of {e['estimates']} hospital and plan pairs had a negotiated rate).", ""]
    ag = RESULTS / "agent.json"
    if ag.exists():
        a = json.loads(ag.read_text())
        md += [f"## LLM agent ({a['model']}, tools over {a['tools_via'].upper()}, {a['questions']} questions)", "",
               table(["Metric", "LLM agent", "Rule-based baseline"], [
                   ["Price answers correct", pct(a["accuracy"]["price"]), pct(a["baseline_accuracy"]["price"])],
                   ["Out-of-pocket answers correct", pct(a["accuracy"]["out_of_pocket"]),
                    pct(a["baseline_accuracy"]["out_of_pocket"])],
                   ["Answers with a citation", pct(a["citation_rate"]), None],
                   ["Guardrail rewrote an answer", pct(a["guardrail_retry_rate"]), None],
                   ["Hit the tool-call budget", pct(a.get("tool_budget_hit_rate")), None],
                   ["Questions that errored", len(a.get("errors", [])), None],
                   ["Latency p50 / p95", f"{a['latency']['p50_ms'] / 1000:.1f} / {a['latency']['p95_ms'] / 1000:.1f} s", None],
                   ["LLM calls per question", a["avg_llm_calls"], None],
                   ["Tokens per question (in / out)", f"{a['avg_tokens']['input']} / {a['avg_tokens']['output']}", None],
                   ["Cost per question", "$0 (free tier); paid-tier equivalent $" +
                    str(a["cost_per_question_usd"]["paid_tier_equivalent"]), None]]), ""]
        if a.get("answers_kept_from_earlier_run"):
            md += [f"This run resumed an earlier one: {a['answers_kept_from_earlier_run']} answers come from the earlier "
                   "run and the rest were asked again.", ""]
        if a.get("stopped_early"):
            md += [f"The run stopped after {a['questions']} of {a.get('questions_planned', '?')} questions "
                   "(free-tier limit); rerun with resume to finish.", ""]
        if a.get("ragas") and "error" not in a["ragas"]:
            md += ["RAGAS (" + str(a["ragas"].get("n")) + " plan answers): " +
                   ", ".join(f"{k} {v}" for k, v in a["ragas"].items() if k != "n"), ""]
        elif a.get("ragas"):
            md += [f"RAGAS did not complete: {a['ragas']['error']}", ""]
    (RESULTS / "RESULTS.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
