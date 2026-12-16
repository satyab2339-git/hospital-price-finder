"""Free public demo on Streamlit Community Cloud.

Hugging Face now asks for a paid plan to host Docker and Gradio Spaces, so the free demo runs here.
It uses the same agent, tools, guardrails and daily limit as the FastAPI app; the tools run
in-process (the FastAPI app and `python -m hpf.mcp_server` serve them over MCP).
Set GROQ_API_KEY (or GEMINI_API_KEY) in the app's Secrets; without one, answers come from the
rule-based lookup.
"""
from __future__ import annotations

import hashlib
import os
import sys
import uuid
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)
for name in ("GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY",
             "LANGFUSE_HOST", "HPF_DAILY_LIMIT", "HPF_PER_CLIENT_LIMIT"):
    try:
        if name in st.secrets and not os.environ.get(name):
            os.environ[name] = str(st.secrets[name])
    except Exception:  # no secrets file (local run or tests)
        break
os.environ.setdefault("HPF_TOOLS_VIA_MCP", "0")

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

from hpf import config, tools  # noqa: E402
from hpf.agent import fallback  # noqa: E402
from hpf.agent.limits import LIMIT_MESSAGE, DailyLimiter  # noqa: E402
from hpf.agent.llm import is_quota_error, model_name, provider  # noqa: E402

st.set_page_config(page_title="Dallas Hospital Price Finder", page_icon="🏥", layout="wide")


@st.cache_resource(show_spinner="Loading the price data and search models...")
def load():
    from hpf.codes.search import get_code_search
    from hpf.pricedb import get_db
    from hpf.rag.retriever import get_retriever
    get_db()
    get_code_search()
    get_retriever()
    agent = None
    if provider():
        from hpf.agent.graph import Agent, direct_tools
        agent = Agent(direct_tools())
    return agent, DailyLimiter()


def client_id() -> str:
    try:
        ip = (st.context.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
    except Exception:
        ip = ""
    key = ip or st.session_state.setdefault("sid", uuid.uuid4().hex)
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def rules_answer(q: str, plan_id: str | None, note: str | None = None) -> dict:
    r = fallback.answer(q, plan_id=plan_id)
    if note:
        r["answer"] = note + "\n\n" + r["answer"]
    return r | {"mode": "rules"}


def ask(q: str, plan_id: str | None, history: list[dict]) -> dict:
    agent, limiter = load()
    if agent is None:
        return rules_answer(q, plan_id)
    ok, _ = limiter.try_acquire(client_id())
    if not ok:
        return rules_answer(q, plan_id, LIMIT_MESSAGE)
    msgs = [HumanMessage(t["content"]) if t["role"] == "user" else AIMessage(t["content"]) for t in history[-8:]]
    try:
        return agent.ask(q, plan_id=plan_id, history=msgs, session_id=st.session_state.get("sid")) | {"mode": "agent"}
    except Exception as e:
        if is_quota_error(e):
            limiter.mark_provider_exhausted()
            return rules_answer(q, plan_id, LIMIT_MESSAGE)
        return rules_answer(q, plan_id, "The AI assistant hit an error, so here is the direct lookup instead.")


@st.cache_data
def top_payers(n: int = 25) -> list[str]:
    from hpf.pricedb import get_db
    return [r["payer"] for r in get_db().payers()[:n]]


def show_answer(r: dict) -> None:
    st.markdown(r["answer"])
    label = "AI agent" if r.get("mode") == "agent" else "Direct lookup (no AI)"
    cites = r.get("citations") or []
    with st.expander(f"{label} · {len(cites)} source{'s' if len(cites) != 1 else ''}"):
        for c in cites:
            st.markdown(f"- {c}")
        if r.get("mode") == "agent" and r.get("usage"):
            u = r["usage"]
            st.caption(f"{u['llm_calls']} LLM calls, tools: {', '.join(u['tools_called']) or 'none'}, "
                       f"{r.get('latency_s', 0)} s")


plans = config.plans()
with st.sidebar:
    st.header("Your plan")
    plan_names = ["No plan selected"] + [p["name"] for p in plans]
    pick = st.selectbox("Plan", plan_names, help="Pick a plan to get an out-of-pocket estimate.")
    plan_id = None if pick == plan_names[0] else plans[plan_names.index(pick) - 1]["id"]
    st.markdown("**Hospitals:** " + ", ".join(h["name"] for h in config.hospitals()))
    agent, limiter = load()
    s = limiter.status()
    st.caption(f"Model: {model_name() if agent else 'none (rule-based answers)'}. "
               f"AI answers left today: {s['remaining_today']} of {s['daily_limit']}.")
    st.caption("Prices are facility charges from each hospital's published price file. Doctor fees are billed "
               "separately. This is not medical advice.")

st.title("Dallas Hospital Price Finder")
chat_tab, browse_tab = st.tabs(["Ask", "Browse prices"])

with chat_tab:
    st.caption('Try "What does a knee MRI cost at Parkland?" or, with a plan picked, '
               '"What would I pay for a colonoscopy at Baylor?"')
    history = st.session_state.setdefault("history", [])
    for turn in history:
        with st.chat_message(turn["role"]):
            show_answer(turn["result"]) if turn["role"] == "assistant" else st.markdown(turn["content"])
    if q := st.chat_input("Ask about a procedure, a hospital or your plan"):
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"), st.spinner("Looking it up..."):
            r = ask(q, plan_id, history)
            show_answer(r)
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": r["answer"], "result": r}]

with browse_tab:
    term = st.text_input("Procedure", placeholder="knee MRI, colonoscopy, 73721...")
    if term:
        matches = tools.search_procedure_codes(term, k=5)["matches"]
        if not matches:
            st.info("No matching procedure.")
        else:
            opts = [f"{m['code']} · {m['name']}" for m in matches]
            chosen = matches[opts.index(st.selectbox("Closest billing codes", opts))]
            payer = st.selectbox("Insurer (optional)", [""] + top_payers()) or None
            res = tools.get_hospital_prices(chosen["code"], payer=payer)
            rows = [{"Hospital": r["hospital"], "Cash price": r.get("cash_price"), "Gross charge": r.get("gross_charge"),
                     "Negotiated median": r.get("payer_negotiated_median"),
                     "Source": r.get("payer_citation") or r["citation"]} for r in res.get("results", [])]
            st.dataframe(rows, hide_index=True, use_container_width=True,
                         column_config={k: st.column_config.NumberColumn(format="$%.2f")
                                        for k in ("Cash price", "Gross charge", "Negotiated median")})
