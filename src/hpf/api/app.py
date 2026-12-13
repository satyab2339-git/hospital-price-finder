"""FastAPI app: chat endpoint (LangGraph agent over MCP tools) plus direct price/plan endpoints
and a small static chat UI. Runs on a free Hugging Face Space (Docker, port 7860).

    uvicorn hpf.api.app:app --port 7860
"""
from __future__ import annotations

import hashlib
import logging
import os
import time
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from .. import config, tools
from ..agent import fallback
from ..agent.graph import Agent, direct_tools, mcp_tools_session
from ..agent.limits import LIMIT_MESSAGE, DailyLimiter
from ..agent.llm import is_quota_error, model_name, provider
from ..codes.search import get_code_search
from ..pricedb import get_db
from ..rag.retriever import get_retriever

log = logging.getLogger("hpf.api")
STATIC = Path(__file__).parent / "static"
limiter = DailyLimiter()
STATE: dict = {"agent": None, "tools_via": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.perf_counter()
    get_db()
    get_code_search()
    get_retriever()
    async with AsyncExitStack() as stack:
        if provider():
            lc_tools, via = None, "direct"
            if os.environ.get("HPF_TOOLS_VIA_MCP", "1") != "0":
                try:
                    lc_tools = await stack.enter_async_context(await mcp_tools_session())
                    via = "mcp"
                except Exception as e:  # keep serving with in-process tools
                    log.warning("MCP session failed (%s); using in-process tools", e)
            STATE["agent"] = Agent(lc_tools or direct_tools())
            STATE["tools_via"] = via
        STATE["startup_s"] = round(time.perf_counter() - t0, 1)
        yield
    STATE["agent"] = None


app = FastAPI(title="Dallas Hospital Price Finder", lifespan=lifespan)


class Turn(BaseModel):
    role: str
    content: str


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    plan_id: str | None = None
    session_id: str | None = None
    history: list[Turn] = Field(default_factory=list, max_length=12)


def _client(request: Request) -> str:
    ip = request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (
        request.client.host if request.client else "anon")
    return hashlib.sha256(ip.encode()).hexdigest()[:16]


def _rules(body: ChatIn, note: str | None = None) -> dict:
    r = fallback.answer(body.message, plan_id=body.plan_id)
    r.pop("tool_results", None)
    if note:
        r["answer"] = note + "\n\n" + r["answer"]
    return r


@app.post("/api/chat")
async def chat(body: ChatIn, request: Request) -> dict:
    if body.plan_id and not any(p["id"] == body.plan_id for p in config.plans()):
        raise HTTPException(400, "unknown plan_id")
    agent: Agent | None = STATE["agent"]
    if agent is None:
        return _rules(body) | {"limit": limiter.status()}
    ok, usage = limiter.try_acquire(_client(request))
    if not ok:
        return _rules(body, LIMIT_MESSAGE) | {"mode": "rules", "limit": usage}
    history = [HumanMessage(t.content) if t.role == "user" else AIMessage(t.content) for t in body.history[-8:]]
    try:
        r = await agent.aask(body.message, plan_id=body.plan_id, history=history, session_id=body.session_id)
    except Exception as e:
        if is_quota_error(e):
            limiter.mark_provider_exhausted()
            return _rules(body, LIMIT_MESSAGE) | {"mode": "rules", "limit": limiter.status()}
        log.exception("agent failed")
        return _rules(body, "The AI assistant hit an error, so here is the direct lookup instead.") | {
            "mode": "rules"}
    r.pop("tool_results", None)
    return r | {"mode": "agent", "limit": usage}


@app.get("/api/hospitals")
def hospitals() -> dict:
    return tools.list_hospitals()


@app.get("/api/plans")
def plans() -> dict:
    return tools.list_plans()


@app.get("/api/codes/search")
def code_search(q: str = Query(min_length=2, max_length=200), k: int = Query(5, ge=1, le=20)) -> dict:
    return tools.search_procedure_codes(q, k=k)


@app.get("/api/prices")
def prices(code: str, payer: str | None = None, hospitals: list[str] | None = Query(None)) -> dict:
    return tools.get_hospital_prices(code, payer=payer, hospitals=hospitals)


@app.get("/api/estimate")
def estimate(code: str, hospital: str, plan_id: str, deductible_paid: float = Query(0, ge=0)) -> dict:
    return tools.estimate_out_of_pocket(code, hospital, plan_id, deductible_already_paid=deductible_paid)


@app.get("/api/usage")
def usage() -> dict:
    return limiter.status() | {"llm": model_name(), "agent": STATE["agent"] is not None,
                               "tools_via": STATE["tools_via"]}


@app.get("/health")
def health() -> dict:
    return {"ok": True, "db": get_db().stats(), "startup_s": STATE.get("startup_s"), "llm": provider()}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
