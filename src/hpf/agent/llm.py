"""Free-tier chat model: Groq (GPT-OSS 120B) or Google Gemini, chosen by which key is set."""
from __future__ import annotations

import os

# USD per 1M tokens on the providers' *paid* tiers, used only to report what a question would cost
# at scale. The demo itself runs on the free tier and costs $0.
PAID_PRICE_PER_M = {
    "openai/gpt-oss-120b": (0.33, 0.71),  # Groq model page, December 2026
    "gemini-2.5-flash": (0.30, 2.50),
}


def provider() -> str | None:
    if os.environ.get("GROQ_API_KEY"):
        return "groq"
    if os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    return None


def model_name(model: str | None = None) -> str | None:
    p = provider()
    if p == "groq":
        return model or os.environ.get("HPF_GROQ_MODEL", "openai/gpt-oss-120b")
    if p == "gemini":
        return model or os.environ.get("HPF_GEMINI_MODEL", "gemini-2.5-flash")
    return None


def get_chat_model(model: str | None = None):
    p = provider()
    if p == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=model_name(model), temperature=0, max_retries=1, timeout=60)
    if p == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        return ChatGoogleGenerativeAI(model=model_name(None if model and model.startswith("openai/") else model), temperature=0, google_api_key=key, max_retries=1)
    return None


def is_quota_error(e: Exception) -> bool:
    s = f"{type(e).__name__} {e}".lower()
    return any(w in s for w in ("rate limit", "ratelimit", "429", "quota", "resource_exhausted", "too many requests"))


def paid_cost_usd(model: str | None, in_tok: int, out_tok: int) -> float | None:
    if model not in PAID_PRICE_PER_M:
        return None
    pi, po = PAID_PRICE_PER_M[model]
    return round((in_tok * pi + out_tok * po) / 1e6, 6)
