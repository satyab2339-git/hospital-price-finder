"""Shared helpers for the evaluation scripts."""
from __future__ import annotations

import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
GOLD = ROOT / "eval" / "gold"
RESULTS = ROOT / "eval" / "results"


def pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, round(p / 100 * (len(xs) - 1))))
    return round(xs[i], 1)


def lat(xs_ms: list[float]) -> dict:
    return {"p50_ms": pct(xs_ms, 50), "p95_ms": pct(xs_ms, 95), "mean_ms": round(statistics.mean(xs_ms), 1) if xs_ms else None,
            "n": len(xs_ms)}


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.ms = (time.perf_counter() - self.t) * 1000


_DASHES = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-"})


def plain_text(text: str) -> str:
    """Fold the typographic spaces and dashes some models emit (e.g. 'UT\\u202fSouthwestern') to ASCII."""
    return re.sub(r"\s+", " ", (text or "").translate(_DASHES))


def amounts_in(text: str) -> list[float]:
    return [float(m.replace(",", "")) for m in re.findall(r"\$\s?([0-9][0-9,]*(?:\.\d{1,2})?)", plain_text(text))]


def mentions_amount(text: str, value: float, tol: float = 0.01) -> bool:
    return any(abs(a - value) <= max(1.0, tol * value) for a in amounts_in(text))


def write(name: str, obj: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    p = RESULTS / name
    p.write_text(json.dumps(obj, indent=2, default=str))
    return p
