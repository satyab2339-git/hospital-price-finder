"""Daily question limit so the free LLM tier is never exceeded (and the demo degrades politely)."""
from __future__ import annotations

import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path

# Groq's free tier allows about 200K tokens a day per model and an agent answer uses about 6K, so
# 30 questions a day stays inside it with room for retries. Past the limit, the app answers with the
# rule-based lookup instead.
DAILY_LIMIT = int(os.environ.get("HPF_DAILY_LIMIT", "30"))
PER_CLIENT_LIMIT = int(os.environ.get("HPF_PER_CLIENT_LIMIT", "8"))
STATE = Path(os.environ.get("HPF_LIMIT_FILE", "/tmp/hpf_usage.json"))

LIMIT_MESSAGE = ("The free AI quota for today is used up, so the chat assistant is resting until midnight UTC. "
                 "You can still look up prices directly with the search box, and they come straight from the hospital files.")


class DailyLimiter:
    def __init__(self, daily: int = DAILY_LIMIT, per_client: int = PER_CLIENT_LIMIT, path: Path = STATE):
        self.daily, self.per_client, self.path = daily, per_client, path
        self._lock = threading.Lock()

    def _load(self) -> dict:
        today = datetime.now(UTC).date().isoformat()
        try:
            s = json.loads(self.path.read_text())
        except Exception:
            s = {}
        if s.get("date") != today:
            s = {"date": today, "total": 0, "clients": {}, "provider_exhausted": False}
        return s

    def try_acquire(self, client: str = "anon") -> tuple[bool, dict]:
        with self._lock:
            s = self._load()
            used = s["clients"].get(client, 0)
            if s.get("provider_exhausted") or s["total"] >= self.daily or used >= self.per_client:
                return False, self._public(s)
            s["total"] += 1
            s["clients"][client] = used + 1
            self.path.write_text(json.dumps(s))
            return True, self._public(s)

    def mark_provider_exhausted(self) -> None:
        with self._lock:
            s = self._load()
            s["provider_exhausted"] = True
            self.path.write_text(json.dumps(s))

    def status(self) -> dict:
        with self._lock:
            return self._public(self._load())

    def _public(self, s: dict) -> dict:
        return {"date": s["date"], "used_today": s["total"], "daily_limit": self.daily,
                "remaining_today": 0 if s.get("provider_exhausted") else max(self.daily - s["total"], 0)}
