"""Download the public Summary of Benefits and Coverage PDFs listed in config/plans.yaml."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import httpx  # noqa: E402

from hpf import config  # noqa: E402
from hpf.ingest.discover import UA  # noqa: E402
from hpf.ingest.download import _safe_url  # noqa: E402


def main() -> int:
    config.PLANS_DIR.mkdir(parents=True, exist_ok=True)
    report = []
    with httpx.Client(follow_redirects=True, timeout=120, headers={"User-Agent": UA}) as c:
        for p in config.plans():
            dest = config.PLANS_DIR / f"{p['id']}.pdf"
            try:
                r = c.get(_safe_url(p["url"]))
                r.raise_for_status()
                if not r.content.startswith(b"%PDF"):
                    raise ValueError(f"not a PDF (content-type {r.headers.get('content-type')})")
                dest.write_bytes(r.content)
                report.append({"id": p["id"], "status": "ok", "bytes": len(r.content)})
            except Exception as e:
                report.append({"id": p["id"], "status": "error", "error": str(e)[:300]})
            print(report[-1])
    (config.PLANS_DIR / "fetch_report.json").write_text(json.dumps(report, indent=2))
    return 0 if any(r["status"] == "ok" for r in report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
