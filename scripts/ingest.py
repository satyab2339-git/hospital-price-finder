"""Download every configured hospital file, parse it, and write data/prices.parquet.

Designed to run in GitHub Actions (free runner, full internet). Raw files are deleted after
parsing so the job fits on the runner disk; only normalized rows for catalog codes are kept.

    python scripts/ingest.py               # all hospitals
    python scripts/ingest.py --only bumc   # one hospital
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from hpf import config  # noqa: E402
from hpf.ingest.discover import discover  # noqa: E402
from hpf.ingest.download import download  # noqa: E402
from hpf.ingest.parse import CodeMatcher, parse_file  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ingest")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--keep-raw", action="store_true")
    args = ap.parse_args()

    matcher = CodeMatcher(config.catalog_codes())
    out_dir = config.DATA_DIR / "hospitals"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"generated_at": datetime.now(timezone.utc).isoformat(), "hospitals": []}
    for h in config.hospitals():
        if args.only and h["id"] not in args.only:
            continue
        entry = {"id": h["id"], "name": h["name"]}
        t0 = time.time()
        try:
            url, how = discover(h)
            entry.update(mrf_url=url, discovered_via=how)
            if not url:
                raise RuntimeError("no machine-readable file URL found")
            log.info("%s: downloading %s (via %s)", h["id"], url, how)
            path = download(url, config.RAW_DIR, h["id"])
            entry["download_seconds"] = round(time.time() - t0, 1)
            source_name = url.split("?")[0].rstrip("/").split("/")[-1].replace("%20", " ")
            t1 = time.time()
            df, stats = parse_file(path, h["id"], matcher, source_name)
            entry["parse_seconds"] = round(time.time() - t1, 1)
            entry.update({k: v for k, v in stats.__dict__.items() if k not in {"hospital_id"}})
            df.to_parquet(out_dir / f"{h['id']}.parquet", index=False)
            entry["codes_found"] = int(df["code"].nunique()) if len(df) else 0
            entry["payers_found"] = int(df["payer"].nunique()) if len(df) else 0
            entry["status"] = "ok"
            if not args.keep_raw:
                path.unlink(missing_ok=True)
        except Exception as e:  # keep going: one bad file should not sink the rest
            log.exception("%s failed", h["id"])
            entry.update(status="error", error=f"{type(e).__name__}: {e}"[:500])
        log.info("%s: %s", h["id"], {k: entry.get(k) for k in ("status", "file_bytes", "records_scanned", "rows_kept", "layout")})
        report["hospitals"].append(entry)

    frames = [pd.read_parquet(p) for p in sorted(out_dir.glob("*.parquet"))]
    if frames:
        allp = pd.concat(frames, ignore_index=True)
        allp.to_parquet(config.PRICES_PARQUET, index=False, compression="zstd")
        report["total_rows"] = len(allp)
    ok = [e for e in report["hospitals"] if e.get("status") == "ok"]
    report["total_bytes_parsed"] = sum(e.get("file_bytes", 0) for e in ok)
    report["total_records_scanned"] = sum(e.get("records_scanned", 0) for e in ok)
    prev = config.DATA_DIR / "ingest_report.json"
    if args.only and prev.exists():  # merge partial run into existing report
        old = json.loads(prev.read_text())
        keep = [e for e in old.get("hospitals", []) if e["id"] not in set(args.only)]
        report["hospitals"] = keep + report["hospitals"]
        ok = [e for e in report["hospitals"] if e.get("status") == "ok"]
        report["total_bytes_parsed"] = sum(e.get("file_bytes", 0) for e in ok)
        report["total_records_scanned"] = sum(e.get("records_scanned", 0) for e in ok)
    prev.write_text(json.dumps(report, indent=2, default=str))
    log.info("done: %d ok, %d rows", len(ok), report.get("total_rows", 0))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
