"""Chunk every plan PDF, embed the chunks (bge-small by default) and write data/index/.
Also embeds the code catalog for code search. Optionally loads chunks into pgvector."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from hpf import config  # noqa: E402
from hpf.rag.chunking import chunk_pdf  # noqa: E402
from hpf.rag.embed import get_embedder  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgvector", action="store_true", help="also load chunks into DATABASE_URL")
    args = ap.parse_args()
    chunks = []
    for p in config.plans():
        pdf = config.PLANS_DIR / f"{p['id']}.pdf"
        if not pdf.exists():
            print("missing", pdf)
            continue
        cs = chunk_pdf(pdf, p["id"], p["name"])
        print(f"{p['id']}: {len(cs)} chunks")
        chunks += [c.as_dict() for c in cs]
    emb = get_embedder()
    t0 = time.time()
    vecs = emb.embed_documents([c["text"] for c in chunks])
    secs = time.time() - t0
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.INDEX_DIR / "plan_chunks.jsonl", "w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    np.save(config.INDEX_DIR / "plan_embeddings.npy", vecs.astype(np.float32))
    meta = {"embedder": emb.name, "dim": int(vecs.shape[1]), "chunks": len(chunks),
            "plans": sorted({c["plan_id"] for c in chunks}), "embed_seconds": round(secs, 1),
            "kinds": {k: sum(1 for c in chunks if c["kind"] == k) for k in ("question", "service", "prose")}}
    (config.INDEX_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(meta)
    if args.pgvector:
        from hpf.rag.store import make_store
        make_store(chunks, vecs, sync=True)
        print("loaded into pgvector")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
