"""Stream a (possibly multi-GB) file to disk and unpack ZIPs, never holding it in memory."""
from __future__ import annotations

import logging
import shutil
import zipfile
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

import httpx

from .discover import UA

log = logging.getLogger(__name__)


def _safe_url(url: str) -> str:
    # Some hospitals publish URLs with literal spaces.
    p = urlsplit(url)
    return urlunsplit((p.scheme, p.netloc, quote(p.path, safe="/%+"), p.query, p.fragment))


def download(url: str, dest_dir: Path, name: str, attempts: int = 5) -> Path:
    """Stream to disk; on a dropped connection resume with an HTTP Range request."""
    import time
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest_dir / f"{name}.part"
    tmp.unlink(missing_ok=True)
    for attempt in range(1, attempts + 1):
        have = tmp.stat().st_size if tmp.exists() else 0
        headers = {"User-Agent": UA}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with httpx.stream("GET", _safe_url(url), follow_redirects=True, timeout=httpx.Timeout(60, read=300),
                              headers=headers) as r:
                if r.status_code == 429 or r.status_code >= 500:
                    raise httpx.HTTPStatusError(f"HTTP {r.status_code}", request=r.request, response=r)
                r.raise_for_status()
                mode = "ab" if have and r.status_code == 206 else "wb"
                with open(tmp, mode) as f:
                    for chunk in r.iter_bytes(1 << 20):
                        f.write(chunk)
            return unpack(tmp, dest_dir, name)
        except (httpx.TransportError, httpx.HTTPStatusError) as e:
            if attempt == attempts:
                raise
            log.warning("%s: download attempt %d failed (%s); resuming from %d bytes", name, attempt, e,
                        tmp.stat().st_size if tmp.exists() else 0)
            time.sleep(10 * attempt)
    raise RuntimeError("unreachable")


def sniff(path: Path) -> str:
    with open(path, "rb") as f:
        head = f.read(4096)
    if head.startswith(b"PK"):
        return "zip"
    if head.startswith(b"\x1f\x8b"):
        return "gzip"
    stripped = head.lstrip(b"\xef\xbb\xbf \r\n\t")
    if stripped.startswith(b"{") or stripped.startswith(b"["):
        return "json"
    if stripped[:15].lower().startswith(b"<!doctype") or stripped[:6].lower().startswith(b"<html"):
        return "html"
    return "csv"


def unpack(path: Path, dest_dir: Path, name: str) -> Path:
    kind = sniff(path)
    if kind == "zip":
        with zipfile.ZipFile(path) as z:
            members = [m for m in z.infolist() if not m.is_dir() and not m.filename.startswith("__MACOSX")]
            biggest = max(members, key=lambda m: m.file_size)
            ext = Path(biggest.filename).suffix.lower() or ".csv"
            out = dest_dir / f"{name}{ext}"
            with z.open(biggest) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
        path.unlink()
        return out
    if kind == "gzip":
        import gzip
        out = dest_dir / f"{name}.unz"
        with gzip.open(path, "rb") as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        path.unlink()
        return unpack(out, dest_dir, name)
    if kind == "html":
        raise ValueError(f"{name}: got an HTML page instead of a data file")
    out = dest_dir / f"{name}.{kind}"
    path.rename(out)
    return out
