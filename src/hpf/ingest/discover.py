"""Find each hospital's machine-readable file through its cms-hpt.txt.

CMS requires every hospital to publish /cms-hpt.txt at the root of its website. The file is
a list of blocks like:

    location-name: Texas Health Presbyterian Hospital Dallas
    source-page-url: https://...
    mrf-url: https://...
    contact-name: ...
"""
from __future__ import annotations

import logging

import httpx

log = logging.getLogger(__name__)
UA = "Mozilla/5.0 (X11; Linux x86_64) hospital-price-finder/0.1 (+price transparency research)"


def parse_cms_hpt(text: str) -> list[dict[str, str]]:
    """Parse a cms-hpt.txt body into a list of {key: value} blocks."""
    blocks: list[dict[str, str]] = []
    cur: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip().lstrip("﻿")
        if not line:
            if cur:
                blocks.append(cur)
                cur = {}
            continue
        if ":" not in line:
            continue
        key, _, val = line.partition(":")
        key = key.strip().lower()
        if key in cur and key == "location-name":  # new block without a blank line
            blocks.append(cur)
            cur = {}
        cur[key] = val.strip()
    if cur:
        blocks.append(cur)
    return [b for b in blocks if "mrf-url" in b]


def match_location(blocks: list[dict[str, str]], needle: str) -> dict[str, str] | None:
    needle = needle.lower()
    hits = [b for b in blocks if needle in b.get("location-name", "").lower()]
    if not hits:
        hits = [b for b in blocks if needle.replace(" ", "") in b.get("mrf-url", "").lower().replace("-", "").replace("_", "")]
    return hits[0] if hits else None


def discover(hospital: dict, client: httpx.Client | None = None) -> tuple[str | None, str]:
    """Return (mrf_url, how) for a hospital config entry."""
    own = client is None
    client = client or httpx.Client(follow_redirects=True, timeout=60, headers={"User-Agent": UA})
    try:
        import time
        r = client.get(hospital["cms_hpt"])
        for wait in (15, 45):  # some sites rate-limit automated clients
            if r.status_code not in (429, 503):
                break
            time.sleep(wait)
            r = client.get(hospital["cms_hpt"])
        if r.status_code == 200 and "mrf-url" in r.text.lower():
            hit = match_location(parse_cms_hpt(r.text), hospital["location_match"])
            if hit:
                return hit["mrf-url"], "cms-hpt.txt"
            log.warning("%s: no location matched %r in cms-hpt.txt", hospital["id"], hospital["location_match"])
        else:
            log.warning("%s: cms-hpt.txt returned %s", hospital["id"], r.status_code)
    except httpx.HTTPError as e:
        log.warning("%s: cms-hpt.txt failed: %s", hospital["id"], e)
    finally:
        if own:
            client.close()
    return hospital.get("fallback_url"), "fallback"
