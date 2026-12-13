"""Central paths and settings. Everything can be overridden with environment variables."""
from __future__ import annotations

import csv
import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("HPF_ROOT", Path(__file__).resolve().parents[2]))
CONFIG_DIR = ROOT / "config"
DATA_DIR = Path(os.environ.get("HPF_DATA_DIR", ROOT / "data"))
RAW_DIR = Path(os.environ.get("HPF_RAW_DIR", DATA_DIR / "raw"))
PRICES_PARQUET = DATA_DIR / "prices.parquet"
PLANS_DIR = DATA_DIR / "plans"
INDEX_DIR = DATA_DIR / "index"


@lru_cache
def hospitals() -> list[dict]:
    return yaml.safe_load((CONFIG_DIR / "hospitals.yaml").read_text())["hospitals"]


@lru_cache
def plans() -> list[dict]:
    return yaml.safe_load((CONFIG_DIR / "plans.yaml").read_text())["plans"]


@lru_cache
def code_catalog() -> list[dict]:
    with open(CONFIG_DIR / "code_catalog.csv", newline="") as f:
        return list(csv.DictReader(f))


def catalog_codes() -> set[tuple[str, str]]:
    return {(r["code_type"], r["code"]) for r in code_catalog()}


def hospital_by_id(hid: str) -> dict | None:
    return next((h for h in hospitals() if h["id"] == hid), None)
