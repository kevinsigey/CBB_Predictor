"""The reviewed team table (data/teams.json): ESPN id <-> Torvik name <-> Kalshi codes for the current D-I teams.

Ratings key on Torvik names (stable back to 2008, including teams that have since left D-I); this table is the bridge
to ESPN's live slate and Kalshi's markets. Edit data/teams.json by hand; scripts/seed_teams.py only proposes.
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Iterable

from cbb_predictor.config import DATA

PATH = DATA / "teams.json"


@lru_cache(maxsize=1)
def load_table() -> dict:
    return json.loads(PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _index() -> tuple[dict, dict, dict]:
    t = load_table()["teams"]
    return ({r["espn_id"]: r for r in t}, {r["torvik_name"]: r["espn_id"] for r in t},
            {c: r["espn_id"] for r in t for c in r["kalshi_codes"]})


def by_espn(espn_id: str) -> dict:
    return _index()[0][str(espn_id)]


def by_torvik(name: str) -> str | None:
    return _index()[1].get(name)


def by_kalshi(code: str) -> str | None:
    return _index()[2].get(code)


def unmapped_kalshi_codes(codes: Iterable[str]) -> set[str]:
    non_d1 = set(load_table()["non_d1_kalshi_codes"])
    return {c for c in codes if by_kalshi(c) is None and c not in non_d1}
