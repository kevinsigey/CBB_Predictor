"""ESPN Tournament Challenge public pick shares ("Who Picked Whom"), per team and round.

shares(year) -> {torvik name: [s1..s6]}: the share of all ESPN entries picking the team to win its round-r game
(r = 1 is the round of 64, 6 the final). 2023+ from ESPN's public challenge API; earlier years from the Internet
Archive's copy of the whopickedwhom page (docs/preregistration-pool-optimiser.md). Cached in data/cache/espn_picks.
"""
from __future__ import annotations

import difflib
import html
import json
import re
import time
from datetime import date

import requests

from cbb_predictor.data import teams
from cbb_predictor.config import CACHE

DIR = CACHE / "espn_picks"
API = "https://gambit-api.fantasy.espn.com/apis/v1/challenges/tournament-challenge-bracket-{y}"
HOSTS = ["fantasy.espn.com", "games.espn.com", "www.games.espn.com", "games.espn.go.com"]
CELL = re.compile(r'class="seed(\d+)_round(\d)"><span class="seed">(\d+)</span><span class="teamName">([^<]+)</span>'
                  r'<span class="separator">-</span><span class="percentage">([\d.]+)%</span>')


def shares(year: int, field: dict[str, int], lock: date) -> dict[str, list[float]]:
    """`field` is {torvik name: seed} for the 64 teams; `lock` the first round-of-64 day (archive snapshot target)."""
    path = DIR / f"{year}.json"
    if path.exists():
        return json.loads(path.read_text())
    out = _from_api(year, field) if year >= 2023 else _from_archive(year, field, lock)
    bad = [t for t in field if t not in out or len(out[t]) != 6]
    if len(out) != 64 or bad:
        raise ValueError(f"{year}: pick table incomplete ({len(out)} teams, missing {bad[:5]})")
    DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def _from_api(year: int, field: dict[str, int]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {t: [0.0] * 6 for t in field}
    for r in range(1, 7):
        body = requests.get(API.format(y=year), params={"scoringPeriodId": r}, timeout=60).json()
        for prop in body["propositions"]:
            for o in prop["possibleOutcomes"]:
                espn = next((m["value"] for m in o["mappings"] if m["type"] == "COMPETITOR_ID"), None)
                try:
                    name = teams.by_espn(espn)["torvik_name"]
                except KeyError:  # a placeholder (an undecided opening game) or a team we lack: completeness check catches it
                    continue
                if name in out:
                    out[name][r - 1] = float(o["choiceCounters"][0]["percentage"])
    return out


def live_shares(year: int, field: dict[str, int]) -> dict[str, list[float]]:
    """The current public shares for the live tournament: fetched fresh each time, never cached (picks move until lock)."""
    out = _from_api(year, field)
    bad = [t for t in field if not any(out.get(t, []))]
    if bad:
        raise ValueError(f"{year}: no public picks yet for {len(bad)} teams, e.g. {bad[:3]}")
    return out


def snapshot_url(year: int, lock: date) -> str | None:
    for host in HOSTS:
        r = requests.get("https://archive.org/wayback/available", timeout=60, params={
            "url": f"{host}/tournament-challenge-bracket/{year}/en/whopickedwhom", "timestamp": lock.strftime("%Y%m%d") + "1200"})
        snap = r.json().get("archived_snapshots", {}).get("closest")
        if snap and str(year) in snap["timestamp"][:4]:
            return snap["url"]
    return None


def parse_table(page: str, field: dict[str, int]) -> dict[str, list[float]]:
    """Cells of the whopickedwhom table -> {torvik name: [s1..s6]}, matching names by seed within the field."""
    out: dict[str, list[float]] = {}
    for _, rnd, seed, name, pct in CELL.findall(page):
        t = _match(html.unescape(name), int(seed), field)
        out.setdefault(t, [None] * 6)[int(rnd)] = float(pct) / 100
    return {t: v for t, v in out.items() if None not in v}


def _from_archive(year: int, field: dict[str, int], lock: date) -> dict[str, list[float]]:
    url = snapshot_url(year, lock)
    if not url:
        raise ValueError(f"{year}: no archived whopickedwhom page")
    raw = re.sub(r"/web/(\d+)/", r"/web/\1id_/", url, count=1)
    out: dict[str, list[float]] = {}
    for attempt in range(4):  # the archive sometimes answers with a throttle page; back off and retry
        out = parse_table(requests.get(raw, timeout=120).text, field)
        if len(out) == 64:
            break
        time.sleep(10 * (attempt + 1))
    return out


def _norm(s: str) -> str:
    s = s.lower().replace("st.", "state").replace("&amp;", "&")
    return re.sub(r"[^a-z0-9]", "", s.replace("saint", "st").replace("state", "st"))


def _match(name: str, seed: int, field: dict[str, int]) -> str:
    cands = [t for t, s in field.items() if s == seed]
    if not cands:
        raise ValueError(f"no seed-{seed} team for {name!r}")

    def keys(t: str) -> list[str]:
        row = next((x for x in teams.load_table()["teams"] if x["torvik_name"] == t), {})
        return [_norm(k) for k in (t, row.get("location", ""), row.get("abbreviation", "")) if k]

    score = {t: max(difflib.SequenceMatcher(None, _norm(name), k).ratio() for k in keys(t)) for t in cands}
    return max(score, key=score.get)
