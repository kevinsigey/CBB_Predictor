"""ESPN's public site API for men's D-I basketball: today's slate and the team list. Free, keyless, undocumented.

`groups=50` is Division I; without it ESPN returns only featured games.
"""
from __future__ import annotations

import time

import requests

BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball"
MIN_INTERVAL = 1.0
_last = [0.0]


def _fetch_json(url: str, params: dict | None = None) -> dict:
    for attempt in range(4):
        wait = MIN_INTERVAL - (time.monotonic() - _last[0])
        if wait > 0:
            time.sleep(wait)
        r = requests.get(url, params=params, timeout=30)
        _last[0] = time.monotonic()
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"ESPN kept failing {url}")


def _score(c: dict, state: str) -> float | None:
    return float(c["score"]) if state == "post" and c.get("score") not in (None, "") else None


def get_scoreboard(date: str) -> list[dict]:
    """All D-I games on `date` (YYYYMMDD). Scores are None until the game is final."""
    body = _fetch_json(f"{BASE}/scoreboard", {"dates": date, "groups": 50, "limit": 400})
    games = []
    for e in body.get("events", []):
        comp = e["competitions"][0]
        state = e["status"]["type"]["state"]
        side = {c["homeAway"]: c for c in comp["competitors"]}
        games.append({
            "espn_game_id": e["id"], "tipoff": e["date"],
            "home_id": str(side["home"]["team"]["id"]), "away_id": str(side["away"]["team"]["id"]),
            "neutral": bool(comp.get("neutralSite")), "conference_game": bool(comp.get("conferenceCompetition")),
            "status": state, "home_pts": _score(side["home"], state), "away_pts": _score(side["away"], state),
        })
    return games


def get_teams() -> list[dict]:
    body = _fetch_json(f"{BASE}/teams", {"groups": 50, "limit": 500})
    return [{"id": str(t["team"]["id"]), "abbreviation": t["team"]["abbreviation"],
             "location": t["team"]["location"], "short_name": t["team"]["shortDisplayName"]}
            for t in body["sports"][0]["leagues"][0]["teams"]]
