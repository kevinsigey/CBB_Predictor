"""Past NCAA tournaments from ESPN's public scoreboard (`groups=100`): seeds, ESPN ids, winners.

The bracket tree is rebuilt from the games played: a team's first game is its entry slot and every later game joins
the winners of two earlier games. Rounds count back from the final, because ESPN's round names changed over the years
(2011-15 called the First Four the "First Round"). docs/preregistration-phase4.md.
"""
from __future__ import annotations

import json
from datetime import date, timedelta

from cbb_predictor.config import CACHE
from cbb_predictor.data import teams
from cbb_predictor.data.espn import BASE, _fetch_json

DIR = CACHE / "espn_tourney"
# ESPN ids of tournament teams no longer in D-I or renumbered -> Torvik name
OLD_ESPN_IDS = {"6446": "LIU", "42": "Hartford", "2598": "Saint Francis"}


def _raw_year(year: int) -> list[dict]:
    """ESPN's finished tournament games for `year`, cached as fetched: [{id, date, sides: [(espn id, location, seed, won)]}]."""
    path = DIR / f"{year}_raw.json"
    if path.exists():
        return json.loads(path.read_text())
    rows, day = [], date(year, 3, 12)
    while day <= date(year, 4, 10):
        body = _fetch_json(f"{BASE}/scoreboard", {"dates": day.strftime("%Y%m%d"), "groups": 100, "limit": 200})
        for e in body.get("events", []):
            c = e["competitions"][0]
            notes = " ".join(n.get("headline", "") for n in c.get("notes", [])).upper()
            if "MEN'S BASKETBALL CHAMPIONSHIP" not in notes or c["status"]["type"]["state"] != "post":
                continue
            rows.append({"id": e["id"], "date": day.isoformat(),
                         "sides": [(t["team"]["id"], t["team"].get("location"), int(t["curatedRank"]["current"]),
                                    bool(t.get("winner"))) for t in c["competitors"]]})
        day += timedelta(days=1)
    DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return rows


def fetch_year(year: int) -> list[dict]:
    """Every tournament game of `year`: [{id, date, teams: [(torvik name, seed), ...], winner}], cached once mapped."""
    path = DIR / f"{year}.json"
    if path.exists():
        return [{**r, "teams": [tuple(t) for t in r["teams"]]} for r in json.loads(path.read_text())]
    raw = _raw_year(year)
    known = {t["espn_id"] for t in teams.load_table()["teams"]}
    unknown = sorted({(i, loc) for r in raw for i, loc, _, _ in r["sides"] if i not in known and i not in OLD_ESPN_IDS})
    if unknown:
        raise KeyError(f"{year}: ESPN ids not in data/teams.json or OLD_ESPN_IDS: {unknown}")
    name = lambda i: OLD_ESPN_IDS.get(i) or teams.by_espn(i)["torvik_name"]  # noqa: E731
    rows = [{"id": r["id"], "date": r["date"], "teams": [(name(i), s) for i, _, s, _ in r["sides"]],
             "winner": next(name(i) for i, _, _, w in r["sides"] if w)} for r in raw]
    path.write_text(json.dumps(rows))
    return rows


def parse_field(events: list[dict], name) -> list[dict]:
    """[{team, region, seed}] from tournament scoreboard events, played or not: every team in a game whose note names
    a region. Competitors `name` cannot map (ESPN's placeholder for a winner not yet known) are skipped."""
    out: dict[str, dict] = {}
    for e in events:
        c = e["competitions"][0]
        note = " ".join(n.get("headline", "") for n in c.get("notes", []))
        if "MEN'S BASKETBALL CHAMPIONSHIP" not in note.upper():
            continue
        region = next((p.removesuffix(" Region").strip() for p in note.split(" - ") if p.strip().endswith("Region")), None)
        if region is None:
            continue
        for t in c["competitors"]:
            team = name(str(t["team"]["id"]))
            if team is not None:
                out.setdefault(team, {"team": team, "region": region, "seed": int(t["curatedRank"]["current"])})
    return list(out.values())


def first_tip(events: list[dict]) -> str | None:
    """The earliest tournament game's start, as an aware UTC ISO time (the cutoff for pre-tournament prices)."""
    from datetime import datetime, timezone
    tips = [datetime.fromisoformat(e["date"].replace("Z", "+00:00")).astimezone(timezone.utc) for e in events
            if "MEN'S BASKETBALL CHAMPIONSHIP" in " ".join(n.get("headline", "") for n in
                                                          e["competitions"][0].get("notes", [])).upper()]
    return min(tips).isoformat() if tips else None


def announced_field(year: int) -> dict:
    """{"field", "first_tip"}: the bracket as ESPN lists it from Selection Sunday on (games 15-24 March)."""
    events, day = [], date(year, 3, 15)
    while day <= date(year, 3, 24):
        events += _fetch_json(f"{BASE}/scoreboard", {"dates": day.strftime("%Y%m%d"), "groups": 100, "limit": 200}).get("events", [])
        day += timedelta(days=1)

    def name(i: str) -> str | None:
        try:
            return OLD_ESPN_IDS.get(i) or teams.by_espn(i)["torvik_name"]
        except KeyError:
            return None
    return {"field": parse_field(events, name), "first_tip": first_tip(events)}


def build_bracket(rows: list[dict]) -> tuple[list[dict], dict[str, int], dict[str, int], str]:
    """(engine games with no winners, {team: seed}, {team: highest round played}, champion)."""
    rows = sorted(rows, key=lambda r: (r["date"], r["id"]))
    last_win: dict[str, str] = {}  # team -> id of the last game it won
    feeds: dict[str, list[str]] = {}
    games, seeds = [], {}
    for r in rows:
        sides = []
        for name, seed in r["teams"]:
            seeds.setdefault(name, seed)
            if name in last_win:
                sides.append(f"W:{last_win.pop(name)}")
            elif any(name in (n for n, _ in q["teams"]) for q in rows if q is not r and q["date"] < r["date"]):
                raise ValueError(f"{name} plays game {r['id']} after losing")
            else:
                sides.append(name)
        feeds[r["id"]] = [s[2:] for s in sides if s.startswith("W:")]
        last_win[r["winner"]] = r["id"]
        games.append({"id": r["id"], "a": sides[0], "b": sides[1], "site": "neutral", "date": r["date"], "winner": None})
    if len(last_win) != 1:
        raise ValueError(f"not one bracket: {len(last_win)} unbeaten teams")
    final = rows[-1]["id"]
    height = {final: 0}
    for g in reversed(games):  # parents come after children, so walk back from the final
        for child in feeds[g["id"]]:
            height[child] = height[g["id"]] + 1
    if len(height) != len(games):
        raise ValueError("games outside the bracket tree")
    top = max(height.values())
    for g in games:
        g["round"] = top - height[g["id"]]
    reached: dict[str, int] = {}
    for r, g in zip(rows, games):
        for name, _ in r["teams"]:
            reached[name] = max(reached.get(name, -1), g["round"])
    return games, seeds, reached, rows[-1]["winner"]
