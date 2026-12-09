import json
from pathlib import Path

from cbb_predictor.data import espn

FIX = Path(__file__).parent / "fixtures"


def _stub(monkeypatch, name):
    monkeypatch.setattr(espn, "_fetch_json", lambda url, params=None: json.loads((FIX / name).read_text()))


def test_scoreboard_parses_games(monkeypatch):
    _stub(monkeypatch, "espn_scoreboard.json")
    games = espn.get_scoreboard("20261205")
    assert len(games) == 3
    g = games[0]
    assert (g["home_id"], g["away_id"], g["home_pts"], g["away_pts"]) == ("248", "326", 73.0, 51.0)
    assert g["status"] == "post" and g["neutral"] is False and g["conference_game"] is False
    assert g["tipoff"] == "2026-12-05T22:30Z"


def test_neutral_and_pre_game(monkeypatch):
    _stub(monkeypatch, "espn_scoreboard.json")
    _, neutral, pre = espn.get_scoreboard("20261205")
    assert neutral["neutral"] is True
    assert pre["status"] == "pre" and pre["home_pts"] is None and pre["away_pts"] is None


def test_scoreboard_always_asks_for_all_d1(monkeypatch):
    seen = {}
    monkeypatch.setattr(espn, "_fetch_json", lambda url, params=None: seen.update(params or {}) or {"events": []})
    espn.get_scoreboard("20261205")
    assert seen["groups"] == 50 and seen["limit"] == 400 and seen["dates"] == "20261205"


def test_teams_ids_are_strings(monkeypatch):
    _stub(monkeypatch, "espn_teams.json")
    t = espn.get_teams()
    assert t[0] == {"id": "2000", "abbreviation": "ACU", "location": "Abilene Christian", "short_name": "Abilene Chrstn"}
