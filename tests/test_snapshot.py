from datetime import date

import pandas as pd
import pytest

from cbb_predictor.pipeline import snapshot
from cbb_predictor.pipeline.snapshot import build, kalshi_home_probs

MODEL = {"name": "A-tuned", "sigma": 11.0, "margin_mae_2015_2026": 9.0, "top100_margin_mae": 8.9, "torvik_margin_mae": 8.96}


def frame():
    rows = []
    def add(d, h, a, hp=None, ap=None, neutral=False):
        rows.append({"season": 2027, "game_id": f"{h}{a}{d}", "date": pd.Timestamp(d), "home": h, "away": a,
                     "neutral": neutral, "d1_both": True, "played": hp is not None, "poss": 70.0 if hp else float("nan"),
                     "home_pts": hp, "away_pts": ap, "tv_home_pts": float("nan"), "tv_away_pts": float("nan")})
    add("2026-12-01", "Duke", "Kansas", 90.0, 70.0)
    add("2026-12-02", "Kansas", "UCLA", 80.0, 75.0)
    add("2026-12-03", "UCLA", "Duke", 60.0, 85.0)
    add("2026-12-10", "Duke", "UCLA")                    # today
    add("2026-12-10", "Kansas", "Duke", neutral=True)    # today, neutral
    add("2026-12-11", "UCLA", "Kansas")                  # tomorrow
    add("2026-12-14", "Duke", "Kansas")                  # third game date: not in a 2-day slate
    return pd.DataFrame(rows)


def test_slate_is_the_next_two_game_dates_and_never_played_games(monkeypatch):
    monkeypatch.setattr(snapshot, "_espn", lambda name: {"Duke": "150", "Kansas": "2305", "UCLA": "26"}.get(name))
    out = build(frame(), date(2026, 12, 10), None, MODEL, {}, generated_at="2026-12-10T15:00:00Z")
    assert [(g["date"], g["home"]) for g in out["games"]] == [("2026-12-10", "Duke"), ("2026-12-10", "Kansas"), ("2026-12-11", "UCLA")]
    duke = out["games"][0]
    assert duke["pred_margin"] > 0 and 0.5 < duke["home_win_prob"] < 1
    assert duke["kalshi_home_prob"] is None and duke["edge"] is None and duke["home_espn_id"] == "150"
    assert out["games"][1]["neutral"] is True
    assert out["asof"] == "2026-12-10" and out["model"] == MODEL


def test_rankings_order_and_records(monkeypatch):
    monkeypatch.setattr(snapshot, "_espn", lambda name: None)
    out = build(frame(), date(2026, 12, 10), None, MODEL, {}, generated_at="x")
    r = out["rankings"]
    assert [t["rank"] for t in r] == [1, 2, 3] and r[0]["team"] == "Duke"
    assert (r[0]["wins"], r[0]["losses"]) == (2, 0)
    assert r[0]["net"] == pytest.approx(r[0]["off"] - r[0]["dfn"])


def test_edge_uses_the_home_teams_kalshi_mid(monkeypatch):
    monkeypatch.setattr(snapshot, "_espn", lambda name: {"Duke": "150", "Kansas": "2305", "UCLA": "26"}.get(name))
    k = {("2026-12-10", "150"): (0.70, "KXNCAAMBGAME-26DEC10UCLADUKE-DUKE")}
    out = build(frame(), date(2026, 12, 10), None, MODEL, k, generated_at="x")
    g = out["games"][0]
    assert g["kalshi_home_prob"] == 0.70 and g["edge"] == pytest.approx(g["home_win_prob"] - 0.70)


def test_kalshi_home_probs_takes_latest_active_moneyline_mid(monkeypatch):
    monkeypatch.setattr(snapshot.teams, "by_kalshi", lambda c: {"DUKE": "150", "UCLA": "26"}.get(c))
    base = {"series": "KXNCAAMBGAME", "stat": "moneyline", "status": "active", "event_ticker": "KXNCAAMBGAME-26DEC10UCLADUKE"}
    rows = [dict(base, ticker="KXNCAAMBGAME-26DEC10UCLADUKE-DUKE", yes_bid=0.60, yes_ask=0.64, snapshot_ts="2026-12-10T10:00:00Z"),
            dict(base, ticker="KXNCAAMBGAME-26DEC10UCLADUKE-DUKE", yes_bid=0.70, yes_ask=0.72, snapshot_ts="2026-12-10T15:00:00Z"),
            dict(base, ticker="KXNCAAMBGAME-26DEC10UCLADUKE-UCLA", yes_bid=None, yes_ask=0.31, snapshot_ts="2026-12-10T15:00:00Z"),
            dict(base, ticker="KXNCAAMBSPREAD-X-DUKE", series="KXNCAAMBSPREAD", stat="spread", yes_bid=0.5, yes_ask=0.5,
                 snapshot_ts="2026-12-10T15:00:00Z")]
    out = kalshi_home_probs(rows)
    assert out == {("2026-12-10", "150"): (pytest.approx(0.71), "KXNCAAMBGAME-26DEC10UCLADUKE-DUKE")}


def test_rankings_only_list_teams_playing_this_season(monkeypatch):
    from cbb_predictor.models.ratings import Ratings
    monkeypatch.setattr(snapshot, "_espn", lambda name: None)
    prior = Ratings(off={"Duke": 5.0, "Gone St.": 20.0}, dfn={"Duke": -5.0, "Gone St.": -20.0}, tempo={},
                    league_eff=105.0, league_tempo=68.0, hca=3.0, asof=date(2026, 4, 8))
    out = build(frame(), date(2026, 12, 10), prior, MODEL, {}, generated_at="x")
    assert "Gone St." not in {t["team"] for t in out["rankings"]}
    assert [t["rank"] for t in out["rankings"]] == [1, 2, 3]


def test_rankings_show_absolute_per_100_values_not_league_deviations(monkeypatch):
    monkeypatch.setattr(snapshot, "_espn", lambda name: None)
    out = build(frame(), date(2026, 12, 10), None, MODEL, {}, generated_at="x")
    for t in out["rankings"]:
        assert 80 < t["off"] < 140 and 80 < t["dfn"] < 140 and 50 < t["tempo"] < 90
