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


def test_tournament_is_null_unless_the_backtest_gate_passed(monkeypatch):
    monkeypatch.setattr(snapshot, "_espn", lambda name: None)
    out = build(frame(), date(2026, 12, 10), None, MODEL, {}, generated_at="x")
    assert out["tournament"] is None
    assert snapshot.tournament_block(gate={"passed": False}, **{}) is None


def test_tournament_block_matches_the_site_contract(monkeypatch):
    monkeypatch.setattr(snapshot, "_espn", lambda name: "1" if name == "C00T00" else None)
    net = {f"C{c:02d}T{i:02d}": 25.0 - 2.0 * i - 0.6 * c for c in range(20) for i in range(12)}
    conf = {t: t[:3] for t in net}
    gate = {"passed": True, "years": 15, "model_logloss": 0.39, "seed_logloss": 0.41}
    b = snapshot.tournament_block(gate=gate, net=net, tempo={}, league_tempo=68.0, sigma=11.3, conf=conf,
                                  drift_table={7: 1.0, 91: 3.0}, today=date(2026, 12, 13),
                                  kalshi_title={"1": (0.2, "KXMARMAD-27-DUKE")}, generated_at="2026-12-13T20:15:00+00:00", scenarios=10, sims=100)
    assert b["selection_sunday"] == "2027-03-14" and b["days_to_selection"] == 91 and b["drift_sd"] == 3.0
    assert b["backtest"] == {"years": 15, "model_logloss": 0.39, "seed_logloss": 0.41}
    top = b["teams"][0]
    assert set(top) == {"team", "espn_id", "conf", "p_make", "seed_mode", "p_r32", "p_s16", "p_e8", "p_f4", "p_final",
                        "p_title", "kalshi_title", "kalshi_title_ticker"}
    assert top["team"] == "C00T00" and top["kalshi_title"] == 0.2 and top["kalshi_title_ticker"] == "KXMARMAD-27-DUKE"
    assert all(t["kalshi_title_ticker"] is None for t in b["teams"][1:])
    assert all(t["p_make"] >= 0.005 for t in b["teams"])


def test_kalshi_title_mids_keep_the_latest_two_sided_quote():
    rows = [{"stat": "champion", "status": "active", "ticker": "KXMARMAD-27-DUKE", "snapshot_ts": "1", "yes_bid": 0.1, "yes_ask": 0.12},
            {"stat": "champion", "status": "active", "ticker": "KXMARMAD-27-DUKE", "snapshot_ts": "2", "yes_bid": 0.2, "yes_ask": 0.22},
            {"stat": "champion", "status": "active", "ticker": "KXMARMAD-27-ZZZZ", "snapshot_ts": "2", "yes_bid": None, "yes_ask": 0.3}]
    assert snapshot.kalshi_title_mids(rows) == {"150": (pytest.approx(0.21), rows[0]["ticker"])}


def test_games_carry_what_the_paper_ledger_joins_on(monkeypatch):
    monkeypatch.setattr(snapshot, "_espn", lambda name: {"Duke": "150", "Kansas": "2305", "UCLA": "26"}.get(name))
    k = {("2026-12-10", "150"): (0.70, "KXNCAAMBGAME-26DEC10UCLADUKE-DUKE")}
    tips = {("2026-12-10", frozenset({"150", "26"})): "2026-12-10T19:00Z"}
    out = build(frame(), date(2026, 12, 10), None, dict(MODEL, total_sigma=17.0), k, generated_at="x", tipoffs=tips)
    g, other = out["games"][0], out["games"][1]
    assert g["game_id"] == "2027:DukeUCLA2026-12-10" and g["tip_off"] == "2026-12-10T19:00:00+00:00"
    assert (g["kalshi_event"], g["home_kalshi"], g["away_kalshi"]) == ("KXNCAAMBGAME-26DEC10UCLADUKE", "DUKE", "UCLA")
    assert other["tip_off"] is None and other["home_kalshi"] is None


def test_kalshi_codes_split_the_event_around_the_home_code():
    assert snapshot.kalshi_codes("KXNCAAMBGAME-26DEC14ASUORST-ORST") == ("KXNCAAMBGAME-26DEC14ASUORST", "ORST", "ASU")
    assert snapshot.kalshi_codes("KXNCAAMBGAME-26DEC14ORSTASU-ORST") == ("KXNCAAMBGAME-26DEC14ORSTASU", "ORST", "ASU")
    assert snapshot.kalshi_codes(None) == (None, None, None)


def test_tournament_block_adds_the_announced_bracket_when_there_is_one(monkeypatch):
    import json as _json
    from pathlib import Path
    monkeypatch.setattr(snapshot, "_espn", lambda name: None)
    ann = _json.loads((Path(__file__).parent / "fixtures" / "field_2026.json").read_text())
    net = {t["team"]: 20.0 - t["seed"] for t in ann["field"]} | {f"F{i:03d}": -10.0 - i / 10 for i in range(250)}
    conf = {t: f"C{i % 30}" for i, t in enumerate(net)}  # the outlook needs a whole league to pick a 76-team field
    gate = {"passed": True, "years": 15, "model_logloss": 0.39, "seed_logloss": 0.41}
    kw = dict(gate=gate, net=net, tempo={}, league_tempo=68.0, sigma=11.3, conf=conf, drift_table={7: 1.0},
              today=date(2027, 3, 14), kalshi_title={}, generated_at="x", scenarios=2, sims=20)
    assert snapshot.tournament_block(**kw)["bracket"] is None
    b = snapshot.tournament_block(**kw, announced=ann)["bracket"]
    assert b["year"] == 2026 and b["semis"] == ann["semis"] and len(b["teams"]) == 68
    assert sum(t["p_title"] for t in b["teams"]) == pytest.approx(1, abs=0.01)


def test_pool_waits_runs_and_freezes(monkeypatch, tmp_path):
    import json as _json
    from pathlib import Path
    ann = _json.loads((Path(__file__).parent / "fixtures" / "field_2026.json").read_text())
    played = [{**r, "teams": [tuple(t) for t in r["teams"]]}
              for r in _json.loads((Path(__file__).parent / "fixtures" / "tourney_2026.json").read_text())]
    won = {frozenset(t for t, _ in r["teams"]): r["winner"] for r in played}
    opening = {p: w for p, w in won.items() if any(p == q for q in snapshot.opening_pairs(ann["field"]))}
    calls = []
    monkeypatch.setattr(snapshot, "live_shares", lambda year, field: {t: [0.5] * 6 for t in field})
    monkeypatch.setattr(snapshot, "pool_picks", lambda order, **kw: calls.append(order) or {"10": {"champion": order[0]}})
    inp = {"announced": ann, "net": {}, "tempo": {}, "league_tempo": 68.0, "sigma": 11.0, "pool_file": tmp_path / "pool.json"}

    assert snapshot.pool_block({**inp, "played": {}})["status"] == "waiting_for_opening_round"
    ok = snapshot.pool_block({**inp, "played": opening})
    assert ok["status"] == "ok" and ok["sizes"]["10"]["champion"] and len(calls) == 1
    started = dict(opening) | {p: w for p, w in won.items() if p not in opening}
    frozen = snapshot.pool_block({**inp, "played": started})
    assert frozen["status"] == "locked" and frozen["sizes"] == ok["sizes"] and len(calls) == 1

    monkeypatch.setattr(snapshot, "live_shares", lambda year, field: (_ for _ in ()).throw(ValueError("incomplete")))
    (tmp_path / "pool.json").unlink()
    none = snapshot.pool_block({**inp, "played": opening})
    assert none["status"] == "no_public_picks" and "incomplete" in none["detail"]


def test_kalshi_title_codes_with_a_hyphen_map_to_their_team():
    # Kalshi's futures code for Loyola Chicago is "L-IL" (its game code is LCHI); "IL" alone is no team
    rows = [{"stat": "champion", "status": "active", "event_ticker": "KXMARMAD-27", "ticker": "KXMARMAD-27-L-IL",
             "snapshot_ts": "1", "yes_bid": 0.0, "yes_ask": 0.002}]
    assert snapshot.kalshi_title_mids(rows) == {"2350": (pytest.approx(0.001), "KXMARMAD-27-L-IL")}


def test_tournament_block_projects_a_bracket_until_the_real_one_is_announced(monkeypatch):
    import json as _json
    from pathlib import Path
    monkeypatch.setattr(snapshot, "_espn", lambda name: None)
    ann = _json.loads((Path(__file__).parent / "fixtures" / "field_2026.json").read_text())
    net = {t["team"]: 20.0 - t["seed"] for t in ann["field"]} | {f"F{i:03d}": -10.0 - i / 10 for i in range(250)}
    conf = {t: f"C{i % 30}" for i, t in enumerate(net)}
    gate = {"passed": True, "years": 15, "model_logloss": 0.39, "seed_logloss": 0.41}
    kw = dict(gate=gate, net=net, tempo={}, league_tempo=68.0, sigma=11.3, conf=conf, drift_table={7: 1.0},
              today=date(2027, 3, 1), kalshi_title={}, generated_at="x", scenarios=2, sims=20)
    p = snapshot.tournament_block(**kw)["projected"]
    assert len(p["teams"]) == 76 and len(p["games"]) == 75 and p["regions"] == ["East", "West", "South", "Midwest"]
    assert snapshot.tournament_block(**kw, announced=ann)["projected"] is None
