from pathlib import Path

import pytest

from cbb_predictor.data import torvik
from cbb_predictor.data.torvik import TorvikBlocked, fetch_season, parse_season

FIX = Path(__file__).parent / "fixtures"
F25, F27 = FIX / "torvik_2025_sample.csv", FIX / "torvik_2027_sample.csv"


def test_parse_maps_columns():
    df = parse_season(F25, 2025)
    r = df[df.game_id == "South FloridaUtah St.12-14"].iloc[0]
    assert (r.away, r.home, r.away_pts, r.home_pts) == ("South Florida", "Utah St.", 67.0, 88.0)
    assert r.poss == 71.05 and not r.neutral and r.d1_both and r.played and r.season == 2025
    assert str(r.date.date()) == "2024-12-14"
    assert round(r.tv_home_pts - r.tv_away_pts, 1) == 13.0  # pregame line (col 54), NOT col 4's hindsight -19.7


def test_neutral_flag():
    assert parse_season(F25, 2025).query("game_id=='Ohio St.Texas11-4'").neutral.item()


def test_non_d1_kept_but_flagged():
    assert not parse_season(F25, 2025).query("away=='Northeastern St.'").d1_both.item()


def test_unplayed_row():
    r = parse_season(F27, 2027).query("not played")
    assert len(r) == 1 and r.home_pts.isna().all()


def test_html_raises_and_cache_untouched(tmp_path, monkeypatch):
    class Resp:
        status_code = 200
        text = (FIX / "torvik_blocked.html").read_text()

        def raise_for_status(self):
            pass

    monkeypatch.setattr(torvik.requests, "get", lambda *a, **k: Resp())
    with pytest.raises(TorvikBlocked):
        fetch_season(2025, tmp_path)
    assert not any(tmp_path.iterdir())


def test_403_is_a_bot_wall(tmp_path, monkeypatch):
    class Resp:
        status_code = 403
        text = "Forbidden"

        def raise_for_status(self):
            raise torvik.requests.HTTPError("403")

    monkeypatch.setattr(torvik.requests, "get", lambda *a, **k: Resp())
    with pytest.raises(TorvikBlocked):
        fetch_season(2027, tmp_path)
    assert not any(tmp_path.iterdir())
