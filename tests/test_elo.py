"""Candidate C: Elo floor. Preregistration §'C (Elo floor)' is binding."""
import pandas as pd
import pytest

from cbb_predictor.models.elo import walk_elo

# A neutral 1500-vs-1500 win by this margin is worth exactly +100 Elo (home 1600, away 1400).
BIG_MARGIN = 217.7123217287034


def game(season, when, home, away, *, home_pts=90.0, away_pts=80.0, gid=None,
         neutral=False, played=True, d1_both=True):
    return {"season": season, "date": pd.Timestamp(when), "game_id": gid or f"{home}-{away}-{when}",
            "home": home, "away": away, "neutral": neutral, "d1_both": d1_both, "played": played,
            "home_pts": float(home_pts) if played else float("nan"),
            "away_pts": float(away_pts) if played else float("nan")}


def frame(*rows):
    return pd.DataFrame(list(rows))


def big_win(season, when, home, away, **kw):
    return game(season, when, home, away, home_pts=100 + BIG_MARGIN, away_pts=100, **kw)


def _delta(margin, elo_diff=0.0, home_won=True):
    """Elo update magnitude from the spec, for asserting BIG_MARGIN's calibration."""
    winner = elo_diff if home_won else -elo_diff
    mult = ((abs(margin) + 3) ** 0.8) / (7.5 + 0.006 * winner)
    expected = 1 / (1 + 10 ** (-elo_diff / 400))
    return 20 * mult * ((1.0 if home_won else 0.0) - expected)


def test_opening_home_game_predicts_100_over_28():
    out = walk_elo(frame(game(2015, "2015-01-02", "A", "B")), 2015, 2015)
    assert list(out.columns) == ["season", "date", "game_id", "pred_margin"]
    assert len(out) == 1
    assert out.iloc[0].pred_margin == pytest.approx(100 / 28)


def test_neutral_opening_game_predicts_zero():
    out = walk_elo(frame(game(2015, "2015-01-02", "A", "B", neutral=True)), 2015, 2015)
    assert out.iloc[0].pred_margin == pytest.approx(0.0)


def test_own_result_never_changes_own_pred_margin():
    first = big_win(2015, "2015-01-02", "A", "B", neutral=True)
    second = game(2015, "2015-01-03", "A", "C", neutral=True)
    base = walk_elo(frame(first, second), 2015, 2015)
    flipped_first = dict(first, home_pts=100.0, away_pts=100 + BIG_MARGIN)
    changed = walk_elo(frame(flipped_first, second), 2015, 2015)
    assert base.iloc[0].pred_margin == pytest.approx(0.0)
    assert base.iloc[0].pred_margin == pytest.approx(changed.iloc[0].pred_margin)
    assert base.iloc[1].pred_margin != pytest.approx(changed.iloc[1].pred_margin)


def test_same_date_games_use_pre_date_ratings():
    rows = [big_win(2015, "2015-01-02", "A", "X", neutral=True),
            game(2015, "2015-01-03", "A", "B", gid="d1", neutral=True, home_pts=100, away_pts=300),
            game(2015, "2015-01-03", "A", "C", gid="d2", neutral=True, home_pts=120, away_pts=100),
            game(2015, "2015-01-04", "A", "D", neutral=True)]
    out = walk_elo(frame(*rows), 2015, 2015)
    assert out.iloc[1].pred_margin == pytest.approx(100 / 28)
    assert out.iloc[2].pred_margin == pytest.approx(100 / 28)
    assert out.iloc[3].pred_margin != pytest.approx(100 / 28)


def test_season_regression_pulls_1600_to_1575():
    assert _delta(BIG_MARGIN) == pytest.approx(100.0)  # A ends 2015 at 1600
    rows = [big_win(2015, "2015-01-02", "A", "B", neutral=True),
            game(2016, "2016-01-02", "A", "C", neutral=True)]  # A regresses to 1575, C debuts at 1500
    out = walk_elo(frame(*rows), 2015, 2016)
    assert out.iloc[1].pred_margin == pytest.approx(75 / 28)


def test_blowout_moves_ratings_more_than_close_win():
    def pred_after(margin):
        rows = [game(2015, "2015-01-02", "A", "B", neutral=True, home_pts=100 + margin, away_pts=100),
                game(2015, "2015-01-03", "A", "C", neutral=True)]
        return walk_elo(frame(*rows), 2015, 2015).iloc[1].pred_margin
    assert pred_after(BIG_MARGIN) > pred_after(1.0)


def test_unplayed_and_non_d1_rows_and_out_of_range_seasons():
    rows = [game(2015, "2015-01-02", "A", "B", gid="unplayed", played=False),
            game(2015, "2015-01-03", "A", "B", gid="nonD1", d1_both=False),
            game(2014, "2014-01-02", "A", "B", gid="early"),
            game(2017, "2017-01-02", "A", "B", gid="late"),
            game(2015, "2015-01-04", "A", "C", gid="later")]
    out = walk_elo(frame(*rows), 2015, 2016)
    assert list(out.game_id) == ["unplayed", "later"]
    assert out.iloc[1].pred_margin == pytest.approx(100 / 28)  # unplayed game left A at 1500
