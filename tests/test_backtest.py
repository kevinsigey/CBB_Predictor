import numpy as np
import pandas as pd

from cbb_predictor.pipeline import backtest
from cbb_predictor.pipeline.backtest import COLUMNS, walk_season


def season():
    rows = []
    for d, games in [("2026-11-03", [("A", "B"), ("C", "D")]), ("2026-11-05", [("B", "C"), ("D", "A")]),
                     ("2026-11-07", [("A", "C"), ("B", "D")])]:
        for i, (h, a) in enumerate(games):
            rows.append({"season": 2027, "game_id": f"{d}{i}", "date": pd.Timestamp(d), "home": h, "away": a,
                         "neutral": False, "d1_both": True, "played": True, "poss": 70.0,
                         "home_pts": 80.0 + i, "away_pts": 70.0, "tv_home_pts": 75.0, "tv_away_pts": 70.0})
    return pd.DataFrame(rows)


def test_a_game_is_predicted_without_its_own_result(tmp_path, monkeypatch):
    monkeypatch.setattr(backtest, "OUT_DIR", tmp_path)
    g = season()
    base = walk_season(2027, g, None)
    g2 = g.copy()
    g2.loc[g2.game_id == "2026-11-050", "home_pts"] = 200.0
    out = walk_season(2027, g2, None)
    key = lambda df: df.set_index("game_id").loc["2026-11-050", "pred_margin"]
    assert key(out) == key(base)
    assert out.set_index("game_id").loc["2026-11-070", "pred_margin"] != base.set_index("game_id").loc["2026-11-070", "pred_margin"]


def test_unplayed_games_predicted_with_nan_actuals(tmp_path, monkeypatch):
    monkeypatch.setattr(backtest, "OUT_DIR", tmp_path)
    g = season()
    g.loc[g.date == pd.Timestamp("2026-11-07"), ["played", "home_pts", "away_pts"]] = [False, np.nan, np.nan]
    out = walk_season(2027, g, None)
    last = out[out.date == pd.Timestamp("2026-11-07")]
    assert len(last) == 2 and last.actual_margin.isna().all() and last.pred_margin.notna().all()


def test_raw_file_written_with_exact_columns(tmp_path, monkeypatch):
    monkeypatch.setattr(backtest, "OUT_DIR", tmp_path)
    walk_season(2027, season(), None)
    df = pd.read_parquet(tmp_path / "raw_2027.parquet")
    assert list(df.columns) == COLUMNS
    assert set(df.tv_margin) == {5.0} and set(df.tv_total) == {145.0}


def test_ranks_are_from_ratings_at_prediction_time(tmp_path, monkeypatch):
    monkeypatch.setattr(backtest, "OUT_DIR", tmp_path)
    out = walk_season(2027, season(), None)
    first = out[out.date == pd.Timestamp("2026-11-03")]
    assert first.home_rank.isna().all()                 # nobody is rated before the first game
    last = out[out.date == pd.Timestamp("2026-11-07")]
    assert set(last.home_rank) | set(last.away_rank) == {1, 2, 3, 4}


def test_out_dir_none_writes_nothing_and_a_dir_is_honoured(tmp_path, monkeypatch):
    monkeypatch.setattr(backtest, "OUT_DIR", tmp_path / "default")
    walk_season(2027, season(), None, out_dir=None)
    assert not (tmp_path / "default").exists()
    walk_season(2027, season(), None, out_dir=tmp_path / "cand")
    assert (tmp_path / "cand" / "raw_2027.parquet").exists()
