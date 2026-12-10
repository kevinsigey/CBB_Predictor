import numpy as np
import pandas as pd
import pytest

from cbb_predictor.models.residual import FEATURES, add_features, walk_residual
from cbb_predictor.pipeline.backtest import COLUMNS


def frame(spec):
    rows = []
    for season, date, home, away, actual in spec:
        rows.append({
            "season": season, "date": pd.Timestamp(date), "game_id": f"{season}-{date}-{home}-{away}",
            "home": home, "away": away, "neutral": 0, "pred_margin": 2.0, "pred_total": 140.0,
            "tv_margin": np.nan, "tv_total": np.nan, "actual_margin": actual, "actual_total": np.nan,
            "home_rank": 1.0, "away_rank": 2.0,
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def constant_frame(last_season=2016):
    spec = []
    for season in range(2012, last_season + 1):
        for i in range(12):
            spec.append((season, f"{season}-11-{i + 1:02d}", f"H{i % 4}", f"A{i % 4}", 5.0))  # pred_margin 2 + 3
    return frame(spec)


def test_rest_days_span_home_and_away_and_cap_at_10():
    pred = frame([
        (2015, "2015-11-01", "A", "B", 5.0),
        (2015, "2015-11-03", "C", "A", 5.0),
        (2015, "2015-11-13", "A", "D", 5.0),
        (2015, "2016-01-01", "A", "E", 5.0),
    ])
    pred.loc[0, "home_rank"] = np.nan

    f = add_features(pred)

    assert f is not pred
    assert f.home_rest.tolist() == [10, 10, 10, 10]
    assert f.away_rest.tolist() == [10, 2, 10, 10]   # A's away game 2 days after its home game
    assert f.day_of_season.tolist() == [0, 2, 12, 61]
    assert f.neutral.dtype.kind in "iu"
    assert np.isnan(f.loc[0, "home_rank"])
    assert np.isnan(pred.loc[0, "home_rank"])


def test_walk_residual_corrects_a_constant_plus_three():
    pred = constant_frame(2015)

    out = walk_residual(pred, 2015, 2015)

    assert set(out.season) == {2015}
    assert len(out) == len(pred[pred.season == 2015])
    assert (out.base_margin == pred[pred.season == 2015].pred_margin.to_numpy()).all()
    assert (out.pred_margin - out.base_margin - 3.0).abs().max() < 0.5
    assert FEATURES == ["pred_margin", "pred_total", "home_rank", "away_rank", "neutral", "home_rest",
                        "away_rest", "day_of_season"]


def test_training_never_uses_test_season_or_later():
    pred = constant_frame()

    out = walk_residual(pred, 2014, 2015)
    changed = pred.copy()
    later = changed.season >= 2015
    changed.loc[later, "actual_margin"] += 50.0
    out2 = walk_residual(changed, 2014, 2015)

    pd.testing.assert_series_equal(out.pred_margin, out2.pred_margin)


def test_no_training_rows_raises():
    with pytest.raises(ValueError):
        walk_residual(constant_frame(), 2012, 2012)
