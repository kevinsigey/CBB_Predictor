import numpy as np
import pandas as pd
import pytest

from cbb_predictor.evaluate.calibration import bucket_calibration, calibration_gap
from cbb_predictor.evaluate.paired_bootstrap import (
    DEFAULT_SEED,
    paired_bootstrap,
    paired_gap_bootstrap,
)
from cbb_predictor.evaluate.probabilities import sigma_for, win_prob
from cbb_predictor.evaluate.ship_rule import ship_decision


def test_identical_models_do_not_improve_and_ci_contains_zero():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200).astype(float)
    p = rng.uniform(0.1, 0.9, 200)
    res = paired_bootstrap(y, p, p.copy(), "brier", n_resamples=200)
    assert res["improved"] is False
    assert res["ci_low"] <= 0 <= res["ci_high"]


def test_strictly_smaller_mae_improves_on_500_games():
    rng = np.random.default_rng(3)
    y = rng.uniform(-10, 10, 500)
    baseline = y + rng.choice([-1.0, 1.0], 500) * 2.0
    candidate = y.copy()  # zero error on every game
    res = paired_bootstrap(y, baseline, candidate, "mae", n_resamples=500, seed=7)
    assert res["improved"] is True
    assert res["ci_high"] < 0


def test_seed_is_preregistered():
    assert DEFAULT_SEED == 20261210


def test_bucket_calibration_partitions_and_gap_is_worst():
    rng = np.random.default_rng(11)
    p = rng.uniform(0, 1, 100)
    y = (rng.uniform(0, 1, 100) < p).astype(float)
    table = bucket_calibration(y, p, n_buckets=5)
    assert sum(row["n"] for row in table) == 100
    assert [row["predicted"] for row in table] == sorted(row["predicted"] for row in table)
    assert calibration_gap(y, p, 5) == pytest.approx(
        max(abs(row["gap"]) for row in table)
    )


def test_paired_gap_bootstrap_of_identical_predictions_is_not_widened():
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 200).astype(float)
    p = rng.uniform(0.1, 0.9, 200)
    res = paired_gap_bootstrap(y, p, p.copy(), n_resamples=200)
    assert res["difference"] == pytest.approx(0.0)
    assert res["widened"] is False


def _boot(improved, ci_low, ci_high, lower_is_better=True):
    return {
        "improved": improved,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "lower_is_better": lower_is_better,
    }


def test_ship_decision_ships_when_one_improves_and_none_is_worse():
    boot = {
        "win auc": _boot(True, 0.01, 0.05, lower_is_better=False),
        "win log loss": _boot(True, -0.03, -0.01),
        "margin mae": _boot(False, -0.2, 0.2),  # level, not worse
    }
    decision = ship_decision(boot, gap=0.04, baseline_gap=0.04)
    assert decision["worse"] == []
    assert decision["ships"] is True


def test_ship_decision_reports_gap_ok():
    boot = {
        "win auc": _boot(True, 0.01, 0.05, lower_is_better=False),
        "win log loss": _boot(True, -0.03, -0.01),
    }
    assert ship_decision(boot, gap=0.0591, baseline_gap=0.0591)["gap_ok"] is True
    assert ship_decision(boot, gap=0.06, baseline_gap=0.06)["gap_ok"] is False
    assert ship_decision(boot, gap=0.04, baseline_gap=0.05, gap_widened=True)["gap_ok"] is False


def test_ship_decision_refuses_when_a_metric_is_significantly_worse():
    boot = {
        "win auc": _boot(True, 0.01, 0.05, lower_is_better=False),
        "win log loss": _boot(True, -0.03, -0.01),
        "total mae": _boot(False, 0.5, 1.0),  # wholly on the worse side
    }
    decision = ship_decision(boot, gap=0.04, baseline_gap=0.04)
    assert "total mae" in decision["worse"]
    assert decision["ships"] is False


def test_win_prob():
    assert win_prob(0, 11) == pytest.approx(0.5)
    assert win_prob(11, 11) == pytest.approx(0.8413, abs=1e-4)


def test_sigma_for_ignores_target_season_and_later():
    df = pd.DataFrame(
        {
            "season": [2010, 2011, 2012, 2015, 2016],
            "actual_margin": [10.0, 12.0, 8.0, 100.0, -100.0],
            "pred_margin": [7.0, 9.0, 5.0, 0.0, 0.0],
        }
    )
    expected = pd.Series([3.0, 3.0, 3.0]).std(ddof=1)
    assert sigma_for(df, 2015) == pytest.approx(expected)


def test_sigma_for_raises_with_fewer_than_two_rows():
    df = pd.DataFrame(
        {
            "season": [2010, 2015, 2016],
            "actual_margin": [10.0, 100.0, 100.0],
            "pred_margin": [7.0, 0.0, np.nan],
        }
    )
    with pytest.raises(ValueError):
        sigma_for(df, 2015)
