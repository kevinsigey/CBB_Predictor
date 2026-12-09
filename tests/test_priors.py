from datetime import date

import numpy as np
import pandas as pd
import pytest

from cbb_predictor.features.priors import preseason_prior
from cbb_predictor.models.ratings import Ratings

FINAL = Ratings(off={"A": 10.0, "B": 10.0, "C": 10.0}, dfn={"A": -5.0, "B": -5.0, "C": -5.0},
                tempo={"A": 2.0, "B": 2.0, "C": 2.0}, league_eff=105.0, league_tempo=68.0, hca=3.2, asof=date(2026, 4, 8))


def test_half_returning_keeps_sixty_percent():
    p = preseason_prior(FINAL, pd.Series({"A": 0.5}))
    assert p.off["A"] == pytest.approx(6.0) and p.dfn["A"] == pytest.approx(-3.0) and p.tempo["A"] == pytest.approx(1.2)


def test_more_returning_keeps_more():
    p = preseason_prior(FINAL, pd.Series({"A": 1.0, "B": 0.0}))
    assert p.off["A"] == pytest.approx(8.0) and p.off["B"] == pytest.approx(3.0)


def test_nan_share_uses_base_regress():
    assert preseason_prior(FINAL, pd.Series({"C": np.nan})).off["C"] == pytest.approx(6.0)


def test_team_missing_from_final_is_zero():
    assert preseason_prior(FINAL, pd.Series({"NEW": 0.9})).off.get("NEW", 0.0) == 0.0


def test_league_constants_carry_over():
    p = preseason_prior(FINAL, pd.Series(dtype=float))
    assert (p.league_eff, p.league_tempo, p.hca) == (105.0, 68.0, 3.2)
