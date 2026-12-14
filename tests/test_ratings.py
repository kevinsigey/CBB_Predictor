from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from cbb_predictor.models.ratings import Params, Ratings, fit_ratings, predict

RNG = np.random.default_rng(7)
TEAMS = [f"T{i}" for i in range(40)]
TRUE_OFF = dict(zip(TEAMS, RNG.normal(0, 6, 40)))
TRUE_DEF = dict(zip(TEAMS, RNG.normal(0, 6, 40)))
HCA = 3.0
START = date(2026, 11, 3)


def synth(seed=1, neutral_every=0):
    rng = np.random.default_rng(seed)
    rows, k = [], 0
    for rep in range(2):
        for i, h in enumerate(TEAMS):
            for a in TEAMS[i + 1:]:
                home, away = (h, a) if rep == 0 else (a, h)
                neutral = neutral_every and k % neutral_every == 0
                poss = 68 + rng.normal(0, 3)
                adv = 0 if neutral else HCA
                hp = poss * (105 + TRUE_OFF[home] + TRUE_DEF[away] + adv + rng.normal(0, 8)) / 100
                ap = poss * (105 + TRUE_OFF[away] + TRUE_DEF[home] - adv + rng.normal(0, 8)) / 100
                rows.append({"season": 2027, "game_id": f"g{k}", "date": pd.Timestamp(START + timedelta(days=k % 110)),
                             "home": home, "away": away, "neutral": bool(neutral), "d1_both": True, "played": True,
                             "poss": poss, "home_pts": hp, "away_pts": ap})
                k += 1
    return pd.DataFrame(rows)


GAMES = synth()
ASOF = date(2027, 3, 1)


def test_recovers_planted_ratings():
    r = fit_ratings(GAMES, ASOF, None)
    assert abs(r.hca - HCA) < 0.6
    assert np.corrcoef([TRUE_OFF[t] for t in TEAMS], [r.off[t] for t in TEAMS])[0, 1] > 0.95
    assert np.corrcoef([TRUE_DEF[t] for t in TEAMS], [r.dfn[t] for t in TEAMS])[0, 1] > 0.95


def test_no_lookahead():
    d = date(2027, 1, 15)
    later = GAMES[GAMES.date >= pd.Timestamp(d)].assign(home_pts=500.0)
    r1 = fit_ratings(GAMES[GAMES.date < pd.Timestamp(d)], d, None)
    r2 = fit_ratings(pd.concat([GAMES[GAMES.date < pd.Timestamp(d)], later]), d, None)
    assert r1 == r2


def test_neutral_has_no_home_edge():
    r = Ratings(off={"A": 1.0, "B": 1.0}, dfn={"A": 0.0, "B": 0.0}, tempo={"A": 0.0, "B": 0.0},
                league_eff=105.0, league_tempo=68.0, hca=3.0, asof=ASOF)
    assert predict(r, "A", "B", True)[0] == pytest.approx(0, abs=1e-9)
    assert predict(r, "A", "B", False)[0] > 0


def test_unknown_team_falls_back():
    m, t = predict(fit_ratings(GAMES, ASOF, None), "NEW", "NEW2", False)
    assert np.isfinite(m) and np.isfinite(t)


def test_prior_dominates_with_no_games():
    prior = fit_ratings(GAMES, ASOF, None)
    r = fit_ratings(GAMES.iloc[0:0], date(2027, 11, 3), prior)
    assert r.off == prior.off and r.dfn == prior.dfn and r.tempo == prior.tempo


def test_unplayed_and_non_d1_rows_are_ignored():
    junk = GAMES.head(30).assign(played=False, home_pts=np.nan, away_pts=np.nan)
    junk2 = GAMES.head(30).assign(d1_both=False, home_pts=999.0)
    assert fit_ratings(pd.concat([GAMES, junk, junk2]), ASOF, None) == fit_ratings(GAMES, ASOF, None)


def test_home_court_does_not_absorb_opening_week_buy_games():
    """Opening week: strong hosts crush weak visitors. With few games, the margin belongs to team strength, not home court."""
    rows = []
    for i in range(8):
        rows.append({"season": 2027, "game_id": f"b{i}", "date": pd.Timestamp("2026-11-03"), "home": f"BIG{i}",
                     "away": f"SMALL{i}", "neutral": False, "d1_both": True, "played": True, "poss": 70.0,
                     "home_pts": 90.0, "away_pts": 60.0})
    r = fit_ratings(pd.DataFrame(rows), date(2026, 11, 4), None)
    assert abs(r.hca - 3.0) < 1.5


def test_margin_cap_limits_a_blowout_and_keeps_the_total():
    g = GAMES.copy()
    i = g.index[(g.home == "T0") & (g.away == "T1")][0]
    g.loc[i, ["home_pts", "away_pts"]] = [g.loc[i, "poss"] * 1.6, g.loc[i, "poss"] * 0.6]  # +100 per 100 poss
    plain = fit_ratings(g, ASOF, None, Params())
    capped = fit_ratings(g, ASOF, None, Params(margin_cap=60.0))  # only the planted game exceeds 60
    gap = lambda r: (r.off["T0"] - r.dfn["T0"]) - (r.off["T1"] - r.dfn["T1"])  # noqa: E731
    assert gap(capped) < gap(plain) - 0.3
    assert capped.league_eff == pytest.approx(plain.league_eff)
    same = fit_ratings(GAMES, ASOF, None, Params(margin_cap=1000.0))
    base = fit_ratings(GAMES, ASOF, None, Params())
    assert same.off == pytest.approx(base.off)
