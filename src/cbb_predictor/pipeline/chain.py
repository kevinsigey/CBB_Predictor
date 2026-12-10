"""The season chain: cold start in `first`, then each season's prior = regressed final ratings of the one before.

Returns every season's causal walk-forward output (first..last) in one frame.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd

from cbb_predictor.data import teams
from cbb_predictor.features.priors import preseason_prior
from cbb_predictor.models.ratings import SHIPPED, Params
from cbb_predictor.pipeline.backtest import final_ratings, walk_season


def returning_by_torvik(season: int) -> pd.Series:
    """Returning-minutes share per Torvik team name (hoopR prev season vs the opening two weeks of `season`)."""
    from cbb_predictor.data.hoopr import fetch_player_box
    from cbb_predictor.features.returning import early_roster, returning_minutes

    s = returning_minutes(fetch_player_box(season - 1), early_roster(fetch_player_box(season)))
    names = {}
    for espn_id, share in s.items():
        try:
            names[teams.by_espn(espn_id)["torvik_name"]] = share
        except KeyError:
            pass  # not a current D-I team: the prior uses the base regression
    return pd.Series(names, dtype=float)


def run_chain(games: pd.DataFrame, first: int, last: int, params: Params = SHIPPED, base_regress: float = 0.3,
              returning_fn: Callable[[int], pd.Series] = returning_by_torvik, out_dir: Path | None = None) -> pd.DataFrame:
    prior, out = None, []
    for season in range(first, last + 1):
        out.append(walk_season(season, games, prior, params, out_dir=out_dir))
        if season < last:
            prior = preseason_prior(final_ratings(season, games, prior, params), returning_fn(season + 1), base_regress)
    return pd.concat(out, ignore_index=True)
