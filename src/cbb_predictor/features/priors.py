"""Preseason prior: last season's final ratings, regressed toward the league mean by how much of the roster returns.

regress = clip(base + (0.5 - returning) * 0.6, min, max): 50% returning -> 0.4 (CFB's default), 0% -> 0.7, 100% -> 0.2.
`returning` is keyed by the same team names as the ratings; a missing or NaN share uses `base_regress`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cbb_predictor.models.ratings import Ratings


def preseason_prior(final_prev: Ratings, returning: pd.Series, base_regress: float = 0.4,
                    min_regress: float = 0.2, max_regress: float = 0.8) -> Ratings:
    def keep(team: str) -> float:
        share = returning.get(team, np.nan)
        reg = base_regress if pd.isna(share) else float(np.clip(base_regress + (0.5 - share) * 0.6, min_regress, max_regress))
        return 1.0 - reg

    k = {t: keep(t) for t in final_prev.off}
    return Ratings(off={t: k[t] * v for t, v in final_prev.off.items()},
                   dfn={t: k[t] * final_prev.dfn[t] for t in k},
                   tempo={t: k[t] * final_prev.tempo.get(t, 0.0) for t in k},
                   league_eff=final_prev.league_eff, league_tempo=final_prev.league_tempo,
                   hca=final_prev.hca, asof=final_prev.asof)
