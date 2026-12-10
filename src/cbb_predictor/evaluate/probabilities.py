"""Win probabilities from predicted margins (preregistration §Probabilities)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def win_prob(pred_margin, sigma: float) -> np.ndarray:
    return norm.cdf(np.asarray(pred_margin, dtype=float) / sigma)


def sigma_for(df: pd.DataFrame, season: int, first: int = 2010) -> float:
    """Std (ddof=1) of prior seasons' (actual_margin - pred_margin) residuals.

    Only rows with `first <= season < target` and both columns non-null count;
    the target season and later are excluded so the probability never sees the
    season it is scoring.
    """
    prior = df.loc[
        (df.season >= first) & (df.season < season),
        ["actual_margin", "pred_margin"],
    ].dropna()
    resid = prior["actual_margin"] - prior["pred_margin"]
    if len(resid) < 2:
        raise ValueError(f"need at least 2 prior residuals for season {season}, got {len(resid)}")
    return float(resid.std(ddof=1))
