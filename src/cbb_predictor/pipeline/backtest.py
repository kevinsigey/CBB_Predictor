"""Causal daily walk-forward: for each game date d, fit on games before d (same season, plus the prior) and predict d.

Raw output goes to data/predictions/raw_{season}.parquet. Phase 1 has no correction layer, so there is no other file.
"""
from __future__ import annotations

from datetime import timedelta

import pandas as pd

from cbb_predictor.config import DATA
from cbb_predictor.models.ratings import Params, Ratings, fit_ratings, predict

OUT_DIR = DATA / "predictions"
COLUMNS = ["season", "date", "game_id", "home", "away", "neutral", "pred_margin", "pred_total",
           "tv_margin", "tv_total", "actual_margin", "actual_total", "home_rank", "away_rank"]


def walk_season(season: int, games: pd.DataFrame, prior: Ratings | None, params: Params = Params()) -> pd.DataFrame:
    g = games[(games.season == season) & games.d1_both]
    out = []
    for d, day in g.groupby("date", sort=True):
        r = fit_ratings(g, d.date(), prior, params)
        net = sorted(r.off, key=lambda t: r.dfn[t] - r.off[t])  # best first; dfn is points allowed
        rank = {t: i + 1 for i, t in enumerate(net)}
        for row in day.itertuples():
            m, t = predict(r, row.home, row.away, row.neutral)
            out.append({"season": season, "date": d, "game_id": row.game_id, "home": row.home, "away": row.away,
                        "neutral": row.neutral, "pred_margin": m, "pred_total": t,
                        "tv_margin": row.tv_home_pts - row.tv_away_pts, "tv_total": row.tv_home_pts + row.tv_away_pts,
                        "actual_margin": row.home_pts - row.away_pts, "actual_total": row.home_pts + row.away_pts,
                        "home_rank": rank.get(row.home), "away_rank": rank.get(row.away)})
    df = pd.DataFrame(out, columns=COLUMNS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_DIR / f"raw_{season}.parquet", index=False)
    return df


def final_ratings(season: int, games: pd.DataFrame, prior: Ratings | None, params: Params = Params()) -> Ratings:
    g = games[games.season == season]
    return fit_ratings(g, (g.date.max() + timedelta(days=1)).date(), prior, params)
