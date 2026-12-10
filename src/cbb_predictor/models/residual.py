"""Gradient-boosted correction on top of the Phase 1 margin predictions (candidate B)."""
from __future__ import annotations

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


FEATURES = ["pred_margin", "pred_total", "home_rank", "away_rank", "neutral", "home_rest", "away_rest",
            "day_of_season"]


def add_features(pred: pd.DataFrame) -> pd.DataFrame:
    """Copy of a walk_season frame with rest days, day_of_season and an int neutral column."""
    out = pred.copy()
    date = pd.to_datetime(out["date"])
    out["neutral"] = out["neutral"].astype(int)
    out["day_of_season"] = (date - date.groupby(out["season"]).transform("min")).dt.days.astype(int)

    sides = pd.concat([
        pd.DataFrame({"season": out["season"], "game_id": out["game_id"], "date": date, "team": out["home"]}),
        pd.DataFrame({"season": out["season"], "game_id": out["game_id"], "date": date, "team": out["away"]}),
    ], ignore_index=True).sort_values(["season", "team", "date"])
    sides["rest"] = sides.groupby(["season", "team"])["date"].diff().dt.days.fillna(10).clip(upper=10).astype(int)
    rest = sides.set_index(["season", "game_id", "team"])["rest"]
    out["home_rest"] = rest.reindex(pd.MultiIndex.from_arrays([out["season"], out["game_id"], out["home"]])).to_numpy()
    out["away_rest"] = rest.reindex(pd.MultiIndex.from_arrays([out["season"], out["game_id"], out["away"]])).to_numpy()
    return out


def walk_residual(pred: pd.DataFrame, first_test: int, last_test: int, first_train: int = 2010) -> pd.DataFrame:
    """For each test season, fit on earlier seasons' true residuals and add the predicted residual to the margin."""
    feat = add_features(pred)
    parts = []
    for season in range(first_test, last_test + 1):
        train = feat[(feat.season >= first_train) & (feat.season < season) & feat.actual_margin.notna()]
        if train.empty:
            raise ValueError(f"no training rows for season {season}")
        model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=3, random_state=0)
        model.fit(train[FEATURES], train.actual_margin - train.pred_margin)
        test = pred[pred.season == season].copy()
        test["base_margin"] = test["pred_margin"]
        test["pred_margin"] = test["pred_margin"] + model.predict(feat.loc[pred.season == season, FEATURES])
        parts.append(test)
    return pd.concat(parts)
