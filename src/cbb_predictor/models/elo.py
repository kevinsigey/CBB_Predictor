"""Candidate C (Elo floor): walk-forward Elo over D-I games.

Spec frozen in docs/preregistration-phase2.md: init 1500, regress 25% to 1500 between seasons,
100-point home edge (0 neutral), K = 20 x MOV multiplier, predicted margin = elo_diff / 28.
A day's games are all predicted from that morning's ratings; results land after the whole day.
"""
from __future__ import annotations

import pandas as pd

START, HCA, REGRESS, K, DIVISOR = 1500.0, 100.0, 0.75, 20.0, 28.0


def walk_elo(games: pd.DataFrame, first: int, last: int) -> pd.DataFrame:
    g = games[games.d1_both & games.season.between(first, last)].sort_values("date", kind="stable")
    ratings: dict[str, float] = {}
    output = []
    prev_season = None
    for _, day in g.groupby("date", sort=True):
        season = int(day.season.iloc[0])
        if prev_season is not None and season != prev_season:
            ratings = {t: START + REGRESS * (r - START) for t, r in ratings.items()}
        prev_season = season

        updates = []
        for row in day.itertuples(index=False):
            home, away = ratings.get(row.home, START), ratings.get(row.away, START)
            elo_diff = home + (0.0 if row.neutral else HCA) - away
            output.append((row.season, row.date, row.game_id, elo_diff / DIVISOR))
            if not row.played:
                continue
            margin = row.home_pts - row.away_pts
            home_won = 1.0 if margin > 0 else 0.0
            winner_diff = elo_diff if home_won else -elo_diff
            mult = ((abs(margin) + 3) ** 0.8) / (7.5 + 0.006 * winner_diff)
            expected = 1 / (1 + 10 ** (-elo_diff / 400))
            delta = K * mult * (home_won - expected)
            updates.extend(((row.home, delta), (row.away, -delta)))

        for team, delta in updates:
            ratings[team] = ratings.get(team, START) + delta

    return pd.DataFrame(output, columns=["season", "date", "game_id", "pred_margin"])
