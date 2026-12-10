"""Returning-minutes share: how much of last season's floor time comes back to the same team.

"Appears in season s" means appears in the season's first `days` days (`early_roster`): the opening roster, known before
the prior is used. Reading the whole season would count a returner injured in December as gone (outcome knowledge),
and the backtest would see a different roster from the live run.
"""
from __future__ import annotations

import pandas as pd


def returning_minutes(prev: pd.DataFrame, cur: pd.DataFrame) -> pd.Series:
    """Share in [0, 1] of each team's season s-1 minutes played by athletes who appear for the same team_id in season s.

    Indexed by every team_id in `cur`; a team with no s-1 minutes (new to D-I) is NaN.
    """
    back = set(zip(cur.team_id, cur.athlete_id))
    p = prev.assign(ret=[(t, a) in back for t, a in zip(prev.team_id, prev.athlete_id)])
    total = p.groupby("team_id").minutes.sum()
    kept = p[p.ret].groupby("team_id").minutes.sum().reindex(total.index, fill_value=0.0)
    share = (kept / total.where(total > 0)).astype(float)
    return share.reindex(pd.Index(cur.team_id.unique(), name="team_id"))


def early_roster(cur: pd.DataFrame, days: int = 14) -> pd.DataFrame:
    """Player box rows from the first `days` days of the season."""
    start = cur.game_date.min()
    return cur[cur.game_date < start + pd.Timedelta(days=days)]
