"""Returning-minutes share: how much of last season's floor time comes back to the same team.

"Appears in season s" uses the whole season's box scores as a stand-in for the preseason roster, which is public
before tip-off. That is a roster approximation, not result leakage.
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
