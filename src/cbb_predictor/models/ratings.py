"""Opponent-adjusted, tempo-free efficiency ratings (Torvik/KenPom style), fitted by weighted ridge toward a prior.

Efficiency: two rows per game (each side's offence). Target 100*pts/poss minus the weighted league mean, minus the
prior's off[team] + dfn[opp]. Design: +1 off[team], +1 dfn[opp], hca = +1 home / -1 away / 0 neutral. Recency weights
0.5 ** (age_days / half_life_days). Team columns are penalised toward the prior (alpha pseudo-games); hca is penalised toward
the prior's hca (or 3.0 cold) with hca_alpha, so opening-week buy-games can't inflate it; the league mean is not penalised. Tempo: one row per game, possessions minus league mean, +1 tempo[home] +1 tempo[away].
dfn is points ALLOWED per 100 relative to league: higher is worse. Teams are keyed by whatever names the frame uses.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import lsqr


@dataclass(frozen=True)
class Params:
    half_life_days: float = 45.0
    alpha: float = 10.0
    hca_alpha: float = 300.0  # pseudo-rows holding home court at the prior's value until enough games say otherwise
    margin_cap: float | None = None  # cap |home - away| points per 100 poss per game, total kept (prereg blowout-cap)


# Phase 2 race winner (docs/phase2-eval.md): A-tuned. Params() stays the Phase 1 baseline A.
SHIPPED = Params(half_life_days=90.0, alpha=5.0)


@dataclass
class Ratings:
    off: dict[str, float]
    dfn: dict[str, float]
    tempo: dict[str, float]
    league_eff: float
    league_tempo: float
    hca: float
    asof: date


LEAGUE_EFF, LEAGUE_TEMPO, DEFAULT_HCA = 105.0, 68.0, 3.0  # used only when there are no games at all


def _solve(X, y, w, pen: np.ndarray) -> np.ndarray:
    """Weighted least squares with a ridge penalty `pen[j]` on column j (0 = unpenalised), toward zero."""
    sw = np.sqrt(w)
    A = sparse.diags(sw) @ X
    b = sw * y
    cols = np.flatnonzero(pen)
    P = sparse.csr_matrix((np.sqrt(pen[cols]), (np.arange(len(cols)), cols)), shape=(len(cols), X.shape[1]))
    A = sparse.vstack([A, P]).tocsr()
    b = np.concatenate([b, np.zeros(len(cols))])
    return lsqr(A, b, atol=1e-10, btol=1e-10, iter_lim=10000)[0]


def fit_ratings(games: pd.DataFrame, asof: date, prior: Ratings | None, params: Params = Params()) -> Ratings:
    g = games[games.played & games.d1_both & (games.date < pd.Timestamp(asof))]
    p_off = prior.off if prior else {}
    p_dfn = prior.dfn if prior else {}
    p_tmp = prior.tempo if prior else {}
    if g.empty:
        return Ratings(dict(p_off), dict(p_dfn), dict(p_tmp),
                       prior.league_eff if prior else LEAGUE_EFF, prior.league_tempo if prior else LEAGUE_TEMPO,
                       prior.hca if prior else DEFAULT_HCA, asof)
    teams = sorted(set(g.home) | set(g.away) | set(p_off))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    age = (pd.Timestamp(asof) - g.date).dt.days.to_numpy()
    w_game = 0.5 ** (age / params.half_life_days)
    h = g.home.map(idx).to_numpy()
    a = g.away.map(idx).to_numpy()
    side = np.where(g.neutral.to_numpy(), 0.0, 1.0)
    poss = g.poss.to_numpy()

    # efficiency: rows for home offence then away offence
    e_h, e_a = 100 * g.home_pts.to_numpy() / poss, 100 * g.away_pts.to_numpy() / poss
    if params.margin_cap is not None:
        mid, half = (e_h + e_a) / 2, np.clip(e_h - e_a, -params.margin_cap, params.margin_cap) / 2
        e_h, e_a = mid + half, mid - half
    eff = np.concatenate([e_h, e_a])
    w = np.concatenate([w_game, w_game])
    league_eff = float(np.average(eff, weights=w))
    tm, op = np.concatenate([h, a]), np.concatenate([a, h])
    hca_col = np.concatenate([side, -side])
    hca0 = prior.hca if prior else DEFAULT_HCA
    prior_part = np.array([p_off.get(teams[t], 0.0) + p_dfn.get(teams[o], 0.0) for t, o in zip(tm, op)]) + hca0 * hca_col
    m = len(eff)
    rows = np.arange(m)
    X = sparse.csr_matrix((np.concatenate([np.ones(m), np.ones(m), hca_col]),
                           (np.concatenate([rows, rows, rows]), np.concatenate([tm, n + op, np.full(m, 2 * n)]))),
                          shape=(m, 2 * n + 1))
    pen = np.concatenate([np.full(2 * n, params.alpha), [params.hca_alpha]])
    beta = _solve(X, eff - league_eff - prior_part, w, pen)
    off = {t: p_off.get(t, 0.0) + beta[i] for t, i in idx.items()}
    dfn = {t: p_dfn.get(t, 0.0) + beta[n + i] for t, i in idx.items()}

    # tempo
    league_tempo = float(np.average(poss, weights=w_game))
    k = len(poss)
    r2 = np.arange(k)
    Xt = sparse.csr_matrix((np.ones(2 * k), (np.concatenate([r2, r2]), np.concatenate([h, a]))), shape=(k, n))
    prior_t = np.array([p_tmp.get(teams[x], 0.0) + p_tmp.get(teams[y], 0.0) for x, y in zip(h, a)])
    bt = _solve(Xt, poss - league_tempo - prior_t, w_game, np.full(n, params.alpha))
    tempo = {t: p_tmp.get(t, 0.0) + bt[i] for t, i in idx.items()}
    return Ratings(off, dfn, tempo, league_eff, league_tempo, hca0 + float(beta[2 * n]), asof)


def predict(r: Ratings, home: str, away: str, neutral: bool) -> tuple[float, float]:
    """(home margin, total) in points. A team with no rating counts as league average."""
    poss = r.league_tempo + r.tempo.get(home, 0.0) + r.tempo.get(away, 0.0)
    adv = 0.0 if neutral else r.hca
    h = poss * (r.league_eff + r.off.get(home, 0.0) + r.dfn.get(away, 0.0) + adv) / 100
    a = poss * (r.league_eff + r.off.get(away, 0.0) + r.dfn.get(home, 0.0) - adv) / 100
    return h - a, h + a
