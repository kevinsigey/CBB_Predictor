"""Tournament outlook: rating scenarios to Selection Sunday, a projected 76-team field per scenario, then the bracket.

Method fixed in docs/preregistration-phase4.md: each scenario draws every team's end-of-season net rating as today's
plus Normal(0, drift_sd); conference tournaments decide automatic bids; the best remaining teams fill the field.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.stats import norm

from cbb_predictor.bracket.engine import simulate_bracket
from cbb_predictor.bracket.field import auto_bids, layout_2027

ROUNDS = {"p_r32": 2, "p_s16": 3, "p_e8": 4, "p_f4": 5, "p_final": 6}


def drift_for(table: dict[int, float], days: float) -> float:
    """SD of net-rating drift over `days`, interpolated in the backtest's table (0 at 0 days, flat past the end)."""
    xs = [0, *sorted(table)]
    return float(np.interp(days, xs, [0.0, *(table[k] for k in sorted(table))]))


def outlook(net: dict, tempo: dict, conf: dict, *, league_tempo: float, sigma: float, drift_sd: float,
            scenarios: int = 200, sims: int = 500, seed: int = 20261210, a: float = 0.0, b: float = 1.0) -> list[dict]:
    """End rating = a + b * net + Normal(0, drift_sd). a=0, b=1 is the shipped symmetric drift; b < 1 pulls
    teams toward the pack (docs/preregistration-outlook-regression.md)."""
    rng = np.random.default_rng(seed)
    teams = [t for t in net if t in conf]
    make, seeds = Counter(), {t: Counter() for t in teams}
    reach = {t: Counter() for t in teams}
    for s in range(scenarios):
        drawn = dict(zip(teams, a + b * np.array([net[t] for t in teams]) + rng.normal(0, drift_sd, len(teams))))
        autos = set(auto_bids(drawn, tempo, conf, league_tempo, sigma, rng).values())
        at_large = [t for t in sorted(teams, key=drawn.get, reverse=True) if t not in autos][: 76 - len(autos)]
        games, seed_of = layout_2027([(t, drawn[t], t in autos) for t in [*autos, *at_large]])

        def p_win(a, b, _site, _date):
            poss = league_tempo + tempo.get(a, 0.0) + tempo.get(b, 0.0)
            return float(norm.cdf(poss * (drawn[a] - drawn[b]) / 100 / sigma))

        res = simulate_bracket(games, p_win, n_sims=sims, seed=seed + s)
        for t, v in res.items():
            make[t] += 1
            seeds[t][seed_of[t]] += 1
            for k, rnd in ROUNDS.items():
                reach[t][k] += v["reach"][rnd]
            reach[t]["p_title"] += v["champion"]
    out = []
    for t in teams:
        if not make[t]:
            continue
        row = {"team": t, "conf": conf[t], "p_make": make[t] / scenarios,
               "seed_mode": seeds[t].most_common(1)[0][0]}
        row.update({k: reach[t][k] / scenarios for k in [*ROUNDS, "p_title"]})
        out.append(row)
    return sorted(out, key=lambda r: (-r["p_title"], -r["p_make"], r["team"]))
