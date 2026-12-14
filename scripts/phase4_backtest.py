"""Phase 4 P(advance) backtest, exactly as docs/preregistration-phase4.md fixes it. Writes docs/phase4-backtest.md
and the raw per-event probabilities to data/predictions/phase4/events.parquet.

    PYTHONPATH=src uv run --python 3.11 python scripts/phase4_backtest.py
"""
from __future__ import annotations

import glob
import json
from datetime import date

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from cbb_predictor.bracket.engine import simulate_bracket
from cbb_predictor.config import DATA
from cbb_predictor.data.torvik import load_seasons
from cbb_predictor.data.tourney import build_bracket, fetch_year
from cbb_predictor.evaluate.paired_bootstrap import cluster_bootstrap
from cbb_predictor.evaluate.probabilities import sigma_for
from cbb_predictor.features.priors import preseason_prior
from cbb_predictor.models.ratings import SHIPPED, fit_ratings, predict
from cbb_predictor.pipeline.backtest import final_ratings
from cbb_predictor.pipeline.chain import returning_by_torvik

SEED, N_SIMS, BASE_REGRESS = 20261210, 100_000, 0.3
YEARS = [y for y in range(2010, 2027) if y != 2020]
EVAL = [y for y in YEARS if y >= 2011]
EVENTS = {"r32": 2, "s16": 3, "e8": 4, "f4": 5, "final": 6}
CLIP = 1e-6
DRIFT_DAYS = list(range(7, 133, 7))


def seed_beta(games: list[tuple[int, int, int]]) -> float:
    """MLE beta for P(a beats b) = Phi(beta * (seed_b - seed_a)) over (seed_a, seed_b, a_won)."""
    d = np.array([b - a for a, b, _ in games], float)
    y = np.array([w for _, _, w in games], float)

    def nll(beta: float) -> float:
        p = np.clip(norm.cdf(beta * d), CLIP, 1 - CLIP)
        return -float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))

    return float(minimize_scalar(nll, bounds=(0.0, 2.0), method="bounded").x)


def net(r, t: str) -> float:
    return r.off.get(t, 0.0) - r.dfn.get(t, 0.0)


def main() -> None:
    games = load_seasons(range(2008, 2027))
    tuned = pd.concat(pd.read_parquet(p) for p in sorted(glob.glob(str(DATA / "predictions" / "A-tuned" / "raw_*.parquet"))))
    priors, prior = {}, None
    for s in range(2008, 2027):
        priors[s] = prior
        prior = preseason_prior(final_ratings(s, games, prior, SHIPPED), returning_by_torvik(s + 1), BASE_REGRESS)

    events, played, drift = [], [], []
    for y in YEARS:
        rows = fetch_year(y)
        bracket, seeds, reached, champ = build_bracket(rows)
        start = date.fromisoformat(min(r["date"] for r in rows))
        season = games[games.season == y]
        r = fit_ratings(season, start, priors[y], SHIPPED)
        missing = [t for t in seeds if t not in r.off]
        if missing:
            raise SystemExit(f"{y}: no rating for {missing}")
        for d in DRIFT_DAYS:  # how far a team's net moves over the last d days before the tournament
            early = fit_ratings(season, pd.Timestamp(start) - pd.Timedelta(days=d), priors[y], SHIPPED)
            drift += [{"year": y, "days": d, "delta": net(r, t) - net(early, t)} for t in r.off if t in early.off]
        for row in rows:
            (a, sa), (b, sb) = row["teams"]
            played.append({"year": y, "a": a, "b": b, "seed_a": sa, "seed_b": sb, "a_won": int(row["winner"] == a),
                           "date": row["date"], "margin_model": predict(r, a, b, True)[0]})
        if y not in EVAL:
            continue
        sigma = sigma_for(tuned, y, first=2010)
        beta = seed_beta([(g["seed_a"], g["seed_b"], g["a_won"]) for g in played if g["year"] < y])
        p_model = simulate_bracket(bracket, lambda a, b, s, d: float(norm.cdf(predict(r, a, b, True)[0] / sigma)), N_SIMS, SEED)
        p_seed = simulate_bracket(bracket, lambda a, b, s, d: float(norm.cdf(beta * (seeds[b] - seeds[a]))), N_SIMS, SEED)
        for t in seeds:
            for name, rnd in EVENTS.items():
                events.append({"year": y, "team": t, "seed": seeds[t], "event": name, "y": int(reached[t] >= rnd),
                               "model": p_model[t]["reach"][rnd], "seed_base": p_seed[t]["reach"][rnd]})
            events.append({"year": y, "team": t, "seed": seeds[t], "event": "title", "y": int(t == champ),
                           "model": p_model[t]["champion"], "seed_base": p_seed[t]["champion"]})
        print(y, f"sigma={sigma:.2f} beta={beta:.3f}", flush=True)

    ev = pd.DataFrame(events)
    out = DATA / "predictions" / "phase4"
    out.mkdir(parents=True, exist_ok=True)
    ev.to_parquet(out / "events.parquet", index=False)

    def ll(p, y):
        p = np.clip(p, CLIP, 1 - CLIP)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))

    y_ = ev.y.to_numpy()
    lm, ls_ = ll(ev.model.to_numpy(), y_), ll(ev.seed_base.to_numpy(), y_)
    bm, bs = (ev.model - ev.y) ** 2, (ev.seed_base - ev.y) ** 2
    prim = cluster_bootstrap(ls_, lm, ev.year.to_numpy())
    brier = cluster_bootstrap(bs.to_numpy(), bm.to_numpy(), ev.year.to_numpy())
    per_round = {e: cluster_bootstrap(ls_[ev.event == e], lm[ev.event == e], ev.year[ev.event == e].to_numpy())
                 for e in [*EVENTS, "title"]}
    passed = prim["lo"] > 0 and brier["hi"] > 0 and all(v["hi"] > 0 for v in per_round.values())

    dr = pd.DataFrame(drift)
    drift_sd = dr[dr.year >= 2011].groupby("days").delta.std().round(2)

    pl = pd.DataFrame(played)
    pl = pl[pl.year >= 2016]
    sig_t = {}
    for y in sorted(pl.year.unique()):
        h = games[(games.season >= 2015) & (games.season < y) & games.played & games.tv_home_pts.notna()]
        sig_t[y] = float(((h.home_pts - h.away_pts) - (h.tv_home_pts - h.tv_away_pts)).std())
    tv = games[games.neutral & games.played][["season", "date", "home", "away", "tv_home_pts", "tv_away_pts"]]
    tv = tv.assign(key=[(d.date().isoformat(), frozenset((h, a))) for d, h, a in zip(tv.date, tv.home, tv.away)])
    tvm = {k: (g.home, g.tv_home_pts - g.tv_away_pts) for k, g in zip(tv.key, tv.itertuples())}
    allp = pd.DataFrame(played)
    betas = {y: seed_beta([(x.seed_a, x.seed_b, x.a_won) for x in allp[allp.year < y].itertuples()]) for y in pl.year.unique()}
    sigmas = {y: sigma_for(tuned, y, first=2010) for y in pl.year.unique()}
    rows_g = []
    for g in pl.itertuples():
        hit = tvm.get((g.date, frozenset((g.a, g.b))))
        if hit is None:
            continue
        m_t = hit[1] if hit[0] == g.a else -hit[1]
        sig, beta = sigmas[g.year], betas[g.year]
        rows_g.append({"y": g.a_won, "model": norm.cdf(g.margin_model / sig), "seed": norm.cdf(beta * (g.seed_b - g.seed_a)),
                       "torvik": norm.cdf(m_t / sig_t[g.year])})
    gg = pd.DataFrame(rows_g)

    md = ["# Phase 4 backtest: P(advance)", "",
          "Method fixed in docs/preregistration-phase4.md (frozen at 1d9c778). Generated by scripts/phase4_backtest.py.", "",
          f"Tournaments: {len(EVAL)} ({EVAL[0]}-{EVAL[-1]}, no 2020); events: {len(ev)}; {N_SIMS:,} simulations each, seed {SEED}.", "",
          "| Metric | Seed baseline | Model | Seed - model | 95% CI (by year) |", "|---|---|---|---|---|",
          f"| Log-loss, all events | {ls_.mean():.4f} | {lm.mean():.4f} | {prim['diff']:+.4f} | [{prim['lo']:+.4f}, {prim['hi']:+.4f}] |",
          f"| Brier, all events | {bs.mean():.4f} | {bm.mean():.4f} | {brier['diff']:+.4f} | [{brier['lo']:+.4f}, {brier['hi']:+.4f}] |"]
    for e, v in per_round.items():
        md.append(f"| Log-loss, {e} | {ls_[ev.event == e].mean():.4f} | {lm[ev.event == e].mean():.4f} | {v['diff']:+.4f} | [{v['lo']:+.4f}, {v['hi']:+.4f}] |")
    md += ["", f"**Gate: {'PASS' if passed else 'FAIL'}.** Pass needs the all-events log-loss CI above zero, the Brier CI not "
           "entirely below zero, and no round's log-loss CI entirely below zero.", "",
           f"## Game level, tournament games played {int(pl.year.min())}-{int(pl.year.max())} (report only)", "",
           f"{len(gg)} games with a Torvik prediction.", "", "| Model | Log-loss |", "|---|---|"]
    for c in ("model", "seed", "torvik"):
        md.append(f"| {c} | {np.mean(ll(gg[c].to_numpy(), gg.y.to_numpy())):.4f} |")
    md += ["", "## Rating drift before the tournament (feeds the outlook)", "",
           "SD of (net rating the day before the tournament - net rating d days earlier), all rated teams, 2011-2026.", "",
           "| Days before | SD (points per 100) |", "|---|---|"]
    md += [f"| {d} | {v:.2f} |" for d, v in drift_sd.items()]
    (DATA.parent / "docs" / "phase4-backtest.md").write_text("\n".join(md) + "\n")
    drift_sd.to_frame("sd").to_csv(out / "drift_sd.csv")
    (out / "gate.json").write_text(json.dumps({"passed": bool(passed), "years": len(EVAL),
                                               "model_logloss": round(float(lm.mean()), 4),
                                               "seed_logloss": round(float(ls_.mean()), 4)}))
    print("\n".join(md))


if __name__ == "__main__":
    main()
