"""Blowout-cap test, exactly as docs/preregistration-blowout-cap.md fixes it. Writes docs/blowout-cap.md and
data/predictions/D-cap/raw_<season>.parquet (+ tourney_events.parquet).

    PYTHONPATH=src uv run --python 3.11 python scripts/blowout_cap.py CAP     (CAP from docs/blowout-cap-tuning.md)
"""
from __future__ import annotations

import sys
from dataclasses import replace
from datetime import date
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

from cbb_predictor.bracket.engine import simulate_bracket  # noqa: E402
from cbb_predictor.bracket.outlook import drift_for, outlook  # noqa: E402
from cbb_predictor.config import DATA  # noqa: E402
from cbb_predictor.data.torvik import conferences, load_seasons  # noqa: E402
from cbb_predictor.data.tourney import build_bracket, fetch_year  # noqa: E402
from cbb_predictor.evaluate.paired_bootstrap import cluster_bootstrap  # noqa: E402
from cbb_predictor.evaluate.probabilities import sigma_for  # noqa: E402
from cbb_predictor.features.priors import preseason_prior  # noqa: E402
from cbb_predictor.models.ratings import SHIPPED, fit_ratings, predict  # noqa: E402
from cbb_predictor.pipeline.backtest import final_ratings  # noqa: E402
from cbb_predictor.pipeline.chain import returning_by_torvik, run_chain  # noqa: E402
from cbb_predictor.pipeline.snapshot import SELECTION_SUNDAY  # noqa: E402
from phase2_race import BOOT_METRICS, race, store, with_probs  # noqa: E402

BR, CLIP, N_SIMS, SEED = 0.3, 1e-6, 100_000, 20261210
TODAY = date(2026, 12, 14)
T_YEARS = [y for y in range(2011, 2027) if y != 2020]
EVENTS = {"r32": 2, "s16": 3, "e8": 4, "f4": 5, "final": 6}


def priors_for(games, params, last):
    out, prior = {}, None
    for s in range(2008, last + 1):
        out[s] = prior
        if s < last:
            prior = preseason_prior(final_ratings(s, games, prior, params), returning_by_torvik(s + 1), BR)
    return out


def net_of(r, playing):
    return {t: r.off[t] - r.dfn[t] for t in r.off if t in playing}


def main(cap: float) -> int:
    D = replace(SHIPPED, margin_cap=cap)
    arms = {"A-tuned": SHIPPED, "D": D}
    games = load_seasons(range(2008, 2028))
    hist = games[games.season <= 2026]
    ret = lru_cache(None)(returning_by_torvik)

    # 1. game level
    preds = {k: with_probs(run_chain(hist, 2008, 2026, p, BR, returning_fn=ret)) for k, p in arms.items()}
    store("D-cap", preds["D"])
    base = preds["A-tuned"]
    scored = base[(base.season >= 2015) & base.actual_margin.notna()]
    keys = pd.MultiIndex.from_frame(scored[["season", "game_id"]])
    top = scored[(scored.home_rank <= 100) & (scored.away_rank <= 100)]
    top_ids = set(zip(top.season, top.game_id))
    view = {k: v.set_index(["season", "game_id"]).loc[keys].reset_index() for k, v in preds.items()}
    res, md_game = {}, []
    for subset in ("all", "top100"):
        sub = {k: v if subset == "all" else v[[x in top_ids for x in zip(v.season, v.game_id)]].reset_index(drop=True)
               for k, v in view.items()}
        res[subset] = race(sub["A-tuned"], sub["D"])
        r = res[subset]
        md_game += [f"### {subset} (n = {len(sub['D'])})", "", "| metric | A-tuned | D | D − A-tuned, 95% CI |", "|---|---|---|---|"]
        md_game += [f"| {m} | {v['baseline']:.4f} | {v['candidate']:.4f} | {v['difference']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}] |"
                    for m, v in r["boot"].items()]
        d = r["decision"]
        md_game += [f"| cal. gap | {r['gap']['baseline']:.4f} | {r['gap']['candidate']:.4f} | widened: {r['gap']['widened']} |", "",
                    f"Improved: {', '.join(d['improved']) or '-'}. Significantly worse: {', '.join(d['worse']) or '-'}. "
                    f"Ships on this subset: **{d['ships']}**.", ""]
    game_ok = all(res[s]["decision"]["ships"] for s in res)
    tg = hist[(hist.season >= 2015) & hist.played & hist.d1_both]
    share = float((100 * (tg.home_pts - tg.away_pts).abs() / tg.poss > cap).mean())

    # 2. tournament
    pri = {k: priors_for(hist, p, 2026) for k, p in arms.items()}
    rows = []
    for y in T_YEARS:
        tr = fetch_year(y)
        bracket, seeds, reached, champ = build_bracket(tr)
        start = date.fromisoformat(min(r["date"] for r in tr))
        season = hist[hist.season == y]
        p = {}
        for k, prm in arms.items():
            r = fit_ratings(season, start, pri[k][y], prm)
            sig = sigma_for(preds[k], y, first=2010)
            p[k] = simulate_bracket(bracket, lambda a, b, s, d, r=r, sig=sig: float(norm.cdf(predict(r, a, b, True)[0] / sig)),
                                    N_SIMS, SEED)
        for t in seeds:
            for ev, rnd in {**EVENTS, "title": None}.items():
                yv = int(t == champ) if rnd is None else int(reached[t] >= rnd)
                g = (lambda k: p[k][t]["champion"]) if rnd is None else (lambda k: p[k][t]["reach"][rnd])
                rows.append({"year": y, "team": t, "event": ev, "y": yv, "base": g("A-tuned"), "cand": g("D")})
        print("tourney", y, flush=True)
    tv = pd.DataFrame(rows)
    tv.to_parquet(DATA / "predictions" / "D-cap" / "tourney_events.parquet", index=False)

    def ll(x, y):
        x = np.clip(x, CLIP, 1 - CLIP)
        return -(y * np.log(x) + (1 - y) * np.log(1 - x))

    lb, lc, yrs = ll(tv.base.to_numpy(), tv.y.to_numpy()), ll(tv.cand.to_numpy(), tv.y.to_numpy()), tv.year.to_numpy()
    t_all = cluster_bootstrap(lb, lc, yrs)
    t_ev = {ev: cluster_bootstrap(lb[tv.event == ev], lc[tv.event == ev], yrs[tv.event == ev]) for ev in [*EVENTS, "title"]}
    tourney_ok = t_all["hi"] > 0 and all(v["hi"] > 0 for v in t_ev.values())
    passed = bool(game_ok and tourney_ok)

    # 3. Illinois today (report only)
    cur = games[(games.season == 2027) & games.d1_both]
    playing = set(cur.home) | set(cur.away)
    conf = conferences(2027)
    drift = pd.read_csv(DATA / "predictions" / "phase4" / "drift_sd.csv", index_col=0)["sd"].to_dict()
    sd = drift_for(drift, (SELECTION_SUNDAY - TODAY).days)
    ill = []
    for k, prm in arms.items():
        prior = preseason_prior(final_ratings(2026, hist, pri[k][2026], prm), returning_by_torvik(2027), BR)
        r = fit_ratings(cur, TODAY, prior, prm)
        net = {t: v for t, v in net_of(r, playing).items() if t in conf}
        top = sorted(net, key=net.get, reverse=True)[:3]
        ol = {x["team"]: x for x in outlook(net, {t: r.tempo.get(t, 0.0) for t in net}, conf, league_tempo=r.league_tempo,
                                             sigma=sigma_for(preds[k], 2027, first=2010), drift_sd=sd)}
        ill.append(f"| {k} | {net['Illinois']:+.1f} | {top[1]} {net[top[1]]:+.1f} | {net['Illinois'] - net[top[1]]:.1f} | "
                   f"{ol['Illinois']['p_title']:.1%} |")
        print(k, "Illinois", round(net["Illinois"], 1), top, flush=True)

    md = ["# Blowout cap (candidate D)", "",
          f"Preregistered in `docs/preregistration-blowout-cap.md`. Cap = {cap} points per 100 possessions "
          "(tuned on 2010-2014, `docs/blowout-cap-tuning.md`).", "",
          f"**Gate: {'PASS' if passed else 'FAIL'}** (game level: {'pass' if game_ok else 'fail'}; "
          f"tournament nothing-worse: {'pass' if tourney_ok else 'fail'}).", "",
          "## Game level, test seasons 2015-2026", "", *md_game,
          "## Tournament P(advance), 2011-2026, year-clustered (positive = D better)", "",
          "| events | A-tuned − D log-loss, 95% CI |", "|---|---|",
          f"| all | {t_all['diff']:+.5f} [{t_all['lo']:+.5f}, {t_all['hi']:+.5f}] |",
          *[f"| {ev} | {v['diff']:+.5f} [{v['lo']:+.5f}, {v['hi']:+.5f}] |" for ev, v in t_ev.items()], "",
          "## Reported, not gated", "",
          f"Share of test games with |efficiency margin| above the cap: {share:.1%}.", "",
          f"Illinois on {TODAY}, live outlook with the shipped drift table (σ_drift {sd:.2f}). Torvik gap 4.5, Kalshi title 26%.", "",
          "| ratings | Illinois | #2 | gap | title chance |", "|---|---|---|---|---|", *ill]
    (ROOT / "docs" / "blowout-cap.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:6]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(float(sys.argv[1])))
