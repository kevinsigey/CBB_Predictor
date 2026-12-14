"""Retro December outlook, shipped drift vs regressed drift, exactly as docs/preregistration-outlook-regression.md
fixes it. Writes docs/outlook-regression.md and data/predictions/outlook-regression/events.parquet.

    PYTHONPATH=src uv run --python 3.11 python scripts/outlook_regression.py
"""
from __future__ import annotations

import glob
import json
from datetime import date

import numpy as np
import pandas as pd

from cbb_predictor.bracket.outlook import outlook
from cbb_predictor.config import DATA
from cbb_predictor.data.torvik import conferences, load_seasons
from cbb_predictor.data.tourney import build_bracket, fetch_year
from cbb_predictor.evaluate.paired_bootstrap import cluster_bootstrap
from cbb_predictor.evaluate.probabilities import sigma_for
from cbb_predictor.features.priors import preseason_prior
from cbb_predictor.models.ratings import SHIPPED, fit_ratings
from cbb_predictor.pipeline.backtest import final_ratings
from cbb_predictor.pipeline.chain import returning_by_torvik

SEED, BASE_REGRESS, CLIP = 20261214, 0.3, 1e-6
YEARS = [y for y in range(2010, 2027) if y != 2020]
EVAL = [y for y in YEARS if y >= 2012]
EVENTS = {"r32": ("p_r32", 2), "s16": ("p_s16", 3), "e8": ("p_e8", 4), "f4": ("p_f4", 5),
          "final": ("p_final", 6), "title": ("p_title", 7)}


def main() -> None:
    games = load_seasons(range(2008, 2027))
    tuned = pd.concat(pd.read_parquet(p) for p in sorted(glob.glob(str(DATA / "predictions" / "A-tuned" / "raw_*.parquet"))))
    priors, prior = {}, None
    for s in range(2008, 2027):
        priors[s] = prior
        prior = preseason_prior(final_ratings(s, games, prior, SHIPPED), returning_by_torvik(s + 1), BASE_REGRESS)

    season_data = {}
    for y in YEARS:
        rows = fetch_year(y)
        _, seeds, reached, champ = build_bracket(rows)
        start = date.fromisoformat(min(r["date"] for r in rows))
        g = games[(games.season == y) & games.d1_both]
        playing = set(g.home) | set(g.away)
        dec = fit_ratings(g, date(y - 1, 12, 14), priors[y], SHIPPED)
        end = fit_ratings(g, start, priors[y], SHIPPED)
        net_dec = {t: dec.off[t] - dec.dfn[t] for t in dec.off if t in playing}
        net_end = {t: end.off[t] - end.dfn[t] for t in end.off if t in playing}
        pairs = np.array([(net_dec[t], net_end[t]) for t in net_dec if t in net_end])
        season_data[y] = dict(dec=dec, net=net_dec, pairs=pairs, seeds=seeds, reached=reached, champ=champ, start=start)
        print(y, "fitted", len(net_dec), flush=True)

    events, fits, tops = [], [], []
    for y in EVAL:
        sd = season_data[y]
        train = np.vstack([season_data[s]["pairs"] for s in YEARS if s < y])
        delta = train[:, 1] - train[:, 0]
        sigma_base = float(delta.std(ddof=1))
        b, a = np.polyfit(train[:, 0], train[:, 1], 1)
        s_res = float((train[:, 1] - (a + b * train[:, 0])).std(ddof=2))
        fits.append({"year": y, "a": a, "b": b, "s": s_res, "sigma_base": sigma_base, "n": len(train)})
        conf = conferences(y)
        net = {t: v for t, v in sd["net"].items() if t in conf}
        tempo = {t: sd["dec"].tempo.get(t, 0.0) for t in net}
        kw = dict(league_tempo=sd["dec"].league_tempo, sigma=sigma_for(tuned, y, first=2010), seed=SEED + y)
        base = {r["team"]: r for r in outlook(net, tempo, conf, drift_sd=sigma_base, **kw)}
        cand = {r["team"]: r for r in outlook(net, tempo, conf, drift_sd=s_res, a=a, b=b, **kw)}
        for t in set(net) | set(sd["seeds"]):
            got = sd["reached"].get(t, -1) if t in sd["seeds"] else -1
            for e, (k, rnd) in EVENTS.items():
                yv = int(t == sd["champ"]) if e == "title" else int(got >= rnd)
                events.append({"year": y, "team": t, "event": e, "y": yv,
                               "base": base.get(t, {}).get(k, 0.0), "cand": cand.get(t, {}).get(k, 0.0)})
        order = sorted(net, key=net.get, reverse=True)[:3]
        for i, t in enumerate(order):
            tops.append({"year": y, "dec_rank": i + 1, "team": t, "dec_net": round(net[t], 1),
                         "base_title": base.get(t, {}).get("p_title", 0.0), "cand_title": cand.get(t, {}).get("p_title", 0.0),
                         "won": int(t == sd["champ"]), "reached": sd["reached"].get(t, -1) if t in sd["seeds"] else None})
        print(y, f"a={a:.2f} b={b:.3f} s={s_res:.2f} base_sd={sigma_base:.2f} top={order[0]}", flush=True)

    ev = pd.DataFrame(events)
    out = DATA / "predictions" / "outlook-regression"
    out.mkdir(parents=True, exist_ok=True)
    ev.to_parquet(out / "events.parquet", index=False)

    def ll(p, y):
        p = np.clip(p, CLIP, 1 - CLIP)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))

    y_ = ev.y.to_numpy()
    lb, lc = ll(ev.base.to_numpy(), y_), ll(ev.cand.to_numpy(), y_)
    bb, bc = ((ev.base - ev.y) ** 2).to_numpy(), ((ev.cand - ev.y) ** 2).to_numpy()
    yrs = ev.year.to_numpy()
    prim, brier = cluster_bootstrap(lb, lc, yrs), cluster_bootstrap(bb, bc, yrs)
    per = {e: cluster_bootstrap(lb[ev.event == e], lc[ev.event == e], yrs[ev.event == e]) for e in EVENTS}
    passed = bool(prim["lo"] > 0 and brier["hi"] > 0 and all(v["hi"] > 0 for v in per.values()))

    f = pd.DataFrame(fits)
    tp = pd.DataFrame(tops)
    md = ["# December outlook: shipped drift vs regressed drift", "",
          "Preregistered in `docs/preregistration-outlook-regression.md`. As of 14 Dec, scored on 2012–2026 (no 2020), "
          "year-clustered bootstrap, positive = regressed drift better.", "",
          f"**Gate: {'PASS' if passed else 'FAIL'}**", "",
          "| | Shipped | Regressed | Shipped − regressed, 95% CI |", "|---|---|---|---|",
          f"| Log-loss, all events | {lb.mean():.5f} | {lc.mean():.5f} | {prim['diff']:+.5f} [{prim['lo']:+.5f}, {prim['hi']:+.5f}] |",
          f"| Brier | {bb.mean():.5f} | {bc.mean():.5f} | {brier['diff']:+.5f} [{brier['lo']:+.5f}, {brier['hi']:+.5f}] |",
          "", "| Event | Log-loss diff, 95% CI |", "|---|---|"]
    md += [f"| {e} | {v['diff']:+.5f} [{v['lo']:+.5f}, {v['hi']:+.5f}] |" for e, v in per.items()]
    md += ["", "## Fits (walk-forward)", "", "| Season | a | b | s | shipped σ | pairs |", "|---|---|---|---|---|---|"]
    md += [f"| {r.year} | {r.a:.2f} | {r.b:.3f} | {r.s:.2f} | {r.sigma_base:.2f} | {r.n} |" for r in f.itertuples()]
    md += ["", "## December top 3: title chance vs outcome", "",
           "| Season | Rank | Team | Dec net | Shipped | Regressed | Won |", "|---|---|---|---|---|---|---|"]
    md += [f"| {r.year} | {r.dec_rank} | {r.team} | {r.dec_net} | {r.base_title:.1%} | {r.cand_title:.1%} | {r.won} |"
           for r in tp.itertuples()]
    md += ["", f"Top-3 sums: shipped {tp.base_title.sum():.2f}, regressed {tp.cand_title.sum():.2f}, "
               f"titles won {int(tp.won.sum())} (of {len(EVAL)} seasons).",
           f"December #1 only: shipped {tp[tp.dec_rank == 1].base_title.sum():.2f}, "
           f"regressed {tp[tp.dec_rank == 1].cand_title.sum():.2f}, won {int(tp[tp.dec_rank == 1].won.sum())}."]
    (DATA.parent / "docs" / "outlook-regression.md").write_text("\n".join(md) + "\n")
    last = f.iloc[-1]
    (out / "gate.json").write_text(json.dumps({"passed": passed, "a": float(last.a), "b": float(last.b),
                                               "s": float(last.s), "logloss_diff": prim, "brier_diff": brier}, indent=1))
    print("\n".join(md[:12]))


if __name__ == "__main__":
    main()
