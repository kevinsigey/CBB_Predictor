"""Pool optimiser backtest, exactly as docs/preregistration-pool-optimiser.md fixes it. Writes docs/pool-backtest.md and
data/predictions/pool/backtest.parquet.

    PYTHONPATH=src uv run --python 3.11 python scripts/pool_backtest.py
"""
from __future__ import annotations

import glob
from collections import Counter
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import norm

from cbb_predictor.bracket.pool import POINTS, START, Pool, chalk, optimise, order64, sample_public, simulate
from cbb_predictor.config import DATA
from cbb_predictor.data.picks import shares, snapshot_url
from cbb_predictor.data.torvik import load_seasons
from cbb_predictor.data.tourney import build_bracket, fetch_year
from cbb_predictor.evaluate.paired_bootstrap import cluster_bootstrap
from cbb_predictor.evaluate.probabilities import sigma_for
from cbb_predictor.features.priors import preseason_prior
from cbb_predictor.models.ratings import SHIPPED, fit_ratings, predict
from cbb_predictor.pipeline.backtest import final_ratings
from cbb_predictor.pipeline.chain import returning_by_torvik

YEARS = [y for y in range(2014, 2027) if y != 2020]
N, M, M_REAL, SEED, BR = 4000, 2000, 20_000, 20261214, 0.3
SIZES = [10, 50, 1000]
ROUND_NAMES = ["R64", "R32", "S16", "E8", "F4", "Final"]


def actual_bracket(order: list[str], rows: list[dict]) -> np.ndarray:
    won = {frozenset(t for t, _ in r["teams"]): r["winner"] for r in rows}
    idx = {t: i for i, t in enumerate(order)}
    alive, out = list(range(64)), np.empty(63, dtype=np.int64)
    for r in range(6):
        nxt = [idx[won[frozenset((order[alive[i]], order[alive[i + 1]]))]] for i in range(0, len(alive), 2)]
        out[START[r]:START[r + 1]] = nxt
        alive = nxt
    return out


def win_by_round(outcomes: np.ndarray) -> np.ndarray:
    w = np.zeros((64, 6))
    for r in range(6):
        w[:, r] = np.bincount(outcomes[:, START[r]:START[r + 1]].ravel(), minlength=64) / len(outcomes)
    return w


def main() -> None:
    games = load_seasons(range(2008, 2027))
    tuned = pd.concat(pd.read_parquet(p) for p in sorted(glob.glob(str(DATA / "predictions" / "A-tuned" / "raw_*.parquet"))))
    priors, prior = {}, None
    for s in range(2008, 2027):
        priors[s] = prior
        prior = preseason_prior(final_ratings(s, games, prior, SHIPPED), returning_by_torvik(s + 1), BR)

    rows_out, snaps = [], []
    for y in YEARS:
        rows = fetch_year(y)
        _, seeds, _, _ = build_bracket(rows)
        order = order64(rows)
        lock = date.fromisoformat(min(d for d, n in Counter(r["date"] for r in rows).items() if n >= 8))
        pub = shares(y, {t: seeds[t] for t in order}, lock)
        S = np.array([pub[t] for t in order])
        start = date.fromisoformat(min(r["date"] for r in rows))
        rt = fit_ratings(games[games.season == y], start, priors[y], SHIPPED)
        sigma = sigma_for(tuned, y, first=2010)
        p = np.array([[0.5 if a == b else float(norm.cdf(predict(rt, a, b, True)[0] / sigma)) for b in order] for a in order])
        rng = np.random.default_rng(SEED + y)
        outcomes = simulate(p, N, rng)
        opp = sample_public(S, M, rng)
        real_opp = sample_public(S, M_REAL, np.random.default_rng(SEED + 1000 + y))
        actual = actual_bracket(order, rows)
        C, P = chalk(win_by_round(outcomes)), chalk(S)
        for k in SIZES:
            pool, real = Pool(outcomes, opp, k), Pool(actual[None], real_opp, k)
            O, _ = optimise(pool, C)
            for arm, b in (("O", O), ("C", C), ("P", P)):
                rows_out.append({"year": y, "k": k, "arm": arm, "champion": order[b[62]],
                                 "champ_public": S[b[62], 5], "expected_p_win": pool.p_win(b),
                                 "realised_p_win": real.p_win(b), "score": int(((actual == b) * POINTS).sum()),
                                 "changes_vs_C": int((b != C).sum())})
        snaps.append((y, lock, snapshot_url(y, lock) if y < 2023 else "ESPN API"))
        print(y, "done", flush=True)

    df = pd.DataFrame(rows_out)
    out = DATA / "predictions" / "pool"
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "backtest.parquet", index=False)

    md = ["# Pool optimiser backtest", "",
          "Preregistered in `docs/preregistration-pool-optimiser.md`. Seasons 2014-2026 (no 2020), 64-team bracket, "
          "ESPN scoring 10-20-40-80-160-320. O = optimiser, C = model chalk, P = public chalk (report only).", ""]
    verdict = {}
    for k in SIZES:
        w = df[df.k == k].pivot(index="year", columns="arm", values="realised_p_win")
        b = cluster_bootstrap(w["O"].to_numpy(), w["C"].to_numpy(), w.index.to_numpy())  # mean(O - C)
        verdict[k] = b["hi"] > 0
        md += [f"## Pool of {k}", "",
               f"Realised P(win), mean over seasons: O {w['O'].mean():.4f}, C {w['C'].mean():.4f}, P {w['P'].mean():.4f}. "
               f"O − C {b['diff']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}]. **Gate (CI not entirely below 0): "
               f"{'PASS' if verdict[k] else 'FAIL'}.**", "",
               "| Season | O champion (public %) | O exp. | O realised | C champion | C exp. | C realised | P realised | picks changed |",
               "|---|---|---|---|---|---|---|---|---|"]
        d = df[df.k == k].set_index(["year", "arm"])
        for y in YEARS:
            o, c, pp = d.loc[(y, "O")], d.loc[(y, "C")], d.loc[(y, "P")]
            md.append(f"| {y} | {o.champion} ({o.champ_public:.0%}) | {o.expected_p_win:.3f} | {o.realised_p_win:.3f} | "
                      f"{c.champion} | {c.expected_p_win:.3f} | {c.realised_p_win:.3f} | {pp.realised_p_win:.3f} | {o.changes_vs_C} |")
        md.append("")
    md += ["## Power", "",
           "Twelve seasons can only catch an optimiser that clearly hurts. A pass means \"not shown worse than model "
           "chalk\", not \"shown better\". Realised P(win) is a single tournament per season and is very noisy.", "",
           "Public-pick sources: ESPN challenge API for 2023-2026; Internet Archive snapshots of whopickedwhom for "
           "2014-2022, the snapshot closest to noon on the first round-of-64 day (cached in data/cache/espn_picks).", "",
           "| Season | Lock day | Source (archive timestamp before the lock day = taken before picks closed) |", "|---|---|---|",
           *[f"| {y} | {lk} | {u} |" for y, lk, u in snaps]]
    (DATA.parent / "docs" / "pool-backtest.md").write_text("\n".join(md) + "\n")
    print({k: "PASS" if v else "FAIL" for k, v in verdict.items()})


if __name__ == "__main__":
    main()
