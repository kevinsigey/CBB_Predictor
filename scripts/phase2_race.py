"""Phase 2 candidate race, exactly as docs/preregistration-phase2.md fixes it. Writes docs/phase2-eval.md and
data/predictions/<candidate>/raw_<season>.parquet (raw pred_margin beside win_prob).

Usage: python scripts/phase2_race.py HALF_LIFE ALPHA BASE_REGRESS   (the A-tuned point from docs/phase2-tuning.md)
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cbb_predictor.data.torvik import load_seasons  # noqa: E402
from cbb_predictor.evaluate.paired_bootstrap import paired_bootstrap, paired_gap_bootstrap  # noqa: E402
from cbb_predictor.evaluate.probabilities import sigma_for, win_prob  # noqa: E402
from cbb_predictor.evaluate.ship_rule import ship_decision  # noqa: E402
from cbb_predictor.models.elo import walk_elo  # noqa: E402
from cbb_predictor.models.ratings import Params  # noqa: E402
from cbb_predictor.models.residual import walk_residual  # noqa: E402
from cbb_predictor.pipeline.chain import returning_by_torvik, run_chain  # noqa: E402

FIRST, TEST0, LAST = 2008, 2015, 2026
OUT = ROOT / "data" / "predictions"
BOOT_METRICS = {"win log_loss": "log_loss", "win brier": "brier", "win auc": "auc", "margin mae": "mae", "total mae": "mae"}


def with_probs(p: pd.DataFrame, first_sigma: int = 2010) -> pd.DataFrame:
    p = p.copy()
    p["sigma"] = np.nan
    for s in sorted(p.season.unique()):
        try:
            p.loc[p.season == s, "sigma"] = sigma_for(p, s, first=first_sigma)
        except ValueError:
            pass  # no earlier seasons to fit sigma on (only seasons before the tuning folds)
    p["win_prob"] = np.nan
    ok = p.sigma.notna()
    p.loc[ok, "win_prob"] = win_prob(p.loc[ok, "pred_margin"].to_numpy() / p.loc[ok, "sigma"].to_numpy(), 1.0)
    return p


def store(name: str, p: pd.DataFrame) -> None:
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    for s, df in p.groupby("season"):
        df.to_parquet(d / f"raw_{s}.parquet", index=False)


def scores(p: pd.DataFrame) -> dict[str, np.ndarray]:
    return {"win log_loss": p.win_prob.to_numpy(), "win brier": p.win_prob.to_numpy(), "win auc": p.win_prob.to_numpy(),
            "margin mae": p.pred_margin.to_numpy(), "total mae": p.pred_total.to_numpy()}


def targets(p: pd.DataFrame) -> dict[str, np.ndarray]:
    win = (p.actual_margin > 0).astype(float).to_numpy()
    return {"win log_loss": win, "win brier": win, "win auc": win,
            "margin mae": p.actual_margin.to_numpy(), "total mae": p.actual_total.to_numpy()}


def race(base: pd.DataFrame, cand: pd.DataFrame) -> dict:
    y, b, c = targets(base), scores(base), scores(cand)
    boot = {k: paired_bootstrap(y[k], b[k], c[k], m) for k, m in BOOT_METRICS.items()}
    gap = paired_gap_bootstrap(y["win auc"], b["win auc"], c["win auc"])
    dec = ship_decision(boot, gap["candidate"], gap["baseline"], gap_widened=gap["widened"])
    return {"boot": boot, "gap": gap, "decision": dec}


def main(hl: float, al: float, br: float) -> int:
    games = load_seasons(range(FIRST, LAST + 1))
    ret = lru_cache(None)(returning_by_torvik)
    a = run_chain(games, FIRST, LAST, Params(), 0.4, returning_fn=ret)  # baseline A, pinned
    cands = {"A": a, "A-tuned": run_chain(games, FIRST, LAST, Params(half_life_days=hl, alpha=al), br, returning_fn=ret)}
    # B needs one training season, so its own output starts in 2011 (amendment 1).
    cands["B"] = walk_residual(a, 2011, LAST)
    elo = walk_elo(games, FIRST, LAST)[["season", "game_id", "pred_margin"]]
    cands["C"] = a.drop(columns="pred_margin").merge(elo, on=["season", "game_id"], how="left")
    if cands["C"].pred_margin.isna().any():
        raise RuntimeError("Elo missed games A predicted")

    cands = {k: with_probs(v) for k, v in cands.items()}
    for k, v in cands.items():
        store(k, v)

    scored = cands["A"]
    scored = scored[(scored.season >= TEST0) & scored.actual_margin.notna()]
    keys = pd.MultiIndex.from_frame(scored[["season", "game_id"]])  # game_id repeats across seasons
    top = scored[(scored.home_rank <= 100) & (scored.away_rank <= 100)]
    top_ids = set(zip(top.season, top.game_id))
    view = {k: v.set_index(["season", "game_id"]).loc[keys].reset_index() for k, v in cands.items()}

    tv = view["A"].copy()
    tv["pred_margin"], tv["pred_total"] = tv.tv_margin, tv.tv_total
    tv_mae = float((tv.tv_margin - tv.actual_margin).abs().mean())
    if tv_mae < 6.0:
        raise SystemExit(f"STOP: Torvik pooled margin MAE {tv_mae:.2f} < 6.0, column 54 looks like hindsight")
    tv = with_probs(tv.dropna(subset=["tv_margin"]), first_sigma=TEST0).dropna(subset=["win_prob"])  # 2016+

    lines = ["# Phase 2 eval: the candidate race", "",
             "Preregistered in `docs/preregistration-phase2.md`. Test folds 2015-2026 pooled; top100 = both teams ranked "
             "<= 100 by baseline A at prediction time. Bootstrap: one row per game, shared seed, 2,000 resamples.", ""]
    results = {}
    for subset in ("all", "top100"):
        mask = lambda df: pd.Series([k in top_ids for k in zip(df.season, df.game_id)], index=df.index) if subset == "top100" else pd.Series(True, index=df.index)  # noqa: E731
        sub = {k: v[mask(v)].reset_index(drop=True) for k, v in view.items()}
        lines += [f"## Subset: {subset} (n = {len(sub['A'])})", "",
                  "| model | margin MAE | total MAE | win log-loss | Brier | AUC | cal. gap |", "|---|---|---|---|---|---|---|"]
        for k in ("A", "A-tuned", "B", "C"):
            p = sub[k]
            r = race(sub["A"], p) if k != "A" else None
            results[(k, subset)] = r
            pt = {m: (r["boot"][m]["candidate"] if r else race(sub["A"], sub["A"])["boot"][m]["baseline"]) for m in BOOT_METRICS}
            gap = r["gap"]["candidate"] if r else race(sub["A"], sub["A"])["gap"]["baseline"]
            lines.append(f"| {k} | {pt['margin mae']:.3f} | {pt['total mae']:.3f} | {pt['win log_loss']:.4f} | "
                         f"{pt['win brier']:.4f} | {pt['win auc']:.4f} | {gap:.4f} |")
        t = tv[mask(tv)]
        lines.append(f"| Torvik (benchmark, {t.season.min()}-{t.season.max()} only) | {(t.tv_margin - t.actual_margin).abs().mean():.3f} | "
                     f"{(t.tv_total - t.actual_total).abs().mean():.3f} | "
                     f"{-np.mean(np.log(np.clip(np.where(t.actual_margin > 0, t.win_prob, 1 - t.win_prob), 1e-12, 1))):.4f}"
                     f" | | | |")
        lines.append("")
        lines += ["| candidate vs A | improved | significantly worse | gap ok | ships |", "|---|---|---|---|---|"]
        for k in ("A-tuned", "B", "C"):
            d = results[(k, subset)]["decision"]
            lines.append(f"| {k} | {', '.join(d['improved']) or '-'} | {', '.join(d['worse']) or '-'} | {d['gap_ok']} | {d['ships']} |")
        lines.append("")

    lines += ["## Differences (candidate - A), 95% CI", "", "| candidate | subset | metric | diff | CI |", "|---|---|---|---|---|"]
    for (k, subset), r in results.items():
        if r:
            for m, v in r["boot"].items():
                lines.append(f"| {k} | {subset} | {m} | {v['difference']:+.4f} | [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}] |")
    lines += ["", "## Per season, margin MAE (not gated; 2021 = COVID season)", "",
              "| season | n | A | A-tuned | B | C | Torvik |", "|---|---|---|---|---|---|---|"]
    for s in range(TEST0, LAST + 1):
        row = [s, int((view["A"].season == s).sum())]
        row += [f"{(v[v.season == s].pred_margin - v[v.season == s].actual_margin).abs().mean():.3f}"
                for v in (view[k] for k in ("A", "A-tuned", "B", "C"))]
        t = view["A"][view["A"].season == s]
        row.append(f"{(t.tv_margin - t.actual_margin).abs().mean():.3f}")
        lines.append("| " + " | ".join(map(str, row)) + " |")

    ships = [k for k in ("A-tuned", "B", "C") if all(results[(k, s)]["decision"]["ships"] for s in ("all", "top100"))]
    if ships:
        best = min(ships, key=lambda k: results[(k, "top100")]["boot"]["win log_loss"]["difference"])
        verdict = f"**Verdict: {best} ships** (passes the ship rule on both subsets)."
    else:
        verdict = "**Verdict: nothing ships.** Baseline A stays; candidates are docs only, flag off."
    lines[2:2] = [verdict, ""]
    (ROOT / "docs" / "phase2-eval.md").write_text("\n".join(lines) + "\n")
    print(verdict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])))
