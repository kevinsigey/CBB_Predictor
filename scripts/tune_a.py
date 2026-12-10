"""A-tuned grid search on the tuning folds 2010-2014 only (docs/preregistration-phase2.md).

Objective: pooled margin MAE over 2010-2014; ties go to the point closest to baseline A. Writes docs/phase2-tuning.md.
"""
from __future__ import annotations

import itertools
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cbb_predictor.data.torvik import load_seasons  # noqa: E402
from cbb_predictor.models.ratings import Params  # noqa: E402
from cbb_predictor.pipeline.chain import returning_by_torvik, run_chain  # noqa: E402

GRID = list(itertools.product([30, 45, 60, 90], [5, 10, 20], [0.3, 0.4, 0.5]))
BASE = (45, 10, 0.4)


def main() -> int:
    games = load_seasons(range(2008, 2015))
    ret = lru_cache(None)(returning_by_torvik)
    rows = []
    for hl, al, br in GRID:
        p = run_chain(games, 2008, 2014, Params(half_life_days=hl, alpha=al), br, returning_fn=ret)
        p = p[(p.season >= 2010) & p.actual_margin.notna()]
        mae = float((p.pred_margin - p.actual_margin).abs().mean())
        dist = abs(hl - BASE[0]) / 15 + abs(al - BASE[1]) / 5 + abs(br - BASE[2]) / 0.1
        rows.append((round(mae, 4), dist, hl, al, br, len(p)))
        print(rows[-1], flush=True)
    rows.sort()
    best = rows[0]
    out = ["# Phase 2 tuning (A-tuned)", "", "Tuning folds 2010-2014, pooled margin MAE, grid fixed in the preregistration.", "",
           f"**Picked:** half_life_days={best[2]}, alpha={best[3]}, base_regress={best[4]} (MAE {best[0]:.4f}, n={best[5]}).", "",
           "| half_life | alpha | base_regress | margin MAE |", "|---|---|---|---|"]
    out += [f"| {r[2]} | {r[3]} | {r[4]} | {r[0]:.4f} |" for r in rows]
    (ROOT / "docs" / "phase2-tuning.md").write_text("\n".join(out) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
