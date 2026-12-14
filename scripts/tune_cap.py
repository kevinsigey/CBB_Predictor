"""Blowout-cap tuning on folds 2010-2014 only (docs/preregistration-blowout-cap.md). Writes docs/blowout-cap-tuning.md.

Objective: pooled margin MAE; ties go to the larger cap. Other parameters fixed at SHIPPED, base_regress 0.3.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cbb_predictor.data.torvik import load_seasons  # noqa: E402
from cbb_predictor.models.ratings import SHIPPED  # noqa: E402
from cbb_predictor.pipeline.chain import returning_by_torvik, run_chain  # noqa: E402

GRID = [25, 30, 35, 40, 50, 60]


def main() -> int:
    games = load_seasons(range(2008, 2015))
    ret = lru_cache(None)(returning_by_torvik)
    rows = []
    for c in [*GRID, None]:
        p = run_chain(games, 2008, 2014, replace(SHIPPED, margin_cap=c), 0.3, returning_fn=ret)
        p = p[(p.season >= 2010) & p.actual_margin.notna()]
        rows.append((c, round(float((p.pred_margin - p.actual_margin).abs().mean()), 4), len(p)))
        print(rows[-1], flush=True)
    grid = [r for r in rows if r[0] is not None]
    best = min(grid, key=lambda r: (r[1], -r[0]))
    out = ["# Blowout-cap tuning", "", "Tuning folds 2010-2014, pooled margin MAE, grid fixed in the preregistration.", "",
           f"**Picked:** cap = {best[0]} points per 100 possessions (MAE {best[1]:.4f}, n={best[2]}).", "",
           "| cap | margin MAE |", "|---|---|"]
    out += [f"| {'none (shipped, reference only)' if c is None else c} | {m:.4f} |" for c, m, _ in rows]
    (ROOT / "docs" / "blowout-cap-tuning.md").write_text("\n".join(out) + "\n")
    print("PICKED", best[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
