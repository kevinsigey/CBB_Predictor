# Phase 1 range check (2026-12-09), not a gate

`uv run --python 3.11 python scripts/range_check.py`. Default `Params` (half-life 45 d, alpha 10). Causal daily refits;
the prior chain is 2023 cold start, then last season's final ratings regressed by returning minutes. Torvik is his
pregame line (Super Sked column 54). "Both top-100" uses our ranks at prediction time.

| season | subset | n | our margin MAE | Torvik margin MAE | our total MAE | Torvik total MAE |
|---|---|---|---|---|---|---|
| 2025 | all | 5764 | 9.74 | 9.02 | 13.07 | 13.03 |
| 2025 | both top-100 | 783 | 9.52 | 8.85 | 13.13 | 13.01 |
| 2026 | all | 5752 | 9.94 | 9.16 | 13.94 | 13.85 |
| 2026 | both top-100 | 782 | 10.23 | 9.65 | 13.43 | 13.52 |

- Rerun after the final-review fixes (player-id dtype, opening-roster returning minutes, home court held at the prior early). We are 0.6-0.8 points behind Torvik on margin and level on totals: inside the plan's ~1.5-point range.
- Torvik's ~9-point margin MAE confirms column 54 is genuinely pregame, not hindsight.
- Nothing is tuned yet. Phase 2 preregisters the parameter grid and runs the gated walk-forward from 2015.
