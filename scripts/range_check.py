"""Phase 1 range check (NOT a gate): our causal daily margins vs Torvik's pregame line, 2025 and 2026.

Chain: 2023 cold start -> final 2023 -> 2024 prior (returning minutes) -> final 2024 -> 2025 walk -> 2026 walk.
If Torvik's margin MAE comes out below ~6, column 54 is post-game and the benchmark is hindsight: stop.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from cbb_predictor.data import teams  # noqa: E402
from cbb_predictor.data.hoopr import fetch_player_box  # noqa: E402
from cbb_predictor.data.torvik import load_seasons  # noqa: E402
from cbb_predictor.features.priors import preseason_prior  # noqa: E402
from cbb_predictor.features.returning import early_roster, returning_minutes  # noqa: E402
from cbb_predictor.pipeline.backtest import final_ratings, walk_season  # noqa: E402


def returning_by_torvik(season: int) -> pd.Series:
    s = returning_minutes(fetch_player_box(season - 1), early_roster(fetch_player_box(season)))
    names = {}
    for espn_id, share in s.items():
        try:
            names[teams.by_espn(espn_id)["torvik_name"]] = share
        except KeyError:
            pass  # not a current D-I team: the prior uses the base regression
    return pd.Series(names, dtype=float)


def mae(x):
    return float(x.abs().mean())


def main() -> int:
    games = load_seasons(range(2023, 2027))
    prior = None
    lines = ["| season | subset | n | our margin MAE | Torvik margin MAE | our total MAE | Torvik total MAE |",
             "|---|---|---|---|---|---|---|"]
    for season in range(2023, 2027):
        if season >= 2025:
            p = walk_season(season, games, prior).dropna(subset=["actual_margin", "tv_margin"])
            top = p[(p.home_rank <= 100) & (p.away_rank <= 100)]
            for name, df in (("all", p), ("both top-100", top)):
                lines.append(f"| {season} | {name} | {len(df)} | {mae(df.pred_margin - df.actual_margin):.2f} | "
                             f"{mae(df.tv_margin - df.actual_margin):.2f} | {mae(df.pred_total - df.actual_total):.2f} | "
                             f"{mae(df.tv_total - df.actual_total):.2f} |")
        if season == 2026:
            break  # no 2027 prior needed here
        prior = preseason_prior(final_ratings(season, games, prior), returning_by_torvik(season + 1))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
