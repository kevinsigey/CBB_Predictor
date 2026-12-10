# Phase 2 preregistration: walk-forward eval and the first candidate race

Frozen 2026-12-10, committed before any Phase 2 number was run. Changes after this commit go in a dated
"Amendments" section at the bottom with the reason, never by editing the text above it.
Spec: Sports_Predictor `docs/superpowers/specs/2026-12-09-college-basketball-scope.md` (§3, §7, Preregistration).

## Data and folds

- Games: Torvik super-sked, `played & d1_both`, seasons 2008-2026. 2027 (in progress) is not scored.
- Chain: 2008 cold start; each later season's prior is `preseason_prior(final ratings of s-1, returning minutes)`.
- **Test folds: seasons 2015-2026**, pooled (2021 kept, flagged COVID in the per-season table).
- **Tuning folds: seasons 2010-2014.** Never scored in the race.
- Causal: a game on date d is predicted from games strictly before d (same season) plus the prior. No game informs its own prediction.

## Baseline and candidates (fixed before running)

- **A (baseline):** Phase 1 ratings, `Params(half_life_days=45, alpha=10, hca_alpha=300)`, `base_regress=0.4`.
- **A-tuned:** same model, parameters picked by grid search on the tuning folds only.
  Grid: half_life_days ∈ {30, 45, 60, 90} × alpha ∈ {5, 10, 20} × base_regress ∈ {0.3, 0.4, 0.5} (36 points).
  Objective: pooled margin MAE over 2010-2014. Ties → the point closest to A.
- **B:** baseline A's margin + a gradient-boosted residual. For test season s, trained on A's walk-forward output for
  seasons 2010..s-1 only. `sklearn.ensemble.HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05,
  max_depth=3, random_state=0)`, target `actual_margin - pred_margin`. Features: pred_margin, pred_total,
  home_rank, away_rank, neutral, home_rest, away_rest (days since that team's previous game this season, capped at
  10, 10 for its first game), day_of_season (days since the season's first game date).
- **C (Elo floor):** init 1500, between seasons regress 25% to 1500, home advantage 100 Elo points (0 neutral),
  K = 20 × MOV multiplier `((|margin| + 3) ** 0.8) / (7.5 + 0.006 × winner_elo_diff)`, predicted margin =
  elo_diff / 28. Total = A's pred_total (Elo has no totals). Fixed; not tuned.
- Each candidate is compared with A. If more than one ships, the one with the larger improvement in top-100 win
  log-loss is promoted.

## Probabilities

- Win probability = Φ(pred_margin / σ). σ for test season s = standard deviation of that candidate's
  (actual − predicted) margin over its own walk-forward output for seasons 2010..s-1. Raw `pred_margin` is stored
  beside `win_prob` in `data/predictions/<candidate>/raw_<season>.parquet`.

## Metrics and subsets

- Gated metrics: margin MAE, total MAE, win log-loss, Brier, AUC, calibration gap (5 buckets, bar 0.0591).
- Two gated subsets, scored on the same games for every candidate:
  - **all**: every scored test game;
  - **top100**: both teams ranked ≤ 100 by **baseline A** at prediction time.

## Ship rule

- NBA `ship_rule.ship_decision`, mode any-improves-none-worse, with `gap_widened` from the paired gap bootstrap.
- Paired bootstrap, **one row per game**: every metric resamples the same game indices (shared seed), so a game's
  margin, total and win markets move together. 2,000 resamples, seed 20261210, 95% intervals.
- A candidate ships only if `ship_decision(...)["ships"]` is true on **both** subsets.
- Shipped means it becomes the default in `pipeline`. Otherwise docs only, flag off.

## Benchmarks (reported, never gated)

- Torvik pregame line (col 54) on the same games: margin MAE, total MAE, and win log-loss with σ fitted the same way.
- Stop rule: if Torvik's pooled margin MAE is below 6.0, the column is hindsight. Halt and report.

## Deferred (not in this race)

- P(advance) round-level backtest: needs the bracket simulator, so it moves to Phase 4.
- Transfers (CBBD rosters): needs Kevin's free API key.
- Per-conference home court: a later candidate.

## Amendments

1. 2026-12-10, before any race number was run: B needs at least one training season, so its own walk-forward
   output starts in 2011 (trained on 2010). B's σ for season s uses its output for 2011..s-1, not 2010..s-1.
   The Torvik benchmark's σ can only use 2015+ (col 54 starts in 2015), so its log-loss is reported for 2016-2026.
