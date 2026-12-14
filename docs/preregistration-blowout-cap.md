# Preregistration: damp blowout margins in the game ratings

Frozen before any number below is computed. Written 2026-12-14.

Changes after the freezing commit go in a dated "Amendments" section at the bottom, with the reason. The text above that section is never edited.

The method follows `docs/preregistration-phase2.md` unless something below says otherwise.

## Why

On 14 Dec 2026, Illinois rates +40.5 against +28.9 for #2, a gap of 11.6. Torvik has the gap at 4.5.

No December #1 from 2012–2026 rated above +32.3 in our ratings.

Illinois has four wins by 50 or more: FDU +75, Eastern Illinois +62, Penn St. +52 and Winthrop +50. Our ratings take every game's full efficiency margin. Torvik discounts blowouts.

The outlook-regression test (`docs/outlook-regression.md`, FAIL) found the December-to-March step calibrated. That leaves the ratings themselves as the likely source of Illinois's 43% title chance against Kalshi's 26%.

## Candidate D (efficiency-margin cap)

For each game, take both teams' points per 100 possessions: e_h for home and e_a for away.

- Let M = e_h − e_a and mid = (e_h + e_a) / 2.
- If |M| > c, replace them with e_h = mid + sign(M)·c/2 and e_a = mid − sign(M)·c/2.
- Otherwise leave the game unchanged.

This keeps the game's total and its winner. It changes only the training target in `fit_ratings`. Tempo, predictions and everything else stay as shipped.

**Baseline:** the shipped model, `SHIPPED = Params(half_life_days=90, alpha=5)` with base_regress = 0.3, called A-tuned below. D is identical except for the cap.

**Tuning:**
- **Grid:** c ∈ {25, 30, 35, 40, 50, 60} points per 100 possessions.
- **Data:** tuning folds 2010–2014 only, with each point's own walk-forward chain from 2008.
- **Objective:** pooled margin MAE, as in the Phase 2 tuning.
- **Ties:** go to the larger c, the one closest to no cap.
- **The other parameters stay fixed** at the shipped values; they are not re-tuned.

**Test:** seasons 2015–2026, causal and walk-forward, with D's own preseason-prior chain. σ comes from D's own earlier walk-forward residuals, as in Phase 2. Raw `pred_margin` is stored beside `win_prob` in `data/predictions/D-cap/raw_<season>.parquet`.

## Gate (D ships only if all hold)

1. **Game level.** The Phase 2 ship rule holds on both subsets, **all** and **top100**:
   - metrics: margin MAE, total MAE, win log-loss, Brier, AUC, calibration gap;
   - mode: any-improves-none-worse;
   - paired bootstrap by game, 2,000 resamples, seed 20261210;
   - top100 means both teams are ranked ≤ 100 by A-tuned at prediction time.
2. **Tournament: nothing gets worse.** Rerun the Phase 4 P(advance) backtest for 2011–2026 with D's ratings at tournament time.
   - The year-clustered 95% CI of (A-tuned − D) log-loss over all events must not lie entirely below 0.
   - The same holds for each event's CI: r32, s16, e8, f4, final and title.

If D ships:
- it becomes `SHIPPED`;
- the outlook's drift table is re-estimated with D, exactly as `scripts/phase4_backtest.py` does;
- `gate.json` is regenerated.

Otherwise D stays docs only, with the flag off.

## Reported, not gated

- The tuning table: MAE for each c.
- **Share of games affected,** pooled over the test folds: the share of games with |M| > c at the picked c.
- **Illinois on 14 Dec 2026 under D:**
  - its rating;
  - its gap to #2;
  - its live-outlook title chance, using the shipped drift table so this one number is comparable with today's 43%;
  - shown next to Torvik's gap and Kalshi's price.
- **Torvik benchmark** (pregame line, col 54) on the same test games, as in Phase 2.

## Why one candidate

One functional form with a six-point grid tuned on separate folds, as A-tuned was. Other designs are left for later, each with its own preregistration if this fails:
- down-weighting blowout games;
- a smooth cap such as tanh;
- removing garbage time.
