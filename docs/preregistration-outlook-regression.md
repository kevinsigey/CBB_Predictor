# Preregistration: does the outlook overrate December leaders?

Frozen before any number below is computed. Written 2026-12-14.

## Why

On 14 Dec 2026 the live outlook gives Illinois a 43% chance of winning the title. Kalshi prices it at 26%.

At tournament time, the Phase 4 backtest never gave any team more than 30% (2011–2026). A December forecast has more uncertainty than that, not less.

The shipped outlook adds symmetric noise to today's rating: Normal(0, σ_drift). That leaves every team's expected March rating equal to its December rating. If December leaders tend to fall back toward the pack, the outlook overrates them.

This does not test whether Illinois is good. It tests whether December title chances from this method have been too confident in the past.

## Arms

Both arms use the same December ratings and the same outlook machinery: field, automatic bids, 2027 layout and simulator. Both also use the same random seed for each year.

**As-of date.** 14 December of the season's first calendar year. d = days from then to the first tournament game.

**Training data.** For each training season s, the pairs are (December net, net the day before that season's tournament), for every team rated at both dates. The December net is fit_ratings as of 14 Dec, SHIPPED params, prior from the previous season.

**Walk-forward.** Both arms fit only on seasons before the one being scored. Training seasons are 2010 onward, excluding 2020.

**Baseline (shipped method, made walk-forward).** End rating = December net + Normal(0, σ), where σ is the SD of (end − December) over the training pairs.

**Candidate (regressed drift).** End rating = a + b · December net + Normal(0, s), where a and b come from an OLS fit of end net on December net over the training pairs, and s is the residual SD.

Everything else follows the shipped code (`outlook.py`):
- 200 scenarios × 500 sims;
- σ for game win probabilities from `sigma_for(..., first=2010)` for that season;
- tempo and league tempo from the December fit;
- conferences from Torvik's `{year}_team_results.csv`.

## Scored seasons and events

**Seasons scored:** 2012–2026, excluding 2020 (14 seasons). Each is fitted on all earlier training seasons, so the first fit uses 2010–2011.

**Events,** for every team the outlook gives a probability:
- reach the round of 32, sweet 16, elite 8, final four and the final;
- win the title.

Every rated D-I team counts. A team that missed the real field scores y = 0 for every event. A team the outlook never put in the field gets p = 0, clipped to 1e-6.

**Make the field is not scored.** The outlook simulates 76 teams, while the past fields had 68.

Outcomes come from the ESPN tournament data that Phase 4 used (`fetch_year`).

## Gate (candidate replaces the shipped drift only if all hold)

All bootstrap CIs below are year-clustered, 10,000 resamples, using `cluster_bootstrap`, the same as Phase 4.

1. **Log-loss:** across all events pooled, the 95% CI of (baseline − candidate) has its lower end above 0.
2. **Brier:** the 95% CI of (baseline − candidate) is not entirely below 0.
3. **Per event:** no single event's log-loss CI is entirely below 0.

If the gate fails, the live outlook stays as it is, and the report says so.

## Reported, not gated

- a, b and s for each fitted season.
- Each season's December #1 team: the outlook's title chance in both arms, and where that team actually finished.
- **Calibration.** Sum of predicted title chances for each season's top-3 December teams, against how many of them won.
- **Today's outlook under the candidate,** if the gate passes, next to Kalshi.
- **Rating gap.** Our December gap between #1 and #2 against Torvik's gap on the same day, for 2027 only. Today: ours 11.6, Torvik 4.5.
  - A big difference would point at the game-level ratings, for example blowout margins, rather than the drift.
  - That would be a separate model change with its own preregistration. It is not tested here.

## Raw output

Per-team, per-event probabilities for both arms go to `data/predictions/outlook-regression/events.parquet`. The report goes to `docs/outlook-regression.md`.
