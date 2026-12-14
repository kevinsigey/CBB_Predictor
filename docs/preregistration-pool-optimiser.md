# Preregistration: bracket pool optimiser backtest

Frozen before any score below is computed. Written 2026-12-14. Changes after the freezing commit go in a dated "Amendments" section at the bottom, with the reason.

Spec: Sports_Predictor `docs/superpowers/specs/2026-12-09-college-basketball-scope.md` §4a.

## What it does

A pool is won by finishing first, not by scoring the most expected points. Given our model's chances, the public's picks, the pool size and the scoring, the optimiser searches for the bracket with the highest chance of winning the pool.

## Data

- **Tournaments:** every men's tournament from 2014 to 2026 except 2020, using the 64-team bracket that ESPN's pools are played on.
  - Opening-round ("First Four") games are treated as already decided, because ESPN's pools lock after them.
  - Results come from ESPN via `fetch_year`, as in Phase 4.
- **Public picks:** ESPN Tournament Challenge "Who Picked Whom", the share of all entries picking each team to win each round.
  - **2023–2026:** ESPN's public challenge API (`gambit-api.fantasy.espn.com`, `tournament-challenge-bracket-<year>`), keyed by ESPN team id.
  - **2014–2019 and 2021–2022:** the Internet Archive's copy of the whopickedwhom page, using the snapshot closest to that year's lock date.
    - Teams are matched to our names by seed and name within the year's 64 teams.
    - A snapshot taken before lock is used as it is, and the report flags it.
  - **Exclusions:** a season whose table does not parse into 64 teams × 6 rounds, or whose teams don't all match, is excluded and listed. This is decided from the data alone, before any score is computed.
- **Our chances:** A-tuned ratings fit on the day of the first tournament game, the same as the Phase 4 backtest.
  - Neutral-site win probability = Φ(margin / σ), with σ = `sigma_for(A-tuned, season, first=2010)`.

## Pool model

- **Scoring:** ESPN's 10-20-40-80-160-320 points per correct pick in the round of 64, round of 32, sweet 16, elite 8, final four and final.
- **Pool sizes:** K = 10, 50 and 1,000 entries, counting ours.
- **Opponents:** K − 1 independent brackets drawn from the public picks.
  - Each game is filled from the round of 64 upward.
  - The winner of a game between a and b in round r is a with probability s_a(r) / (s_a(r) + s_b(r)), where s_t(r) is the public share picking t to win its round-r game.
- **P(win pool):** our score is compared with K − 1 opponents.
  - For a given tournament outcome t, P(win | t) = (F_t(< s) + ½ F_t(= s))^(K−1). Here s is our score, and F_t is the opponents' score distribution under t, estimated from M sampled opponents.
  - Ties count as half a win, which approximates sharing first place.

## Arms (built for each season and pool size)

1. **O, the optimiser.**
   - **Inputs:** N = 4,000 tournaments simulated from our model and M = 2,000 opponents, with fixed seeds.
   - **Objective:** the mean of P(win | t) over the N tournaments.
   - **Start:** from C.
   - **Search:** sweep the 63 games from the final down to the round of 64. For each game, try every team that could reach it. Picking a team there also makes it the pick for every earlier game on its path.
   - **Accept** a change only if it raises the objective. Stop after a sweep with no change, or after 3 sweeps.
2. **C, model chalk.** Pick the champion with the highest model title chance. Then, game by game from the final down, pick the team with the highest model chance of winning that game, among teams consistent with the picks above.
3. **P, public chalk** (reported only). The same rule using public pick shares instead of model chances.

## Scoring the backtest

- **Realised P(win pool):** for the actual outcome of each season, P(win | actual) with M = 20,000 fresh opponents, using a different seed from the search.
- **Per season and pool size,** reported for every arm:
  - realised P(win);
  - realised score;
  - the model's expected P(win), meaning the objective above;
  - the champion pick and its public share.

## Gate (to show the optimiser's bracket on the site)

For each pool size, run a year-clustered bootstrap (`cluster_bootstrap`, 10,000 resamples) of the realised P(win), O − C. Its 95% CI must not be entirely below 0.

**Power.** With about 12 seasons this test can only catch an optimiser that clearly hurts. It cannot prove that it helps. The report must say so.

- If the gate fails for a pool size, the site shows only the model-chalk bracket for that size.
- The model chalk bracket needs no gate. It is the Phase 4 P(advance), which already passed.
