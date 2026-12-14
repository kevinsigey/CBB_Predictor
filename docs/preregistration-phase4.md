# Phase 4 preregistration: P(advance) backtest and tournament outlook

Frozen before any Phase 4 number is computed. Changes after this commit go in a dated amendment at the end, never in place.

## Question

Do the shipped A-tuned ratings, pushed through the bracket simulator, give better tournament P(advance) than seeds alone?
If yes, the Tournament outlook ships to the site. If no, it stays docs-only, with the flag off.

## Data

- **Brackets:** ESPN's public scoreboard (`groups=100`), every NCAA tournament game from 2010 to 2026, with 2020 cancelled. Each game gives seeds, region, round, ESPN team IDs and the winner. The bracket tree is rebuilt from the games played: a team's first game is its entry slot, and each later game joins the winners of two earlier games. Cached in `data/cache/espn_tourney/<year>.json`.
- **Ratings:** the Phase 2 shipped model, `SHIPPED`, fitted on Torvik games up to the day before the first tournament game, which is the First Four (or the opening game in 2010). It starts from `season_prior(games, season)`. No tournament game is ever used to rate its own tournament.
- **Evaluation years:** 2011–2026 without 2020, so 15 tournaments. 2010 is only a warm-up: σ and the seed baseline need a prior year.

## Candidates

All three use the same engine, `bracket/engine.py`, a verbatim copy of `CFB_Predictor/src/cfb_predictor/playoffs/bracket.py`. Each runs 100,000 simulations with seed 20261210, every game on a neutral site.

- **Model:** P(a beats b) = Φ(m/σ), where m is the neutral-site margin from `predict(r, a, b, neutral=True)` and σ is `sigma_for(A-tuned predictions, season, first=2010)`.
- **Seed baseline:** P(a beats b) = Φ(β·(seed_b − seed_a)). β is the maximum-likelihood fit on every tournament game from 2010 up to the season before the one being scored (an expanding window).
- **Torvik:** game-level only, because Torvik publishes no prediction for pairings that never happened. Reported on games actually played from 2016 on (Phase 2 σ rule). Not part of the gate.

## Outcomes and metric

- **Events:** for each team in the field, six binary events: reached the round of 32, Sweet 16, Elite 8, Final Four, and final, and won the title. First Four teams count too, so their P(reach the round of 32) includes the First Four game.
- **Primary metric:** mean log-loss over all events, with probabilities clipped to [1e-6, 1 − 1e-6].
- **Secondary metrics:** Brier score over the same events; log-loss per round; game-level log-loss on games played (model vs seed vs Torvik).

## Gate (the binding ship rule)

- **Resampling:** paired bootstrap, clustered by tournament year: resample the 15 years with replacement, 10,000 times, with seed 20261210.
- **Pass requires all of:**
  1. The 95% CI of (seed − model) mean log-loss is above zero.
  2. The 95% CI of (seed − model) Brier score is not entirely below zero. (Nothing else gets worse.)
  3. No single round's (seed − model) log-loss CI is entirely below zero.
- **Raw output:** every candidate's per-event probabilities are stored in `data/predictions/phase4/<candidate>.parquet`.
- **With 15 clusters, the CI is crude.** That is accepted, not tuned away.

## Tournament outlook (runs daily if the gate passes)

- **What it shows:** P(make the field), the most likely seed, P(reach each round), and P(title), for the 2027 field of 76 teams.
- **Scenarios:** 200 rating scenarios, with 500 bracket simulations in each.
  - Each scenario draws every team's end-of-season net rating as today's rating plus Normal(0, σ_drift(d)), where d is the number of days until Selection Sunday.
  - σ_drift(d) comes from 2011–2026: the SD of (net rating at the day before the tournament − net rating d days earlier), over all D-I teams. It is estimated once and written to `docs/phase4-backtest.md`.
  - Drift moves offence and defence by half the net drift each. Tempo doesn't drift.
- **Field, in each scenario:**
  - Each conference's automatic bid goes to the winner of a simulated single-elimination tournament among its top 8 teams by scenario rating. A conference with fewer than 8 teams uses all of them.
  - At-large bids go to the best-rated teams left, until there are 76 teams.
  - Conferences come from Torvik's `team_results.csv`.
- **Seeding** follows the announced 2027 format ([NCAA, 7 May 2026](https://www.ncaa.com/news/basketball-men/article/2026-05-07/ncaa-reveals-new-76-team-bracket-di-mens-and-womens-basketball-championships)):
  - The 14 lowest-rated automatic qualifiers fill seed lines 15 (6 teams) and 16 (8 teams).
  - The other 62 teams fill lines 1–14 in rating order: 4 per line, except 6 on line 11 and 8 on line 12.
  - The opening round pairs the bottom 4 on line 11, all 8 on line 12, the bottom 4 on line 15 and all 8 on line 16. That makes 12 games, each winner taking the slot its line would fill.
  - Regions follow the S-curve: 1,2,3,4 then 4,3,2,1 and so on. Each region uses the usual 1-16, 8-9, 5-12, 4-13, 6-11, 3-14, 7-10, 2-15 order.
- **Known simplifications**, each listed on the page under "How this works":
  - the committee seeds on résumé, not our rating;
  - geography and conference-separation rules are ignored;
  - opening-round games are treated as neutral-site, though they're played on top seeds' campuses.
- **Once Kevin enters the real bracket, it replaces the projection.**

## Kalshi

`KXMARMAD` (title) mids are shown beside the model's numbers. They are a comparison only, not part of the gate.
