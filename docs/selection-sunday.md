# Selection Sunday runbook (14 March 2027)

1. Once ESPN lists the bracket (Sunday evening), from the CBB_Predictor checkout:

       PYTHONPATH=src uv run python -m cbb_predictor.pipeline.bracket 2027 --semis <A>-<B>,<C>-<D>

   `--semis` is the announced national-semifinal pairing of the four regions (e.g. `East-West,South-Midwest`).
   **Check it against the printed bracket.** Any pairing of the four regions is valid, so a typo can't be caught.
   The command builds the bracket before writing and refuses a field with a missing line or more than two teams on
   one region and seed. It also reports the number of opening-round games: expect 12 for the 76-team field.
2. Commit `data/bracket/2027.json` to main. The next snapshot run (or
   `launchctl kickstart gui/$(id -u)/com.kevinsigey.cbb-snapshot`) publishes `tournament.bracket`: each team's region,
   seed, P(reach each round) and P(title) on the real bracket, with Kalshi's title price beside it.
3. A team ESPN lists that is not in `data/teams.json` is skipped. Its line then looks empty, and step 1 fails with
   "<region> has no <n> seed". Add the team to `data/teams.json`, then rerun.

Rehearsed on 2026. The field built from region and seed matches the bracket that was played game for game
(`tests/test_live_bracket.py`), and a full snapshot run with that file published a 68-team `tournament.bracket`.

## During the tournament

Every snapshot fixes the games already played (results from the season's games since Selection Sunday), so
`tournament.bracket` P(advance) updates round by round. A game counts only once both of its actual participants are
known, so a regular-season meeting never leaks in. `first_tip` (the earliest tournament game, from ESPN) is the cutoff
the paper ledger uses for title futures priced from this block.

## Pool picks (`tournament.bracket.pool`)

Automatic. Each snapshot run reports one of these statuses:
- `waiting_for_opening_round` (with `opening_games_left`) until every opening-round game is in the results;
- `no_public_picks` (with `detail`) while ESPN's challenge has no shares for all 64;
- `ok`: the optimised bracket for pools of 10, 50 and 1000 (`picks`, `champion`, `final_four`, P(win) against model
  chalk), rerun each snapshot as the public's picks move;
- `locked`: once a round-of-64 game is played, the last run, kept in `data/bracket/2027_pool.json` and committed by
  the snapshot job.

The method, sizes and simulation counts are the backtested ones (docs/pool-backtest.md). Rehearsed on 2026: fresh
public picks from ESPN and all three pool sizes in 6 seconds.

Not yet done:
- The site's Bracket view.
