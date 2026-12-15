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

The site's Tournament tab shows the bracket (Sports_Predictor #102) and the hub logs title futures from it until
`first_tip` (predictor-hub #220).

## Timing (the job runs at 07:15 and 14:15 Mac local time)

- **Sunday evening:** after step 2, kickstart the job (step 2's command) rather than wait for Monday 07:15.
- **Wednesday night, after the last opening-round game:** kickstart again. Pools lock at the first round-of-64 tip
  on Thursday, and the 07:15 Thursday run is otherwise the only run between the 64 being known and that tip. If
  that run fails, there are no pool picks.
- Check `snapshot.log` after each kickstart. Pool status `no_public_picks` means ESPN's challenge isn't open or a
  team didn't map; the detail says which.
- Kalshi lists new title markets around Selection Sunday. The log prints any Kalshi code not in `data/teams.json`
  ("unmapped Kalshi codes"); add it to that team's `kalshi_codes` or its title price stays blank.

## Dress rehearsal (2026-12-15)

Ran the whole chain locally on the 2026 field standing in as 2027: the bracket command (68 teams, 4 opening-round
games), a full snapshot (68 teams with P(title), 40 with a Kalshi title price, pool `waiting_for_opening_round`),
and the hub's title-futures join on that block. It found one bug: Kalshi's futures code for Loyola Chicago is `L-IL`
and the parser took only `IL`, so that team lost its price. Fixed in the same change. The real 76-team field (12
opening-round games) is only covered by `tests/test_live_bracket.py` until ESPN posts it.
