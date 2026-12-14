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

Not yet done:
- The pool optimiser on the 2027 bracket. It runs on the 64 teams left after the opening round, with ESPN's public
  picks.
- Extending the paper ledger's title-future cutoff from Selection Sunday to the tip of the first game, priced from
  `tournament.bracket`.
- The site's Bracket view.
