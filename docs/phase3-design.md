# Phase 3 design: the CBB tab

Spec: Sports_Predictor scope doc §6 (product) and Kevin's decision 3 ("its own tab like college football is").
Written 2026-12-10.

## What the reader gets

A third sport, `?sport=cbb`, in Sports_Predictor. It has two tabs to start:

- **Games:** the next two days with games. The list shows 5 rows; "Show all" opens the full list.
  Each row leads with one number, the model's home win probability, next to the Kalshi price, with the edge when a
  market exists. Missing prices show "—". There is one filter: "Has Kalshi market".
- **Rankings:** the top 25 by net rating; "Show all" opens all D-I teams. Each row shows rank, team, net, offence,
  defence, tempo and record.

There's also a small model card: which model is live, its 2015-2026 margin error, and Torvik's error on the same games.

**Deferred to Phase 4:** the Tournament outlook card and the Bracket view. Both need the bracket simulator.

## How the data gets there (my call)

**Approaches considered:**

1. **A FastAPI service on the VPS, like CFB.** This fits the family's pattern, but it adds a container and compose
   changes. Torvik blocks datacenter IPs (GitHub runners get a 403), and the VPS may be blocked the same way. I
   couldn't check, because SSH from here is not allowed.
2. **A static snapshot (picked).** A job on the Mac, where Torvik works, refits and writes one JSON file, then
   commits it to `data/site/cbb.json`. The site's Caddy proxies `/api/cbb/*` to that file on
   raw.githubusercontent.com. There is no new service and no VPS change. The cost: the Mac must be awake for the job
   to run (twice daily, like the Kalshi collector), and a stale file shows its `generated_at`.
3. **ESPN-only data on GitHub Actions.** ESPN has no possession counts, so the ratings would be a different model
   from the one that shipped. Rejected.

If the VPS turns out to reach Torvik, the same builder can run there instead. The site does not change.

## Snapshot contract (`data/site/cbb.json`)

```
generated_at: ISO time; asof: date the ratings are fitted through (games strictly before it)
model: {name, sigma, margin_mae_2015_2026, top100_margin_mae, torvik_margin_mae}
games: [{date, home, away, home_espn_id, away_espn_id, neutral, home_rank, away_rank,
         pred_margin, pred_total, home_win_prob, kalshi_home_prob|null, kalshi_ticker|null, edge|null}]
rankings: [{rank, team, espn_id|null, net, off, dfn, tempo, wins, losses}]
```

`edge = home_win_prob - kalshi_home_prob`. Kalshi's price is the mid of the home team's moneyline market (YES bid and
ask) in the latest collector snapshot. Raw model output (`pred_margin`) sits beside the probability.

## Build split

- **Claude:** the snapshot builder (`pipeline/snapshot.py`), the Mac job script, and the Caddy route.
- **opencode workers:** the Sports_Predictor UI, as three PRs: sport wiring, the Games page, the Rankings page.
  Claude reviews each one.
- **Deploying:** merging to Sports_Predictor main deploys the site. That happens only with Kevin's OK. Installing
  the Mac launchd job also needs his OK.
