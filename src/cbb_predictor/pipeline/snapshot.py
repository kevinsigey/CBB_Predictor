"""The site snapshot: data/site/cbb.json (contract: docs/phase3-design.md).

Fits the shipped model (ratings.SHIPPED) on the current season's games strictly before `today`, predicts the next two
game dates, ranks every team, and attaches Kalshi's home moneyline mid where a market exists.
Run: PYTHONPATH=src python -m cbb_predictor.pipeline.snapshot
"""
from __future__ import annotations

import glob
import gzip
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from cbb_predictor.bracket.live import opening_pairs, order64, pool_picks
from cbb_predictor.bracket.outlook import drift_for, outlook
from cbb_predictor.bracket.projection import projected_bracket
from cbb_predictor.config import DATA
from cbb_predictor.data import teams
from cbb_predictor.data.picks import live_shares
from cbb_predictor.evaluate.probabilities import sigma_for, win_prob
from cbb_predictor.features.priors import preseason_prior
from cbb_predictor.models.ratings import SHIPPED, Ratings, fit_ratings, predict
from cbb_predictor.pipeline.backtest import final_ratings
from cbb_predictor.pipeline import ledger
from cbb_predictor.pipeline.chain import returning_by_torvik

OUT = DATA / "site" / "cbb.json"
LEDGER = DATA / "site" / "cbb_ledger.json"  # every published pick, graded when final (pipeline/ledger.py)
BASE_REGRESS = 0.3  # shipped with SHIPPED (docs/phase2-eval.md)


def _espn(name: str) -> str | None:
    return teams.by_torvik(name)


def season_prior(games: pd.DataFrame, season: int, first: int = 2008, returning_fn=returning_by_torvik) -> Ratings | None:
    prior = None
    for s in range(first, season):
        prior = preseason_prior(final_ratings(s, games, prior, SHIPPED), returning_fn(s + 1), BASE_REGRESS)
    return prior


def kalshi_home_probs(rows: list[dict]) -> dict[tuple[str, str], tuple[float, str]]:
    """{(game date, team espn id): (YES mid, ticker)} from the latest snapshot of each active moneyline market."""
    latest: dict[str, dict] = {}
    for r in rows:
        if r.get("stat") != "moneyline" or r.get("status") != "active":
            continue
        if r["ticker"] not in latest or r["snapshot_ts"] > latest[r["ticker"]]["snapshot_ts"]:
            latest[r["ticker"]] = r
    out = {}
    for t, r in latest.items():
        if r.get("yes_bid") is None or r.get("yes_ask") is None:
            continue  # no two-sided quote, no mid
        espn = teams.by_kalshi(t.split("-", 2)[2])  # KXMARMAD-27-<code>; a code may hold a hyphen (L-IL)
        if espn is None:
            continue
        d = datetime.strptime(r["event_ticker"].split("-")[1][:7], "%y%b%d").date().isoformat()
        out[(d, espn)] = ((r["yes_bid"] + r["yes_ask"]) / 2, t)
    return out


def kalshi_codes(ticker: str | None) -> tuple[str | None, str | None, str | None]:
    """(event ticker, home code, away code) from the home team's moneyline ticker, e.g. ...-26DEC14ASUORST-ORST."""
    if not ticker:
        return None, None, None
    event, home = ticker.rsplit("-", 1)
    pair = event.split("-", 1)[1][7:]
    away = pair[len(home):] if pair.startswith(home) else pair[: -len(home)] if pair.endswith(home) else None
    return (event, home, away) if away else (None, None, None)


def tip_off(raw: str | None) -> str | None:
    """ESPN's start ('2026-12-10T19:00Z') as an aware ISO instant, which the paper ledger requires."""
    if not raw:
        return None
    return datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(timezone.utc).isoformat()


SELECTION_SUNDAY = date(2027, 3, 14)
GATE = DATA / "predictions" / "phase4" / "gate.json"
DRIFT = DATA / "predictions" / "phase4" / "drift_sd.csv"


def kalshi_title_mids(rows: list[dict]) -> dict[str, tuple[float, str]]:
    """{team espn id: (YES mid, ticker)} from the latest two-sided snapshot of each active KXMARMAD (title) market."""
    latest: dict[str, dict] = {}
    for r in rows:
        if r.get("stat") == "champion" and r.get("status") == "active" and r["ticker"].startswith("KXMARMAD-"):
            if r["ticker"] not in latest or r["snapshot_ts"] > latest[r["ticker"]]["snapshot_ts"]:
                latest[r["ticker"]] = r
    out = {}
    for t, r in latest.items():
        espn = teams.by_kalshi(t.split("-", 2)[2])  # KXMARMAD-27-<code>; a code may hold a hyphen (L-IL)
        if espn and r.get("yes_bid") is not None and r.get("yes_ask") is not None:
            out[espn] = ((r["yes_bid"] + r["yes_ask"]) / 2, t)
    return out


def tournament_block(gate: dict, **inp) -> dict | None:
    """The site's `tournament` object, or None until the Phase 4 backtest gate passed (docs/phase4-backtest.md)."""
    if not gate.get("passed"):
        return None
    days = (SELECTION_SUNDAY - inp["today"]).days
    sd = drift_for(inp["drift_table"], days)
    rows = outlook(inp["net"], inp["tempo"], inp["conf"], league_tempo=inp["league_tempo"], sigma=inp["sigma"],
                   drift_sd=sd, scenarios=inp["scenarios"], sims=inp["sims"])
    out = []
    for r in rows:
        if r["p_make"] < 0.005:
            continue
        e = _espn(r["team"])
        k = inp["kalshi_title"].get(e)
        out.append({"team": r["team"], "espn_id": e, "conf": r["conf"], "p_make": round(r["p_make"], 4),
                    "seed_mode": r["seed_mode"], **{k: round(r[k], 4) for k in ("p_r32", "p_s16", "p_e8", "p_f4", "p_final", "p_title")},
                    "kalshi_title": None if k is None else round(k[0], 4),
                    "kalshi_title_ticker": None if k is None else k[1]})  # the paper ledger joins futures on this
    return {"as_of": inp["generated_at"], "selection_sunday": SELECTION_SUNDAY.isoformat(), "days_to_selection": days,
            "scenarios": inp["scenarios"], "sims_per_scenario": inp["sims"], "drift_sd": round(sd, 2),
            "backtest": {k: gate[k] for k in ("years", "model_logloss", "seed_logloss")}, "teams": out,
            "bracket": announced_bracket(inp),
            # "if the season ended today" (bracket/projection.py); the real bracket replaces it on Selection Sunday
            "projected": None if inp.get("announced") else projected_bracket(
                inp["net"], inp["tempo"], inp["conf"], league_tempo=inp["league_tempo"], sigma=inp["sigma"])}


def announced_bracket(inp: dict) -> dict | None:
    """P(reach each round) on the real bracket once data/bracket/<season>.json exists (written on Selection Sunday by
    `python -m cbb_predictor.pipeline.bracket`), else None."""
    ann = inp.get("announced")
    if not ann:
        return None
    from cbb_predictor.bracket.live import bracket_probs
    rows = bracket_probs(ann["field"], ann["semis"], net=inp["net"], tempo=inp["tempo"],
                         league_tempo=inp["league_tempo"], sigma=inp["sigma"], played=inp.get("played"))
    title = inp.get("kalshi_title") or {}
    for r in rows:
        k = title.get(_espn(r["team"]))
        r["kalshi_title"], r["kalshi_title_ticker"] = (None, None) if k is None else (round(k[0], 4), k[1])
    return {"year": ann["year"], "semis": ann["semis"], "first_tip": ann.get("first_tip"), "teams": rows,
            "pool": pool_block(inp)}


def pool_block(inp: dict) -> dict:
    """The pool optimiser on the real bracket. It needs the 64 (every opening-round game played) and ESPN's public
    picks; it reruns on each snapshot until the first round-of-64 game is played, then the last run stands (locked)."""
    ann, played = inp["announced"], inp.get("played") or {}
    order = order64(ann["field"], ann["semis"], played)
    if order is None:
        left = sum(p not in played for p in opening_pairs(ann["field"]))
        return {"status": "waiting_for_opening_round", "opening_games_left": left}
    path = Path(inp["pool_file"])
    started = any(frozenset(order[i:i + 2]) in played for i in range(0, 64, 2))
    if started and path.exists():
        return {**json.loads(path.read_text()), "status": "locked"}
    seeds = {t["team"]: int(t["seed"]) for t in ann["field"]}
    try:
        public = live_shares(ann["year"], {t: seeds[t] for t in order})
    except Exception as e:  # ESPN's challenge not open yet, or a team we cannot map: say so, publish no picks
        return {"status": "no_public_picks", "detail": str(e)[:200]}
    out = {"as_of": inp.get("generated_at"), "order": order,
           "sizes": pool_picks(order, net=inp["net"], tempo=inp["tempo"], league_tempo=inp["league_tempo"],
                               sigma=inp["sigma"], public=public)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return {**out, "status": "locked" if started else "ok"}


def build(games: pd.DataFrame, today: date, prior: Ratings | None, model: dict, kalshi: dict,
          generated_at: str, n_days: int = 2, tourney: dict | None = None, tipoffs: dict | None = None) -> dict:
    future = games[games.date >= pd.Timestamp(today)]
    season = int(future.season.min()) if len(future) else int(games.season.max())
    g = games[(games.season == season) & games.d1_both]
    r = fit_ratings(g, today, prior, SHIPPED)

    upcoming = g[(~g.played) & (g.date >= pd.Timestamp(today))]
    days = sorted(upcoming.date.unique())[:n_days]
    playing = set(g.home) | set(g.away)  # the prior also carries teams that have since left D-I
    net = {t: r.off[t] - r.dfn[t] for t in r.off if t in playing}
    order = sorted(net, key=net.get, reverse=True)
    rank = {t: i + 1 for i, t in enumerate(order)}

    out_games = []
    for row in upcoming[upcoming.date.isin(days)].sort_values(["date", "game_id"]).itertuples():
        m, tot = predict(r, row.home, row.away, row.neutral)
        p = float(win_prob(m, model["sigma"]))
        d = row.date.date().isoformat()
        h_id = _espn(row.home)
        k = kalshi.get((d, h_id)) if h_id else None
        event, h_code, a_code = kalshi_codes(None if k is None else k[1])
        tip = (tipoffs or {}).get((d, frozenset({h_id, _espn(row.away)})))
        out_games.append({"game_id": f"{season}:{row.game_id}",  # Torvik ids repeat across seasons
                           "tip_off": tip_off(tip), "date": d, "home": row.home, "away": row.away, "home_espn_id": h_id,
                          "away_espn_id": _espn(row.away), "neutral": bool(row.neutral),
                          "home_rank": rank.get(row.home), "away_rank": rank.get(row.away),
                          "pred_margin": round(m, 2), "pred_total": round(tot, 1), "home_win_prob": round(p, 4),
                          "kalshi_home_prob": None if k is None else round(k[0], 4),
                          "kalshi_ticker": None if k is None else k[1],
                          "edge": None if k is None else round(p - k[0], 4),
                          "kalshi_event": event, "home_kalshi": h_code, "away_kalshi": a_code})

    played = g[g.played & (g.date < pd.Timestamp(today))]
    wins = pd.concat([played.home[played.home_pts > played.away_pts], played.away[played.away_pts > played.home_pts]]).value_counts()
    losses = pd.concat([played.home[played.home_pts < played.away_pts], played.away[played.away_pts < played.home_pts]]).value_counts()
    rankings = []
    for t in order:  # absolute points per 100 (league + team term); net from the rounded figures so the row adds up
        off, dfn = round(r.league_eff + r.off[t], 2), round(r.league_eff + r.dfn[t], 2)
        rankings.append({"rank": rank[t], "team": t, "espn_id": _espn(t), "net": round(off - dfn, 2), "off": off, "dfn": dfn,
                         "tempo": round(r.league_tempo + r.tempo.get(t, 0.0), 1),
                         "wins": int(wins.get(t, 0)), "losses": int(losses.get(t, 0))})
    tournament = None
    if tourney:  # inputs from main(); the block itself returns None while the gate has not passed
        tournament = tournament_block(net=net, tempo={t: r.tempo.get(t, 0.0) for t in net}, league_tempo=r.league_tempo,
                                      sigma=model["sigma"], today=today, generated_at=generated_at, **tourney)
    return {"generated_at": generated_at, "asof": today.isoformat(), "model": model, "games": out_games,
            "rankings": rankings, "tournament": tournament}


def publish(snap: dict, led: dict, out: Path = OUT, ledger_path: Path = LEDGER) -> None:
    """Write the ledger and the snapshot together: if the snapshot fails, the ledger goes back to what it was,
    so it never holds a pick that was not published."""
    before = ledger_path.read_bytes() if ledger_path.exists() else None
    out.parent.mkdir(parents=True, exist_ok=True)
    ledger.save(ledger_path, led)
    try:
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(snap, separators=(",", ":")))
        tmp.replace(out)
    except BaseException:
        if before is None:
            ledger_path.unlink(missing_ok=True)
        else:
            restore = ledger_path.with_suffix(".restore")  # write aside and swap in, so a second fault never truncates it
            restore.write_bytes(before)
            restore.replace(ledger_path)
        raise


def main() -> int:
    from cbb_predictor.data.espn import get_scoreboard
    from cbb_predictor.data.torvik import conferences, fetch_season, load_seasons

    today = datetime.now(ZoneInfo("America/New_York")).date()
    season = today.year + 1 if today.month >= 7 else today.year
    fetch_season(season, max_age_hours=6)
    games = load_seasons(range(2008, season + 1))
    tuned = pd.concat(pd.read_parquet(p) for p in sorted(glob.glob(str(DATA / "predictions" / "A-tuned" / "raw_*.parquet"))))
    past = tuned[(tuned.season >= 2010) & (tuned.season < season)].dropna(subset=["actual_total"])
    model = {"name": "A-tuned", "sigma": round(sigma_for(tuned, season, first=2010), 3),
             "total_sigma": round(float((past.actual_total - past.pred_total).std(ddof=1)), 3),
             "margin_mae_2015_2026": 9.019, "top100_margin_mae": 8.919, "torvik_margin_mae": 8.958}  # docs/phase2-eval.md
    lines = sorted(glob.glob(str(DATA / "lines" / "kalshi_cbb_lines_*.jsonl.gz")))
    kalshi = kalshi_home_probs([json.loads(x) for x in gzip.open(lines[-1])]) if lines else {}
    if lines:  # a D-I code missing from data/teams.json loses its Kalshi price; say so in the job log
        codes = {json.loads(x)["ticker"].rsplit("-", 1)[1] for x in gzip.open(lines[-1])
                 if json.loads(x)["series"] == "KXNCAAMBGAME"}
        codes |= {json.loads(x)["ticker"].split("-", 2)[2] for x in gzip.open(lines[-1])  # title futures, new teams in March
                  if json.loads(x)["series"] == "KXMARMAD"}
        if unmapped := sorted(teams.unmapped_kalshi_codes(codes)):
            print("unmapped Kalshi codes (add to data/teams.json):", ", ".join(unmapped))
    tourney = None
    if GATE.exists():
        gate = json.loads(GATE.read_text())
        title = kalshi_title_mids([json.loads(x) for x in gzip.open(lines[-1])]) if lines else {}
        drift = pd.read_csv(DRIFT, index_col=0)["sd"].to_dict()
        tourney = {"gate": gate, "conf": conferences(season), "drift_table": drift, "kalshi_title": title,
                   "scenarios": 200, "sims": 500}
        if (announced := DATA / "bracket" / f"{season}.json").exists():
            tourney["announced"] = json.loads(announced.read_text())
            tourney["pool_file"] = DATA / "bracket" / f"{season}_pool.json"
            done = games[(games.season == season) & games.played & (games.date >= pd.Timestamp(SELECTION_SUNDAY))]
            tourney["played"] = {frozenset((g.home, g.away)): (g.home if g.home_pts > g.away_pts else g.away)
                                 for g in done.itertuples()}
    tipoffs = {}
    for d in (today + timedelta(days=i) for i in range(4)):  # covers the two game dates in the slate
        try:
            for x in get_scoreboard(d.strftime("%Y%m%d")):
                tipoffs[(d.isoformat(), frozenset({x["home_id"], x["away_id"]}))] = x["tipoff"]
        except Exception as e:  # no tip-off times only means the paper ledger skips those games
            print(f"ESPN scoreboard {d}: {e}")
    snap = build(games, today, season_prior(games, season), model, kalshi,
                 generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), tourney=tourney, tipoffs=tipoffs)
    led = ledger.record(ledger.load(LEDGER), snap["games"], made_at=snap["generated_at"])
    led = ledger.grade(led, games[games.season == season])
    snap["results"] = ledger.results_block(led)
    publish(snap, led)
    print(f"{OUT}: {len(snap['games'])} games, {len(snap['rankings'])} teams, {sum(g['edge'] is not None for g in snap['games'])} with Kalshi")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
