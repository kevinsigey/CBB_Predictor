"""The track record: every pick the snapshot publishes, recorded once and graded when the game is final.

One pick per game, the earliest recorded; reruns never replace it (predictor-hub
docs/superpowers/specs/2026-10-01-track-record-counts-every-pick.md). Every graded pick counts; `pre_tip`
is the subset whose tip-off time proves it was made before the game.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

KEEP = ("date", "home", "away", "tip_off", "home_win_prob", "pred_margin", "pred_total", "kalshi_home_prob")


def key(date: str, home: str, away: str) -> str:
    return f"{date}:{home}:{away}"


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def save(path: Path, ledger: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ledger, separators=(",", ":"), sort_keys=True))
    tmp.replace(path)


def record(ledger: dict, games: list[dict], made_at: str) -> dict:
    """Add each game not yet in the ledger. A recorded pick is immutable."""
    out = dict(ledger)
    for g in games:
        k = key(g["date"], g["home"], g["away"])
        if k not in out:
            out[k] = {**{f: g.get(f) for f in KEEP}, "made_at": made_at}
    return out


def grade(ledger: dict, games: pd.DataFrame) -> dict:
    """Fill final scores from the season's games frame (Torvik names, `played` rows)."""
    finals = {key(r.date.date().isoformat(), r.home, r.away): (r.home_pts, r.away_pts)
              for r in games[games.played].itertuples()}
    out = {}
    for k, p in ledger.items():
        if "home_pts" not in p and k in finals:
            h, a = finals[k]
            p = {**p, "home_pts": int(h), "away_pts": int(a)}
        out[k] = p
    return out


def _pre_tip(p: dict) -> bool:
    """Made before tip-off; without a tip time, only a pick made before the game date began (Eastern) proves it."""
    made = pd.Timestamp(p["made_at"])
    if p.get("tip_off"):
        return made < pd.Timestamp(p["tip_off"])
    return made < pd.Timestamp(p["date"]).tz_localize("America/New_York")


def results_block(ledger: dict, keep: int = 200) -> dict:
    """The site's `results` object: tallies over every graded pick, and the newest `keep` picks."""
    graded = sorted((p for p in ledger.values() if "home_pts" in p), key=lambda p: (p["date"], p["home"]), reverse=True)
    picks, errs, brier = [], [], []
    for p in graded:
        home_won = p["home_pts"] > p["away_pts"]
        pick_home = p["home_win_prob"] >= 0.5
        picks.append({"date": p["date"], "home": p["home"], "away": p["away"],
                      "pick": p["home"] if pick_home else p["away"], "prob": round(max(p["home_win_prob"], 1 - p["home_win_prob"]), 4),
                      "home_pts": p["home_pts"], "away_pts": p["away_pts"], "hit": pick_home == home_won,
                      "made_at": p["made_at"], "tip_off": p.get("tip_off"), "pre_tip": _pre_tip(p)})
        errs.append(abs(p["pred_margin"] - (p["home_pts"] - p["away_pts"])))
        if p.get("kalshi_home_prob") is not None:
            y = float(home_won)
            brier.append(((p["home_win_prob"] - y) ** 2, (p["kalshi_home_prob"] - y) ** 2))

    def tally(rows):
        return {"correct": sum(r["hit"] for r in rows), "n": len(rows)}

    return {"counted": tally(picks), "pre_tip": tally([r for r in picks if r["pre_tip"]]),
            "margin_mae": round(sum(errs) / len(errs), 2) if errs else None,
            "vs_market": {"n": len(brier), "model_brier": round(sum(b[0] for b in brier) / len(brier), 4),
                          "market_brier": round(sum(b[1] for b in brier) / len(brier), 4)} if brier else None,
            "picks": picks[:keep]}
