"""Barttorvik's per-season schedule CSV (`{year}_super_sked.csv`): every game's result, possessions, and Torvik's pregame line.

The file has no header. Column meanings were decoded on 2026-12-09 against real rows:
  0 game id, 1 date (m/d/yy), 6 "99" = a non-D-I opponent, 7 "1" = neutral site,
  8 team1 (listed first: the away team, or either side at a neutral site), 14 team2 (home),
  25 possessions, 27 team1 points, 28 team2 points (both empty until played),
  54 a stringified list whose items 3 and 4 are Torvik's PREGAME projected points for team1 and team2.
Columns 4, 9-11 and 15-17 are recomputed from end-of-season ratings, so they carry hindsight: never read them.

Torvik's pregame list (col 54) exists from 2015 on; 2008-2014 rows carry NaN tv_* columns.
Season label = spring year (2027 is the 2026-27 season). A bot-check page instead of CSV raises TorvikBlocked; nothing is cached.
"""
from __future__ import annotations

import ast
import csv
import time
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

from cbb_predictor.config import CACHE

URL = "https://barttorvik.com/{year}_super_sked.csv"
_last_fetch = [0.0]


class TorvikBlocked(RuntimeError):
    """Torvik served an HTML page (bot check) instead of the CSV."""


def _current_season(now: pd.Timestamp | None = None) -> int:
    now = now or pd.Timestamp.now()
    return now.year + 1 if now.month >= 8 else now.year


def fetch_season(year: int, cache_dir: Path = CACHE / "torvik", max_age_hours: float = 20) -> Path:
    return _fetch(URL.format(year=year), Path(cache_dir) / f"{year}_super_sked.csv", year, max_age_hours)


def conferences(year: int, cache_dir: Path = CACHE / "torvik", max_age_hours: float = 20) -> dict[str, str]:
    """{Torvik team name: conference} from Torvik's team results for `year`."""
    path = _fetch(f"https://barttorvik.com/{year}_team_results.csv", Path(cache_dir) / f"{year}_team_results.csv",
                  year, max_age_hours)
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["team"]: r["conf"] for r in csv.DictReader(fh)}


def _fetch(url: str, path: Path, year: int, max_age_hours: float) -> Path:
    fresh = path.exists() and (year < _current_season() or time.time() - path.stat().st_mtime < max_age_hours * 3600)
    if fresh:
        return path
    wait = 1.0 - (time.monotonic() - _last_fetch[0])
    if wait > 0:
        time.sleep(wait)
    r = requests.get(url, timeout=60)
    _last_fetch[0] = time.monotonic()
    if r.status_code == 403:  # Torvik refuses some hosts outright (GitHub Actions runners, 2026-12-09)
        raise TorvikBlocked(f"Torvik refused {year} with 403 from this host")
    r.raise_for_status()
    if r.text.lstrip().startswith("<"):
        raise TorvikBlocked(f"Torvik returned HTML for {year}, not CSV (bot check?)")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(r.text, encoding="utf-8")
    tmp.replace(path)
    return path


def _num(v: str) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _pregame(cell: str) -> tuple[float, float]:
    try:
        items = ast.literal_eval(cell)
        return float(items[3]), float(items[4])
    except (ValueError, SyntaxError, IndexError, TypeError):
        return float("nan"), float("nan")


def parse_season(path: Path, year: int) -> pd.DataFrame:
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for c in csv.reader(fh):
            if len(c) < 55:
                continue
            tv_a, tv_h = _pregame(c[54])
            a, h = _num(c[27]), _num(c[28])
            rows.append({
                "season": year, "game_id": c[0], "date": pd.to_datetime(c[1], format="%m/%d/%y"),
                "away": c[8], "home": c[14], "neutral": c[7] == "1", "d1_both": c[6] != "99",
                "poss": _num(c[25]), "away_pts": a, "home_pts": h,
                "played": not (pd.isna(a) or pd.isna(h)),
                "tv_away_pts": tv_a, "tv_home_pts": tv_h,
            })
    return pd.DataFrame(rows)


def load_seasons(years: Iterable[int]) -> pd.DataFrame:
    return pd.concat([parse_season(fetch_season(y), y) for y in years], ignore_index=True)
