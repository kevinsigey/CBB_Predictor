"""Collect Kalshi's men's college basketball markets as a free, public record of what the market thought.

Copied from NBA_Predictor's collector. Per-game moneyline / spread / total markets, plus the March Madness futures
(make the tournament, seed, reach round, champion), because the bracket is the goal and the market's view of it
only exists if we snapshot it as the season goes. Reading them needs no account, key or credits. Snapshots taken
before tip-off are the lines; the same markets settle afterwards with a yes/no `result`.

`floor_strike` is the real threshold (the over of a spread/total line). Prices are dollars in [0, 1]. A missing or
zero bid/ask means no quote, not a 0% market.
"""
from __future__ import annotations

import gzip
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"
#: Kalshi series ticker -> the stat it prices.
SERIES = {
    "KXNCAAMBGAME": "moneyline",
    "KXNCAAMBSPREAD": "spread",
    "KXNCAAMBTOTAL": "total",
    "KXMAKEMARMAD": "make_tournament",
    "KXMARMADSEED": "seed",
    "KXMARMADROUND": "reach_round",
    "KXMARMAD": "champion",
}
LINES_DIR = Path("data/lines")
PAGE_LIMIT = 1000
SETTLED_LOOKBACK_DAYS = 4


def _dollars(value) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v


_TEAM_LEVEL = {"moneyline", "spread", "total", "make_tournament", "seed", "reach_round", "champion"}


def stat_is_player(stat: str | None) -> bool:
    return stat is not None and stat not in _TEAM_LEVEL


def normalize(market: dict, series: str, snapshot_ts: str) -> dict:
    """One flat row per market rung. Pure; the unit of everything downstream."""
    title = market.get("title") or ""
    # Player rungs read "Name: 25+ points"; game rungs ("Sacramento wins", "Full Game: Over 243.5 points scored") keep only
    # the raw title, because their subject is a team or the game, not a player.
    is_player = stat_is_player(SERIES.get(series))
    player = title.split(":", 1)[0].strip() if (is_player and ":" in title) else None
    return {
        "snapshot_ts": snapshot_ts,
        "series": series,
        "stat": SERIES.get(series),
        "ticker": market.get("ticker"),
        "title": title,
        "event_ticker": market.get("event_ticker"),
        "player": player,
        "line": _dollars(market.get("floor_strike")),
        "yes_bid": _dollars(market.get("yes_bid_dollars")),
        "yes_ask": _dollars(market.get("yes_ask_dollars")),
        "no_bid": _dollars(market.get("no_bid_dollars")),
        "no_ask": _dollars(market.get("no_ask_dollars")),
        "last": _dollars(market.get("last_price_dollars")),
        "volume": _dollars(market.get("volume_fp")),
        "open_interest": _dollars(market.get("open_interest_fp")),
        # Contracts resting at the best ask. Kalshi's NO ask is the YES bid seen
        # from the other side, so the NO ask's size is the YES bid size.
        "yes_ask_size": _dollars(market.get("yes_ask_size_fp")),
        "no_ask_size": _dollars(market.get("yes_bid_size_fp")),
        "status": market.get("status"),
        "result": market.get("result") or None,
        "settlement_value": market.get("expiration_value") or None,
        "occurrence": market.get("occurrence_datetime") or market.get("expected_expiration_time"),
        "close_time": market.get("close_time"),
    }


def _get(session, path: str, params: dict) -> dict:
    for attempt in range(4):
        r = session.get(f"{BASE_URL}{path}", params=params, timeout=30)
        if r.status_code == 429:  # public API rate limit: back off, never hammer
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Kalshi rate-limited {path} after retries")


def fetch_series(session, series: str, status: str, min_close_ts: int | None = None) -> list[dict]:
    markets: list[dict] = []
    cursor = None
    while True:
        params = {"series_ticker": series, "status": status, "limit": PAGE_LIMIT}
        if min_close_ts is not None:
            params["min_close_ts"] = min_close_ts
        if cursor:
            params["cursor"] = cursor
        body = _get(session, "/markets", params)
        markets.extend(body.get("markets") or [])
        cursor = body.get("cursor")
        if not cursor:
            return markets


def collect(session=None, now: datetime | None = None, settled_days: int = SETTLED_LOOKBACK_DAYS) -> list[dict]:
    """Open markets (the pre-game lines) plus the last few days of settled ones (their outcomes)."""
    session = session or requests.Session()
    now = now or datetime.now(timezone.utc)
    ts = now.isoformat(timespec="seconds")
    since = int((now - timedelta(days=settled_days)).timestamp())
    rows: list[dict] = []
    for series in SERIES:
        for status, min_close in (("open", None), ("settled", since)):
            for m in fetch_series(session, series, status, min_close):
                rows.append(normalize(m, series, ts))
    return rows


def write_snapshot(rows: list[dict], out_dir: Path = LINES_DIR, now: datetime | None = None) -> Path | None:
    """Append to today's gzip JSONL file (one file per UTC day, so the repo grows by one small file a day)."""
    if not rows:
        return None
    now = now or datetime.now(timezone.utc)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"kalshi_cbb_lines_{now:%Y-%m-%d}.jsonl.gz"
    with gzip.open(path, "at", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    return path


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--settled-days", type=int, default=SETTLED_LOOKBACK_DAYS,
                    help="how far back to pull settled markets (a one-off backfill uses a larger value)")
    rows = collect(settled_days=ap.parse_args(argv).settled_days)
    path = write_snapshot(rows)
    open_rows = sum(1 for r in rows if r["status"] == "active")
    print(f"kalshi lines: {len(rows)} rows ({open_rows} open) -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
