import gzip
import json
from datetime import datetime, timezone

from cbb_predictor.data import kalshi_lines as kl

GAME = {
    "ticker": "KXNCAAMBGAME-26DEC09SHSUDEN-SHSU", "event_ticker": "KXNCAAMBGAME-26DEC09SHSUDEN",
    "title": "Sam Houston wins", "status": "active", "result": "",
    "yes_bid_dollars": "0.7500", "yes_ask_dollars": "0.7600", "no_bid_dollars": "0.2400", "no_ask_dollars": "0.2500",
    "yes_ask_size_fp": "40.00", "yes_bid_size_fp": "12.00",
    "last_price_dollars": "0.7500", "volume_fp": "13519.45", "open_interest_fp": "900.00",
    "occurrence_datetime": "2026-12-10T02:00:00Z", "close_time": "2026-12-24T02:00:00Z", "expiration_value": "",
}


def test_game_market_is_team_level_with_prices_as_probabilities():
    row = kl.normalize(GAME, "KXNCAAMBGAME", "2026-12-09T15:30:00+00:00")
    assert row["stat"] == "moneyline" and row["player"] is None
    assert (row["yes_bid"], row["yes_ask"], row["no_ask"]) == (0.75, 0.76, 0.25)
    assert (row["yes_ask_size"], row["no_ask_size"]) == (40.0, 12.0)  # NO ask size is the YES bid size


def test_bracket_futures_are_not_player_markets():
    title = "Will Duke reach the Final Four?"
    for series in ("KXMARMADROUND", "KXMARMAD", "KXMAKEMARMAD", "KXMARMADSEED"):
        row = kl.normalize({"title": f"X: {title}"}, series, "t")
        assert row["player"] is None and row["stat"] == kl.SERIES[series]


def test_settled_market_carries_outcome_and_missing_prices_are_none():
    row = kl.normalize({**GAME, "status": "settled", "result": "yes", "yes_bid_dollars": None}, "KXNCAAMBGAME", "t")
    assert row["result"] == "yes" and row["yes_bid"] is None


class _Session:
    def __init__(self):
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append(params)
        markets = [GAME] if params["series_ticker"] == "KXNCAAMBGAME" and params["status"] == "open" else []

        class R:
            status_code = 200

            def raise_for_status(self):
                pass

            def json(self):
                return {"markets": markets, "cursor": ""}
        return R()


def test_collect_reads_open_and_recent_settled_for_every_series(tmp_path):
    s = _Session()
    now = datetime(2026, 12, 9, 15, 30, tzinfo=timezone.utc)
    rows = kl.collect(s, now, settled_days=40)
    assert len(rows) == 1 and rows[0]["series"] == "KXNCAAMBGAME"
    assert {(c["series_ticker"], c["status"]) for c in s.calls} == {(x, st) for x in kl.SERIES for st in ("open", "settled")}
    settled = [c for c in s.calls if c["status"] == "settled"]
    assert all(c["min_close_ts"] == int(datetime(2026, 10, 30, 15, 30, tzinfo=timezone.utc).timestamp()) for c in settled)
    path = kl.write_snapshot(rows, tmp_path, now)
    assert path.name == "kalshi_cbb_lines_2026-12-09.jsonl.gz"
    with gzip.open(path, "rt") as fh:
        assert json.loads(fh.readline())["ticker"] == GAME["ticker"]
