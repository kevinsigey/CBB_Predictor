import collections
import gzip
import json
import re
from pathlib import Path

import pytest

from cbb_predictor.data import teams
from cbb_predictor.data.torvik import TorvikBlocked, load_seasons

LINES = Path(__file__).resolve().parents[1] / "data" / "lines"


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower().replace("&", "and").replace("saint ", "st ").replace("st.", "st").replace("state", "st"))


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "kalshi_game_titles.json"


def _kalshi_titles_pinned():
    """Kalshi game codes as of 2026-12-13. Pinned: new codes from the collector show up in the snapshot job's log
    (snapshot.main), not as a red CI run on every push."""
    return json.loads(FIXTURE.read_text())


def _kalshi_titles():
    out = {}
    for f in sorted(LINES.glob("kalshi_cbb_lines_*.jsonl.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                if r["series"] == "KXNCAAMBGAME":
                    out[r["ticker"].rsplit("-", 1)[1]] = re.sub(r"\s+wins\b.*$", "", r["title"]).strip()
    return out


def test_365_teams():
    assert len(teams.load_table()["teams"]) == 365


def test_every_current_d1_torvik_team_maps():
    try:
        df = load_seasons([2027]).query("d1_both")
    except TorvikBlocked as e:  # GitHub runners get a 403; the check runs wherever Torvik is reachable
        pytest.skip(str(e))
    missing = {n for n in set(df.home) | set(df.away) if teams.by_torvik(n) is None}
    assert not missing, sorted(missing)


def test_every_kalshi_game_code_is_mapped_or_known_non_d1():
    unmapped = sorted(teams.unmapped_kalshi_codes(_kalshi_titles_pinned()))
    assert not unmapped, unmapped


def test_kalshi_code_title_agrees_with_mapped_team():
    """Guards the abbreviation pass: Kalshi's CHST is Christendom, not Chicago State's ESPN 'CHST'."""
    table = teams.load_table()
    reviewed = table["reviewed_title_aliases"]
    wrong = []
    for code, title in _kalshi_titles_pinned().items():
        espn_id = teams.by_kalshi(code)
        if espn_id is None or reviewed.get(code) == title:
            continue
        t = teams.by_espn(espn_id)
        if _norm(title) not in {_norm(t["location"]), _norm(t["torvik_name"])}:
            wrong.append((code, title, t["location"]))
    assert not wrong, wrong


@pytest.mark.parametrize("key", ["torvik_name", "espn_id"])
def test_no_name_maps_to_two_teams(key):
    c = collections.Counter(t[key] for t in teams.load_table()["teams"])
    assert [k for k, v in c.items() if v > 1] == []


def test_no_kalshi_code_maps_to_two_teams():
    t = teams.load_table()
    c = collections.Counter([x for r in t["teams"] for x in r["kalshi_codes"]] + t["non_d1_kalshi_codes"])
    assert [k for k, v in c.items() if v > 1] == []
