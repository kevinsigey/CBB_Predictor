"""The announced bracket: built from each team's region and seed (src/cbb_predictor/bracket/live.py)."""
import json
from pathlib import Path

import pytest

from cbb_predictor.bracket.live import bracket_from_field, leaf_sets
from cbb_predictor.data.tourney import build_bracket, parse_field

FIX = Path(__file__).parent / "fixtures"
REGIONS = ["East", "West", "South", "Midwest"]
SEMIS = [["East", "West"], ["South", "Midwest"]]


def field(extra: dict[tuple[str, int], int]) -> list[dict]:
    """One team per region and seed, plus `extra[(region, seed)]` more on that line (opening-round games)."""
    out = []
    for r in REGIONS:
        for s in range(1, 17):
            for k in range(1 + extra.get((r, s), 0)):
                out.append({"team": f"{r}{s}{'abc'[k]}", "region": r, "seed": s})
    return out


def test_a_68_team_field_has_four_opening_games_and_one_final():
    games = bracket_from_field(field({("East", 16): 1, ("West", 11): 1, ("South", 16): 1, ("Midwest", 11): 1}), SEMIS)
    assert len(games) == 67
    assert sorted(g["round"] for g in games).count(0) == 4 and [g["round"] for g in games].count(6) == 1
    opening = {frozenset((g["a"], g["b"])) for g in games if g["round"] == 0}
    assert frozenset({"East16a", "East16b"}) in opening


def test_a_76_team_field_has_twelve_opening_games():
    extra = {(r, s): 1 for r in REGIONS for s in (12, 16)} | {("East", 11): 1, ("West", 11): 1, ("South", 15): 1,
                                                              ("Midwest", 15): 1}
    games = bracket_from_field(field(extra), SEMIS)
    assert len(games) == 75 and [g["round"] for g in games].count(0) == 12


def test_first_round_pairs_one_with_sixteen_and_semis_follow_the_announced_pairing():
    games = bracket_from_field(field({}), SEMIS)
    leaves = leaf_sets(games)
    r1 = {frozenset(leaves[g["id"]]) for g in games if g["round"] == 1}
    assert frozenset({"East1a", "East16a"}) in r1 and frozenset({"East8a", "East9a"}) in r1
    semis = [leaves[g["id"]] for g in games if g["round"] == 5]
    assert {frozenset({t[:4] for t in s}) for s in semis} == {frozenset({"East", "West"}), frozenset({"Sout", "Midw"})}


@pytest.mark.parametrize("bad, msg", [
    (lambda f: [t for t in f if t["team"] != "East7a"], "East has no 7 seed"),
    (lambda f: f + [{"team": "x", "region": "East", "seed": 7}, {"team": "y", "region": "East", "seed": 7}], "3 teams"),
])
def test_a_malformed_field_is_refused(bad, msg):
    with pytest.raises(ValueError, match=msg):
        bracket_from_field(bad(field({})), SEMIS)


def test_semis_must_pair_the_four_regions():
    with pytest.raises(ValueError, match="semis"):
        bracket_from_field(field({}), [["East", "West"], ["East", "South"]])


def test_2026_announced_field_rebuilds_the_bracket_that_was_played():
    announced = json.loads((FIX / "field_2026.json").read_text())
    played = [{**r, "teams": [tuple(t) for t in r["teams"]]} for r in json.loads((FIX / "tourney_2026.json").read_text())]
    built = bracket_from_field(announced["field"], announced["semis"])
    actual, _, _, _ = build_bracket(played)
    by_round = lambda gs: sorted((g["round"], sorted(v)) for g in gs for v in [leaf_sets(gs)[g["id"]]])  # noqa: E731
    assert by_round(built) == by_round(actual)


def test_parse_field_reads_region_and_seed_and_skips_placeholders():
    def ev(note, *sides):
        return {"competitions": [{"notes": [{"headline": f"NCAA Men's Basketball Championship - {note}"}],
                                  "competitors": [{"team": {"id": i}, "curatedRank": {"current": s}} for i, s in sides]}]}
    events = [ev("West Region - First Four", ("152", 11), ("251", 11)),
              ev("West Region - 1st Round", ("150", 6), ("-1", 11)),       # winner of the First Four, not yet known
              ev("Final Four", ("150", 6), ("2", 1)),                       # no region: not an entry game
              {"competitions": [{"notes": [{"headline": "NIT - First Round"}], "competitors": []}]}]
    out = parse_field(events, name=lambda i: {"152": "N.C. State", "251": "Texas", "150": "Duke"}.get(i))
    assert sorted((t["team"], t["region"], t["seed"]) for t in out) == [
        ("Duke", "West", 6), ("N.C. State", "West", 11), ("Texas", "West", 11)]


def test_bracket_probs_sum_to_the_bracket_and_favour_the_best_team():
    from cbb_predictor.bracket.live import bracket_probs
    f = field({("East", 16): 1, ("West", 11): 1, ("South", 16): 1, ("Midwest", 11): 1})
    net = {t["team"]: 30.0 - 2 * t["seed"] + (3.0 if t["team"] == "West1a" else 0.0) for t in f}
    rows = bracket_probs(f, SEMIS, net=net, tempo={}, league_tempo=68.0, sigma=11.0, sims=4000)
    by = {r["team"]: r for r in rows}
    assert len(rows) == 68 and sum(r["p_r64"] for r in rows) == pytest.approx(64, abs=0.01)
    assert sum(r["p_title"] for r in rows) == pytest.approx(1, abs=0.01)
    assert max(rows, key=lambda r: r["p_title"])["team"] == "West1a"
    assert 0 < by["East16a"]["p_r64"] < 1 and by["East1a"]["p_r64"] == 1
    assert (by["East1a"]["region"], by["East1a"]["seed"]) == ("East", 1)
    assert set(by["East1a"]) == {"team", "region", "seed", "p_r64", "p_r32", "p_s16", "p_e8", "p_f4", "p_final", "p_title"}


# --- the 64-team order for the pool optimiser -----------------------------------------------------------------------

def groups(order: list[str]) -> list[set]:
    return [frozenset(order[i:i + 2 ** k]) for k in range(1, 7) for i in range(0, 64, 2 ** k)]


def test_order64_waits_for_every_opening_game():
    from cbb_predictor.bracket.live import opening_pairs, order64
    f = field({("East", 16): 1, ("West", 11): 1})
    pairs = opening_pairs(f)
    assert sorted(sorted(p) for p in pairs) == [["East16a", "East16b"], ["West11a", "West11b"]]
    assert order64(f, SEMIS, {pairs[0]: sorted(pairs[0])[0]}) is None
    order = order64(f, SEMIS, {p: sorted(p)[0] for p in pairs})
    assert len(set(order)) == 64 and "East16a" in order and "East16b" not in order


def test_2026_order_matches_the_bracket_that_was_played():
    from cbb_predictor.bracket.live import opening_pairs, order64
    from cbb_predictor.bracket.pool import order64 as played_order
    announced = json.loads((FIX / "field_2026.json").read_text())
    played = [{**r, "teams": [tuple(t) for t in r["teams"]]} for r in json.loads((FIX / "tourney_2026.json").read_text())]
    won = {frozenset(t for t, _ in r["teams"]): r["winner"] for r in played}
    order = order64(announced["field"], announced["semis"], {p: won[p] for p in opening_pairs(announced["field"])})
    assert set(groups(order)) == set(groups(played_order(played)))


def test_pool_picks_returns_a_valid_bracket_per_pool_size_no_worse_than_chalk():
    from cbb_predictor.bracket.live import pool_picks
    from cbb_predictor.bracket.pool import valid
    order = [f"T{i:02d}" for i in range(64)]
    net = {t: 20.0 - (i % 16) for i, t in enumerate(order)}
    net["T00"] = 30.0
    public = {t: [0.5] * 6 for t in order}  # a public that picks at random
    out = pool_picks(order, net=net, tempo={}, league_tempo=68.0, sigma=11.0, public=public, sizes=[10], n=300, m=300)
    k = out["10"]
    idx = {t: i for i, t in enumerate(order)}
    assert valid(__import__("numpy").array([idx[t] for t in k["picks"]]))
    assert len(k["picks"]) == 63 and k["champion"] == k["picks"][-1] and len(k["final_four"]) == 4
    assert k["p_win"] >= k["p_win_chalk"] and k["chalk_champion"] == "T00"


# --- results as the tournament is played --------------------------------------------------------------------------

def test_played_games_are_fixed_and_the_champion_is_certain_once_the_final_is_in():
    from cbb_predictor.bracket.live import bracket_probs
    announced = json.loads((FIX / "field_2026.json").read_text())
    played = json.loads((FIX / "tourney_2026.json").read_text())
    won = {frozenset(t for t, _ in r["teams"]): r["winner"] for r in played}
    champ = played[-1]["winner"]
    net = {t["team"]: 20.0 - t["seed"] for t in announced["field"]}
    kw = dict(net=net, tempo={}, league_tempo=68.0, sigma=11.0, sims=500)
    done = {r["team"]: r for r in bracket_probs(announced["field"], announced["semis"], played=won, **kw)}
    assert done[champ]["p_title"] == 1.0 and sum(r["p_title"] for r in done.values()) == 1.0
    opening = {frozenset(t for t, _ in r["teams"]): r["winner"] for r in sorted(played, key=lambda r: r["date"])[:4]}
    early = {r["team"]: r for r in bracket_probs(announced["field"], announced["semis"], played=opening, **kw)}
    losers = [t for p, w in opening.items() for t in p if t != w]
    assert len(opening) == 4 and all(early[t]["p_r64"] == 0 for t in losers)
    assert all(early[w]["p_r64"] == 1 for w in opening.values())


def test_a_result_that_does_not_fit_the_bracket_is_ignored():
    from cbb_predictor.bracket.live import bracket_probs
    f = field({})
    net = {t["team"]: 10.0 for t in f}
    out = {r["team"]: r for r in bracket_probs(f, SEMIS, played={frozenset({"East1a", "West1a"}): "East1a"},
                                                net=net, tempo={}, league_tempo=68.0, sigma=11.0, sims=200)}
    assert 0 < out["West1a"]["p_r32"] < 1  # a regular-season meeting is not a tournament result


def test_first_tip_is_the_earliest_tournament_game():
    from cbb_predictor.data.tourney import first_tip
    def ev(note, when):
        return {"date": when, "competitions": [{"notes": [{"headline": note}], "competitors": []}]}
    events = [ev("NCAA Men's Basketball Championship - West Region - 1st Round", "2027-03-18T16:15Z"),
              ev("NCAA Men's Basketball Championship - South Region - First Four", "2027-03-16T22:40Z"),
              ev("NIT - First Round", "2027-03-15T23:00Z")]
    assert first_tip(events) == "2027-03-16T22:40:00+00:00"
    assert first_tip([]) is None
