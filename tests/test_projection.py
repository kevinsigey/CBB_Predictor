from collections import Counter

import pytest

from cbb_predictor.bracket.projection import REGIONS, projected_bracket


@pytest.fixture(scope="module")
def out():
    # 31 conferences of 6; net falls with the team number, so team 0 is the best in the country.
    net = {f"T{i}": 40.0 - i * 0.3 for i in range(186)}
    conf = {f"T{i}": f"C{i % 31}" for i in range(186)}
    return projected_bracket(net, {}, conf, league_tempo=68.0, sigma=11.0, sims=2000)


def test_field_is_76_with_every_conference_champion(out):
    teams = {t["team"]: t for t in out["teams"]}
    assert len(teams) == 76
    for c in range(31):
        assert teams[f"T{c}"]["auto"] is True  # T0..T30 are each conference's best
    assert sum(t["auto"] for t in teams.values()) == 31


def test_each_region_has_seeds_one_to_sixteen(out):
    for region in REGIONS:
        seeds = Counter(t["seed"] for t in out["teams"] if t["region"] == region)
        assert sorted(seeds) == list(range(1, 17))
        opening = sum(1 for g in out["games"] if g["round"] == 0 and g["region"] == region)
        assert sum(seeds.values()) == 16 + opening  # each opening game puts two teams on one line


def test_games_follow_the_favourite_path(out):
    games = {g["id"]: g for g in out["games"]}
    assert len(games) == 75  # 12 opening + 32 + 16 + 8 + 4 + 2 + 1
    for g in games.values():
        assert 0 < g["p_a"] < 1
        assert g["pick"] == (g["a"] if g["p_a"] >= 0.5 else g["b"])
        for side, src in (("a", g["a_from"]), ("b", g["b_from"])):
            if src:
                assert g[side] == games[src]["pick"]
    final = next(g for g in games.values() if g["round"] == 6)
    assert final["region"] is None and final["pick"] == "T0"


def test_opening_and_region_games_carry_their_region(out):
    for g in out["games"]:
        assert (g["region"] in REGIONS) == (g["round"] <= 4)


def test_round_odds_are_consistent(out):
    teams = out["teams"]
    assert sum(t["p_title"] for t in teams) == pytest.approx(1.0)
    assert sum(t["p_f4"] for t in teams) == pytest.approx(4.0)
    for t in teams:
        assert t["p_r32"] >= t["p_s16"] >= t["p_e8"] >= t["p_f4"] >= t["p_final"] >= t["p_title"]


def test_seeds_do_not_depend_on_hash_order_when_ratings_tie():
    import os, subprocess, sys
    from pathlib import Path
    import cbb_predictor
    src = str(Path(cbb_predictor.__file__).parents[1])  # CI puts src on the path via pytest, not the environment
    code = ("from cbb_predictor.bracket.projection import projected_bracket as p;"
            "net={f'T{i}': float(i // 6) for i in range(186)}; conf={f'T{i}': f'C{i % 31}' for i in range(186)};"
            "print([(t['team'], t['seed'], t['region']) for t in p(net, {}, conf, league_tempo=68.0, sigma=11.0, sims=10)['teams']])")
    run = lambda seed: subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                                      env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": os.pathsep.join(filter(None, (src, os.environ.get("PYTHONPATH"))))}).stdout
    assert run("1") == run("2") == run("3")
