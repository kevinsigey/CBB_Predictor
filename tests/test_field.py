from collections import Counter

import numpy as np
import pytest

from cbb_predictor.bracket.engine import simulate_bracket
from cbb_predictor.bracket.field import auto_bids, layout_2027


def field76():
    # 31 automatic qualifiers (ratings spread), 45 at-large; rating = net points per 100.
    return [(f"T{i:02d}", 30.0 - i * 0.5, i % 5 == 0 or i >= 62) for i in range(76)]


def test_layout_has_12_opening_games_feeding_a_64_team_bracket():
    games, seeds = layout_2027(field76())
    entries = [s for g in games for s in (g["a"], g["b"]) if not s.startswith("W:")]
    assert sorted(entries) == sorted(t for t, _, _ in field76())  # every team enters exactly once
    by_round = Counter(g["round"] for g in games)
    assert by_round == {0: 12, 1: 32, 2: 16, 3: 8, 4: 4, 5: 2, 6: 1}
    assert Counter(seeds.values()) == {**{s: 4 for s in range(1, 11)}, 11: 6, 12: 8, 13: 4, 14: 4, 15: 6, 16: 8}


def test_lowest_automatic_qualifiers_take_lines_15_and_16_and_opening_lines_are_right():
    fld = field76()
    games, seeds = layout_2027(fld)
    autos = sorted((r, t) for t, r, a in fld if a)[:14]
    assert {t for _, t in autos} == {t for t, s in seeds.items() if s >= 15}
    opening = [s for g in games if g["round"] == 0 for s in (g["a"], g["b"])]
    assert Counter(seeds[t] for t in opening) == {11: 4, 12: 8, 15: 4, 16: 8}
    assert seeds["T00"] == 1 and seeds["T03"] == 1 and seeds["T04"] == 2


def test_simulation_probabilities_add_up():
    games, _ = layout_2027(field76())
    rating = {t: r for t, r, _ in field76()}
    out = simulate_bracket(games, lambda a, b, s, d: 1 / (1 + np.exp(-(rating[a] - rating[b]) / 5)), n_sims=2000)
    assert sum(v["champion"] for v in out.values()) == pytest.approx(1.0)
    assert sum(v["reach"][1] for v in out.values()) == pytest.approx(64.0)
    assert out["T00"]["champion"] > out["T75"]["champion"]


def test_auto_bids_pick_one_team_per_conference_favouring_the_best():
    rng = np.random.default_rng(1)
    net = {f"C{c}T{i}": 20.0 - 3 * i for c in range(3) for i in range(10)}
    conf = {t: t[:2] for t in net}
    tempo = {t: 0.0 for t in net}
    wins = Counter()
    for _ in range(300):
        bids = auto_bids(net, tempo, conf, league_tempo=68.0, sigma=11.0, rng=rng)
        assert sorted(bids) == ["C0", "C1", "C2"]
        wins[bids["C0"]] += 1
    assert wins.most_common(1)[0][0] == "C0T0"
    assert "C0T8" not in wins and "C0T9" not in wins  # only the top 8 play
