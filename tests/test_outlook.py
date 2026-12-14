import pytest

from cbb_predictor.bracket.outlook import drift_for, outlook


def league(n_conf=20, per=12):
    net, conf = {}, {}
    for c in range(n_conf):
        for i in range(per):
            t = f"C{c:02d}T{i:02d}"
            net[t] = 25.0 - 2.0 * i - 0.6 * c
            conf[t] = f"C{c:02d}"
    return net, conf


def test_outlook_is_a_proper_distribution_and_ranks_by_strength():
    net, conf = league()
    teams = outlook(net, {t: 0.0 for t in net}, conf, league_tempo=68.0, sigma=11.3, drift_sd=3.0,
                    scenarios=20, sims=200, seed=1)
    by = {t["team"]: t for t in teams}
    assert sum(t["p_make"] for t in teams) == pytest.approx(76.0)
    assert sum(t["p_title"] for t in teams) == pytest.approx(1.0, abs=1e-9)
    assert by["C00T00"]["p_make"] == 1.0 and by["C00T00"]["seed_mode"] == 1
    assert by["C00T00"]["p_title"] >= by["C19T00"]["p_title"]
    for t in teams:
        assert 1 >= t["p_make"] >= t["p_r32"] >= t["p_s16"] >= t["p_e8"] >= t["p_f4"] >= t["p_final"] >= t["p_title"] >= 0
    assert [t["p_title"] for t in teams] == sorted((t["p_title"] for t in teams), reverse=True)


def test_drift_interpolates_and_clamps():
    table = {7: 1.0, 14: 2.0, 21: 3.0}
    assert drift_for(table, 10.5) == pytest.approx(1.5)
    assert drift_for(table, 400) == 3.0 and drift_for(table, 0) == 0.0


def test_shrink_toward_pack_cuts_the_leaders_title_chance():
    net, conf = league()
    net["C00T00"] = 40.0
    kw = dict(league_tempo=68.0, sigma=11.3, drift_sd=0.0, scenarios=10, sims=300, seed=2)
    flat = {t["team"]: t for t in outlook(net, {t: 0.0 for t in net}, conf, **kw)}
    same = {t["team"]: t for t in outlook(net, {t: 0.0 for t in net}, conf, a=0.0, b=1.0, **kw)}
    shrunk = {t["team"]: t for t in outlook(net, {t: 0.0 for t in net}, conf, a=0.0, b=0.6, **kw)}
    assert same["C00T00"]["p_title"] == flat["C00T00"]["p_title"]
    assert shrunk["C00T00"]["p_title"] < flat["C00T00"]["p_title"]
