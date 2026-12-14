import numpy as np

from cbb_predictor.bracket.pool import (POINTS, Pool, chalk, leaves, optimise, order64, path, sample_public, scores,
                                        set_pick, simulate, valid)


def strength_matrix():
    rating = np.linspace(30, -10, 64)[np.argsort(np.random.default_rng(0).permutation(64))]
    return 1 / (1 + np.exp(-(rating[:, None] - rating[None, :]) / 6)), rating


def test_geometry():
    assert POINTS.sum() == 1920 and list(leaves(62)) == list(range(64)) and list(leaves(0)) == [0, 1]
    assert path(5, 62) == [2, 33, 48, 56, 60, 62]


def test_simulated_and_public_brackets_are_valid():
    p, _ = strength_matrix()
    rng = np.random.default_rng(1)
    assert all(valid(b) for b in simulate(p, 50, rng))
    s = rng.random((64, 6))
    assert all(valid(b) for b in sample_public(s, 50, rng))


def test_chalk_picks_the_strongest_and_set_pick_stays_valid():
    p, rating = strength_matrix()
    out = simulate(p, 4000, np.random.default_rng(2))
    win = np.zeros((64, 6))
    for r, (a, b) in enumerate(zip([0, 32, 48, 56, 60, 62], [32, 48, 56, 60, 62, 63])):
        win[:, r] = np.bincount(out[:, a:b].ravel(), minlength=64) / len(out)
    c = chalk(win)
    assert valid(c) and c[62] == int(np.argmax(win[:, 5]))
    for g, t in [(62, 0), (40, list(leaves(40))[0]), (5, 10), (5, 11)]:
        assert valid(set_pick(c, t, g))


def test_optimiser_never_lowers_p_win_and_leans_contrarian_in_big_pools():
    p, rating = strength_matrix()
    rng = np.random.default_rng(3)
    out = simulate(p, 800, rng)
    win = np.zeros((64, 6))
    for r, (a, b) in enumerate(zip([0, 32, 48, 56, 60, 62], [32, 48, 56, 60, 62, 63])):
        win[:, r] = np.bincount(out[:, a:b].ravel(), minlength=64) / len(out)
    public = win.copy()
    fav = int(np.argmax(rating))
    public[fav, 3:] = np.minimum(1.0, public[fav, 3:] * 3)  # the crowd piles on the favourite late
    opp = sample_public(public, 400, rng)
    c = chalk(win)
    pool = Pool(out, opp, k=1000)
    best, val = optimise(pool, c, sweeps=1)
    assert valid(best) and val >= pool.p_win(c)
    assert scores(c[None], out).shape == (800, 1)


def test_order64_resolves_opening_round():
    teams = [f"T{i}" for i in range(65)]
    rows, gid = [], 0
    rows.append({"id": "ff", "date": "2025-03-18", "teams": [("T63", 16), ("T64", 16)], "winner": "T64"})
    alive = teams[:63] + ["T64"]
    day = 20
    while len(alive) > 1:
        nxt = []
        for i in range(0, len(alive), 2):
            gid += 1
            rows.append({"id": f"g{gid:03d}", "date": f"2025-03-{day}", "teams": [(alive[i], 1), (alive[i + 1], 1)],
                         "winner": alive[i]})
            nxt.append(alive[i])
        alive, day = nxt, day + 1
    assert order64(rows) == alive_order(teams)


def alive_order(teams):
    return teams[:63] + ["T64"]
