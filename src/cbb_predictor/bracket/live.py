"""The announced bracket, built from each team's region and seed (Phase 6, Selection Sunday).

Teams that share a region and seed meet in the opening round; the region then follows the standard 1-16, 8-9, ...
pairing order, and the national semifinals pair the regions as announced. Works for the 68- and 76-team formats:
the number of opening-round games is read from the field, not assumed.
"""
from __future__ import annotations

from collections import defaultdict

from cbb_predictor.bracket.field import REGION_ORDER


def bracket_from_field(field: list[dict], semis: list[list[str]]) -> list[dict]:
    """[{team, region, seed}] + [[region, region], [region, region]] -> engine games (rounds 0 opening ... 6 final)."""
    lines: dict[tuple[str, int], list[str]] = defaultdict(list)
    for t in field:
        lines[(t["region"], int(t["seed"]))].append(t["team"])
    regions = sorted({r for r, _ in lines})
    if len(regions) != 4 or sorted(r for pair in semis for r in pair) != regions or len(semis) != 2:
        raise ValueError(f"semis {semis} must pair the four regions {regions}")
    games: list[dict] = []

    def game(rnd: int, a: str, b: str) -> str:
        gid = f"R{rnd}-{sum(g['round'] == rnd for g in games) + 1}"
        games.append({"id": gid, "round": rnd, "a": a, "b": b, "site": "neutral", "date": f"R{rnd}", "winner": None})
        return f"W:{gid}"

    champs = {}
    for region in regions:
        slot = {}
        for seed in range(1, 17):
            ts = lines.get((region, seed), [])
            if not ts:
                raise ValueError(f"{region} has no {seed} seed")
            if len(ts) > 2:
                raise ValueError(f"{region} {seed} seed has {len(ts)} teams")
            slot[seed] = ts[0] if len(ts) == 1 else game(0, *ts)
        alive = [game(1, slot[REGION_ORDER[j]], slot[REGION_ORDER[j + 1]]) for j in range(0, 16, 2)]
        for rnd in (2, 3, 4):
            alive = [game(rnd, alive[j], alive[j + 1]) for j in range(0, len(alive), 2)]
        champs[region] = alive[0]
    game(6, *(game(5, champs[a], champs[b]) for a, b in semis))
    return games


def leaf_sets(games: list[dict]) -> dict[str, set[str]]:
    """{game id: every team that could play in it}."""
    out: dict[str, set[str]] = {}
    for g in sorted(games, key=lambda g: g["round"]):
        out[g["id"]] = set().union(*(out[s[2:]] if s.startswith("W:") else {s} for s in (g["a"], g["b"])))
    return out


ROUND_KEYS = ["p_r64", "p_r32", "p_s16", "p_e8", "p_f4", "p_final"]  # P(plays in engine round 1..6)


def apply_results(games: list[dict], played: dict[frozenset, str]) -> list[dict]:
    """Fix the winner of every bracket game already played. A game counts only when both of its actual participants
    are known (earlier rounds decided) and that pair has a result: so a regular-season meeting never leaks in."""
    who: dict[str, str] = {}  # game id -> its winner, once fixed
    out = []
    for g in sorted(games, key=lambda g: g["round"]):
        sides = [who.get(s[2:]) if s.startswith("W:") else s for s in (g["a"], g["b"])]
        g = dict(g)
        if None not in sides and (w := played.get(frozenset(sides))) in sides:
            g["winner"] = who[g["id"]] = w
        out.append(g)
    return out


def bracket_probs(field: list[dict], semis: list[list[str]], *, net: dict, tempo: dict, league_tempo: float,
                  sigma: float, sims: int = 20_000, played: dict[frozenset, str] | None = None) -> list[dict]:
    """Each team's P(reaching every round) on the announced bracket, from the shipped model's neutral-site P(win).

    Point ratings, no drift: by Selection Sunday the tournament is days away (docs/phase4-backtest.md does the same).
    """
    from cbb_predictor.bracket.engine import simulate_bracket
    from cbb_predictor.bracket.field import _p

    sim = simulate_bracket(apply_results(bracket_from_field(field, semis), played or {}),
                           lambda a, b, s, d: _p(net, tempo, league_tempo, sigma, a, b), sims, seed=0)
    out = []
    for t in field:
        reach = sim[t["team"]]["reach"]
        out.append({"team": t["team"], "region": t["region"], "seed": int(t["seed"]),
                    **{k: round(reach.get(r, 0.0), 4) for r, k in enumerate(ROUND_KEYS, start=1)},
                    "p_title": round(sim[t["team"]]["champion"], 4)})
    return sorted(out, key=lambda r: -r["p_title"])


def opening_pairs(field: list[dict]) -> list[frozenset]:
    """The opening-round games: every pair of teams sharing a region and seed."""
    lines: dict[tuple, list[str]] = defaultdict(list)
    for t in field:
        lines[(t["region"], int(t["seed"]))].append(t["team"])
    return [frozenset(ts) for ts in lines.values() if len(ts) == 2]


def order64(field: list[dict], semis: list[list[str]], winners: dict[frozenset, str]) -> list[str] | None:
    """The 64 teams in the pool optimiser's order (bracket/pool.py: game j of the round of 64 is teams 2j and 2j+1),
    or None while an opening-round game is undecided. Regions run in semifinal order, so adjacent blocks meet."""
    slot: dict[tuple, str] = {}
    for t in field:
        key = (t["region"], int(t["seed"]))
        pair = next((p for p in opening_pairs(field) if t["team"] in p), None)
        if pair is None:
            slot[key] = t["team"]
        elif pair in winners:
            slot[key] = winners[pair]
        else:
            return None
    return [slot[(r, s)] for pair in semis for r in pair for s in REGION_ORDER]


def pool_picks(order: list[str], *, net: dict, tempo: dict, league_tempo: float, sigma: float,
               public: dict[str, list[float]], sizes: list[int] = (10, 50, 1000), n: int = 4000, m: int = 2000,
               seed: int = 20270314) -> dict[str, dict]:
    """{pool size: the optimised bracket}, as docs/preregistration-pool-optimiser.md backtested it (same N, M, start).

    `public[t][r]` is ESPN's share of entries picking t to win its round-r game. Picks are team names, game order of
    bracket/pool.py (0-31 round of 64 ... 62 final). P(win) is under the model's own outcomes.
    """
    import numpy as np

    from cbb_predictor.bracket.field import _p
    from cbb_predictor.bracket.pool import START, Pool, chalk, optimise, sample_public, simulate

    p = np.array([[0.5 if a == b else _p(net, tempo, league_tempo, sigma, a, b) for b in order] for a in order])
    rng = np.random.default_rng(seed)
    outcomes = simulate(p, n, rng)
    opp = sample_public(np.array([public[t] for t in order]), m, rng)
    win = np.zeros((64, 6))
    for r in range(6):
        win[:, r] = np.bincount(outcomes[:, START[r]:START[r + 1]].ravel(), minlength=64) / n
    c = chalk(win)
    out = {}
    for k in sizes:
        pool = Pool(outcomes, opp, k)
        best, val = optimise(pool, c)
        out[str(k)] = {"picks": [order[i] for i in best], "champion": order[best[62]],
                       "final_four": [order[i] for i in best[56:60]], "p_win": round(val, 4),
                       "chalk_champion": order[c[62]], "p_win_chalk": round(pool.p_win(c), 4),
                       "changes_vs_chalk": int((best != c).sum())}
    return out
