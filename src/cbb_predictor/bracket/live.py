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


def bracket_probs(field: list[dict], semis: list[list[str]], *, net: dict, tempo: dict, league_tempo: float,
                  sigma: float, sims: int = 20_000) -> list[dict]:
    """Each team's P(reaching every round) on the announced bracket, from the shipped model's neutral-site P(win).

    Point ratings, no drift: by Selection Sunday the tournament is days away (docs/phase4-backtest.md does the same).
    """
    from cbb_predictor.bracket.engine import simulate_bracket
    from cbb_predictor.bracket.field import _p

    sim = simulate_bracket(bracket_from_field(field, semis),
                           lambda a, b, s, d: _p(net, tempo, league_tempo, sigma, a, b), sims, seed=0)
    out = []
    for t in field:
        reach = sim[t["team"]]["reach"]
        out.append({"team": t["team"], "region": t["region"], "seed": int(t["seed"]),
                    **{k: round(reach.get(r, 0.0), 4) for r, k in enumerate(ROUND_KEYS, start=1)},
                    "p_title": round(sim[t["team"]]["champion"], 4)})
    return sorted(out, key=lambda r: -r["p_title"])
