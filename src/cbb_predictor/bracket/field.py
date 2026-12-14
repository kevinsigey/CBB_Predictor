"""The projected 2027 field: conference automatic bids and the 76-team layout (docs/preregistration-phase4.md).

Format per NCAA (7 May 2026): 12 opening-round games, with at-large teams on lines 11 (two games) and 12 (four),
automatic qualifiers on lines 15 (two) and 16 (four); 52 teams go straight into the 64-team bracket.
ponytail: seeds follow our rating, not the committee's resume; no geography or conference-separation rules.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

LINE_SIZES = {**{s: 4 for s in range(1, 11)}, 11: 6, 12: 8, 13: 4, 14: 4, 15: 6, 16: 8}
OPENING = {11: 4, 12: 8, 15: 4, 16: 8}  # how many of the line's lowest-rated teams play in the opening round
REGION_ORDER = [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]  # first-round pairs, top to bottom


def _p(net: dict, tempo: dict, league_tempo: float, sigma: float, a: str, b: str) -> float:
    """Neutral-site P(a beats b): the shipped model's margin, poss * (net_a - net_b) / 100, over sigma."""
    poss = league_tempo + tempo.get(a, 0.0) + tempo.get(b, 0.0)
    return float(norm.cdf(poss * (net[a] - net[b]) / 100 / sigma))


def auto_bids(net: dict, tempo: dict, conf: dict, league_tempo: float, sigma: float, rng) -> dict[str, str]:
    """{conference: winner} of a single-elimination tournament among each conference's top 8 by `net`."""
    members: dict[str, list[str]] = {}
    for t in net:
        if t in conf:
            members.setdefault(conf[t], []).append(t)
    bids = {}
    for c, ts in members.items():
        alive = sorted(ts, key=net.get, reverse=True)[:8]
        while len(alive) > 1:  # best vs worst each round; an odd team out gets a bye
            nxt = [alive[len(alive) // 2]] if len(alive) % 2 else []
            for i in range(len(alive) // 2):
                a, b = alive[i], alive[-1 - i]
                nxt.append(a if rng.random() < _p(net, tempo, league_tempo, sigma, a, b) else b)
            alive = sorted(nxt, key=net.get, reverse=True)
        bids[c] = alive[0]
    return bids


def layout_2027(field: list[tuple[str, float, bool]]) -> tuple[list[dict], dict[str, int]]:
    """76 (team, rating, is_automatic) -> (engine games, {team: seed}). Rounds: 0 opening ... 6 final."""
    if len(field) != 76:
        raise ValueError(f"need 76 teams, got {len(field)}")
    autos_low = [t for t, _, _ in sorted((f for f in field if f[2]), key=lambda f: f[1])[:14]]
    rest = [t for t, _, _ in sorted((f for f in field if f[0] not in set(autos_low)), key=lambda f: -f[1])]
    rating = {t: r for t, r, _ in field}
    order = rest + sorted(autos_low, key=lambda t: -rating[t])
    seeds, lines, i = {}, {}, 0
    for line, n in LINE_SIZES.items():
        lines[line] = order[i:i + n]
        seeds.update({t: line for t in lines[line]})
        i += n
    games: list[dict] = []

    def game(rnd: int, a: str, b: str) -> str:
        gid = f"R{rnd}-{len([g for g in games if g['round'] == rnd]) + 1}"
        games.append({"id": gid, "round": rnd, "a": a, "b": b, "site": "neutral", "date": f"2027-R{rnd}", "winner": None})
        return f"W:{gid}"

    slots: dict[int, list[str]] = {}  # line -> its 4 entries, best first
    for line, ts in lines.items():
        k = OPENING.get(line, 0)
        direct, play = ts[: len(ts) - k], ts[len(ts) - k:]
        winners = [game(0, play[j], play[-1 - j]) for j in range(k // 2)]
        slots[line] = direct + winners
    regions = [[None] * 17 for _ in range(4)]
    for line, entries in slots.items():
        order_r = range(4) if line % 2 else range(3, -1, -1)  # S-curve snake
        for r, e in zip(order_r, entries):
            regions[r][line] = e
    champs = []
    for reg in regions:
        alive = [game(1, reg[REGION_ORDER[j]], reg[REGION_ORDER[j + 1]]) for j in range(0, 16, 2)]
        for rnd in (2, 3, 4):
            alive = [game(rnd, alive[j], alive[j + 1]) for j in range(0, len(alive), 2)]
        champs.append(alive[0])
    semis = [game(5, champs[0], champs[3]), game(5, champs[1], champs[2])]
    game(6, *semis)
    return games, seeds
