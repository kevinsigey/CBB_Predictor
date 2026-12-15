"""The projected bracket, "if the season ended today": one field, laid out once, picked game by game.

Each conference's best-rated team takes the automatic bid; the best-rated others fill the at-large places. Seeds
follow our ratings, not the committee (bracket/field.py). Games follow the favourite path: a later game shows the
teams the model picks to get there, with the probability for that matchup. Round odds come from simulating the
whole bracket. Regions are named in layout order; layout_2027 pairs region 1 with 4 and 2 with 3 in the semis.
"""
from __future__ import annotations

from cbb_predictor.bracket.engine import simulate_bracket
from cbb_predictor.bracket.field import _p, layout_2027

REGIONS = ["East", "West", "South", "Midwest"]
ROUND_KEYS = {"p_r32": 2, "p_s16": 3, "p_e8": 4, "p_f4": 5, "p_final": 6}
PER_REGION = {1: 8, 2: 4, 3: 2, 4: 1}  # games per region in rounds 1-4, created region by region


def projected_bracket(net: dict, tempo: dict, conf: dict, *, league_tempo: float, sigma: float,
                      sims: int = 20_000, seed: int = 20261215) -> dict:
    teams = [t for t in net if t in conf]
    best: dict[str, str] = {}
    for t in sorted(teams, key=net.get, reverse=True):
        best.setdefault(conf[t], t)
    autos = list(best.values())  # a list, not a set: on rating ties, seeding follows this order
    at_large = [t for t in sorted(teams, key=net.get, reverse=True) if t not in best.values()][: 76 - len(autos)]
    games, seed_of = layout_2027([(t, net[t], t in autos) for t in [*autos, *at_large]])

    def p(a: str, b: str) -> float:
        return _p(net, tempo, league_tempo, sigma, a, b)

    sim = simulate_bracket(games, lambda a, b, _s, _d: p(a, b), n_sims=sims, seed=seed)

    region: dict[str, str | None] = {}
    for g in games:
        r, k = g["round"], int(g["id"].split("-")[1])
        region[g["id"]] = REGIONS[(k - 1) // PER_REGION[r]] if r in PER_REGION else None
    for g in games:  # an opening game belongs to the region of the game its winner plays in
        for side in (g["a"], g["b"]):
            if side.startswith("W:R0-"):
                region[side[2:]] = region[g["id"]]

    pick: dict[str, str] = {}
    out_games = []
    for g in sorted(games, key=lambda g: g["round"]):
        a_from = g["a"][2:] if g["a"].startswith("W:") else None
        b_from = g["b"][2:] if g["b"].startswith("W:") else None
        a = pick[a_from] if a_from else g["a"]
        b = pick[b_from] if b_from else g["b"]
        pa = p(a, b)
        pick[g["id"]] = a if pa >= 0.5 else b
        out_games.append({"id": g["id"], "round": g["round"], "region": region[g["id"]], "a": a, "b": b,
                          "a_from": a_from, "b_from": b_from, "p_a": round(pa, 4), "pick": pick[g["id"]]})

    team_region = {}
    for g in out_games:
        if g["round"] in (0, 1):
            for side, src in (("a", g["a_from"]), ("b", g["b_from"])):
                if not src:
                    team_region[g[side]] = g["region"]
    out_teams = [{"team": t, "seed": seed_of[t], "region": team_region[t], "conf": conf[t], "auto": t in autos,
                  **{k: round(sim[t]["reach"][r], 4) for k, r in ROUND_KEYS.items()},
                  "p_title": round(sim[t]["champion"], 4)} for t in seed_of]
    out_teams.sort(key=lambda r: (REGIONS.index(r["region"]), r["seed"], r["team"]))
    return {"regions": REGIONS, "semis": [[REGIONS[0], REGIONS[3]], [REGIONS[1], REGIONS[2]]],
            "games": out_games, "teams": out_teams}
