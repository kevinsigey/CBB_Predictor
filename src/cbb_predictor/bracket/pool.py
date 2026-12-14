"""Bracket pool optimiser (docs/preregistration-pool-optimiser.md).

A bracket is 63 picks, one team index per game. Games are numbered round by round: 0-31 the round of 64 (game j is
teams 2j and 2j+1 of the 64-team order), 32-47 the round of 32, ..., 62 the final. Game g of round r takes the
winners of games 2j and 2j+1 of round r-1.
"""
from __future__ import annotations

import numpy as np

POINTS = np.array([10] * 32 + [20] * 16 + [40] * 8 + [80] * 4 + [160] * 2 + [320], dtype=np.int64)
START = [0, 32, 48, 56, 60, 62, 63]  # first game index of each round, then the end


def round_of(g: int) -> int:
    return next(r for r in range(6) if START[r] <= g < START[r + 1])


def leaves(g: int) -> range:
    """Team indices (64-order) that can reach game g."""
    r = round_of(g)
    j = g - START[r]
    w = 2 ** (r + 1)
    return range(j * w, (j + 1) * w)


def path(team: int, g: int) -> list[int]:
    """Games team plays on its way up to and including g."""
    return [START[r] + team // 2 ** (r + 1) for r in range(round_of(g) + 1)]


def order64(rows: list[dict]) -> list[str]:
    """The 64 teams in bracket order from tournament rows ({id, date, teams, winner}), opening-round games resolved."""
    rows = sorted(rows, key=lambda r: (r["date"], r["id"]))
    played: dict[str, list[dict]] = {}
    for r in rows:
        for name, _ in r["teams"]:
            played.setdefault(name, []).append(r)
    final = rows[-1]

    def entrant(team: str, before: dict) -> str | dict:
        earlier = [r for r in played[team] if (r["date"], r["id"]) < (before["date"], before["id"])]
        return earlier[-1] if earlier else team

    def expand(game: dict, depth: int) -> list[str]:
        if depth == 6:  # a round-of-64 game: its sides are the entrants, opening-round losers already gone
            return [t for t, _ in game["teams"]]
        out = []
        for t, _ in game["teams"]:
            e = entrant(t, game)
            if isinstance(e, str):
                raise ValueError(f"{t} reaches round {7 - depth} without an earlier game")
            out += expand(e, depth + 1)
        return out

    order = expand(final, 1)
    if len(order) != 64 or len(set(order)) != 64:
        raise ValueError(f"bracket order has {len(set(order))} teams")
    return order


def simulate(p: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """(n, 63) winners from a 64x64 matrix p[a, b] = P(a beats b)."""
    alive = np.tile(np.arange(64), (n, 1))
    out = np.empty((n, 63), dtype=np.int64)
    for r in range(6):
        a, b = alive[:, 0::2], alive[:, 1::2]
        win = np.where(rng.random(a.shape) < p[a, b], a, b)
        out[:, START[r]:START[r + 1]] = win
        alive = win
    return out


def sample_public(s: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    """(m, 63) opponent brackets; s[t, r] is the public share picking team t to win its round-r game."""
    alive = np.tile(np.arange(64), (m, 1))
    out = np.empty((m, 63), dtype=np.int64)
    for r in range(6):
        a, b = alive[:, 0::2], alive[:, 1::2]
        sa, sb = s[a, r], s[b, r]
        pa = np.where(sa + sb > 0, sa / np.maximum(sa + sb, 1e-12), 0.5)
        win = np.where(rng.random(a.shape) < pa, a, b)
        out[:, START[r]:START[r + 1]] = win
        alive = win
    return out


def scores(brackets: np.ndarray, outcomes: np.ndarray, chunk: int = 40) -> np.ndarray:
    """(n_outcomes, n_brackets) points."""
    res = np.empty((len(outcomes), len(brackets)), dtype=np.int64)
    for i in range(0, len(outcomes), chunk):
        o = outcomes[i:i + chunk]
        res[i:i + chunk] = ((o[:, None, :] == brackets[None, :, :]) * POINTS).sum(-1)
    return res


class Pool:
    """P(win) of a bracket against K-1 public opponents, over fixed model outcomes and fixed opponent draws."""

    def __init__(self, outcomes: np.ndarray, opponents: np.ndarray, k: int):
        self.outcomes, self.k = outcomes, k
        opp = scores(opponents, outcomes) // 10
        self.cum = np.zeros((len(outcomes), int(POINTS.sum()) // 10 + 2))  # cum[t, s] = F_t(< s)
        for t in range(len(outcomes)):
            c = np.bincount(opp[t], minlength=self.cum.shape[1] - 1) / opp.shape[1]
            self.cum[t, 1:] = np.cumsum(c)

    def p_win_each(self, bracket: np.ndarray) -> np.ndarray:
        s = ((self.outcomes == bracket) * POINTS).sum(-1) // 10
        rows = np.arange(len(s))
        below, upto = self.cum[rows, s], self.cum[rows, s + 1]
        return (below + 0.5 * (upto - below)) ** (self.k - 1)

    def p_win(self, bracket: np.ndarray) -> float:
        return float(self.p_win_each(bracket).mean())


def set_pick(bracket: np.ndarray, team: int, g: int) -> np.ndarray:
    """Pick `team` to win game g (and every game below it on its path). Games above g that the old pick won go to
    `team` instead, so the bracket stays consistent."""
    b = bracket.copy()
    old = b[g]
    if old >= 0:
        above = [x for x in path(int(old), 62) if x > g and b[x] == old]
        b[above] = team
    b[path(team, g)] = team
    return b


def chalk(win_prob: np.ndarray) -> np.ndarray:
    """Top-down: each game's pick is the team with the highest chance of winning it, among teams consistent with the
    picks above. win_prob[t, r] = P(team t wins its round-r game)."""
    b = np.full(63, -1, dtype=np.int64)
    for g in range(62, -1, -1):
        if b[g] >= 0:
            continue
        r = round_of(g)
        cands = list(leaves(g))
        t = max(cands, key=lambda x: win_prob[x, r])
        b[path(t, g)] = t
    return b


def optimise(pool: Pool, start: np.ndarray, sweeps: int = 3) -> tuple[np.ndarray, float]:
    best, val = start.copy(), pool.p_win(start)
    for _ in range(sweeps):
        changed = False
        for g in range(62, -1, -1):
            for t in leaves(g):
                if best[g] == t:
                    continue
                cand = set_pick(best, t, g)
                v = pool.p_win(cand)
                if v > val:
                    best, val, changed = cand, v, True
        if not changed:
            break
    return best, val


def valid(bracket: np.ndarray) -> bool:
    """Every pick won the game below it on its path."""
    for g in range(32, 63):
        r = round_of(g)
        j = g - START[r]
        kids = (START[r - 1] + 2 * j, START[r - 1] + 2 * j + 1)
        if bracket[g] not in (bracket[kids[0]], bracket[kids[1]]):
            return False
    return all(bracket[j] in (2 * j, 2 * j + 1) for j in range(32))
