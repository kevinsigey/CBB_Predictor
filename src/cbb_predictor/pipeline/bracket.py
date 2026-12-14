"""Selection Sunday: write data/bracket/<year>.json from ESPN's announced bracket (docs/selection-sunday.md).

    python -m cbb_predictor.pipeline.bracket 2027 --semis East-West,South-Midwest

The semifinal pairing is not on ESPN's scoreboard until the Final Four is scheduled, so it is typed from the announced
bracket. The field is validated by building the bracket before anything is written; the next snapshot run picks the
file up and publishes `tournament.bracket`.
"""
from __future__ import annotations

import argparse
import json

from cbb_predictor.bracket.live import bracket_from_field
from cbb_predictor.config import DATA
from cbb_predictor.data.tourney import announced_field


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("year", type=int)
    ap.add_argument("--semis", required=True, help="region pairs, e.g. East-West,South-Midwest")
    args = ap.parse_args(argv)
    semis = [pair.split("-") for pair in args.semis.split(",")]
    got = announced_field(args.year)
    field = sorted(got["field"], key=lambda t: (t["region"], t["seed"], t["team"]))
    games = bracket_from_field(field, semis)  # raises on a malformed field: nothing is written
    out = DATA / "bracket" / f"{args.year}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"year": args.year, "semis": semis, "first_tip": got["first_tip"], "field": field}, indent=0))
    print(f"{out}: {len(field)} teams, {sum(g['round'] == 0 for g in games)} opening-round games, first tip {got['first_tip']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
