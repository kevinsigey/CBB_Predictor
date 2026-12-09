"""Propose data/teams.json: ESPN's 365 D-I teams with their Torvik name and Kalshi codes. Prints what it can't match.

Passes: (1) Kalshi code == ESPN abbreviation; (2) Torvik name == ESPN location after normalising; (3) the Kalshi
market title ("<name> wins") matched the same way. Whatever is left is resolved by hand in data/teams.json, which is
the reviewed artifact; re-running this script keeps any hand mapping already there.
"""
from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cbb_predictor.data.espn import get_teams  # noqa: E402
from cbb_predictor.data.torvik import load_seasons  # noqa: E402

OUT = ROOT / "data" / "teams.json"


def norm(s: str) -> str:
    s = s.lower().replace("&", "and").replace("saint ", "st ").replace("st.", "st").replace("state", "st")
    return re.sub(r"[^a-z0-9]", "", s)


def kalshi_titles() -> dict[str, str]:
    codes = {}
    for f in sorted((ROOT / "data" / "lines").glob("kalshi_cbb_lines_*.jsonl.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                if r["series"] == "KXNCAAMBGAME":
                    codes[r["ticker"].rsplit("-", 1)[1]] = re.sub(r"\s+wins\b.*$", "", r["title"]).strip()
    return codes


def main() -> int:
    old = json.loads(OUT.read_text()) if OUT.exists() else {"teams": [], "non_d1_kalshi_codes": []}
    old_by_id = {t["espn_id"]: t for t in old["teams"]}
    teams = get_teams()
    by_norm = {}
    for t in teams:
        for k in (t["location"], t["short_name"]):
            by_norm.setdefault(norm(k), t["id"])
    tv = load_seasons([2025, 2026, 2027]).query("d1_both")
    tv_names = sorted(set(tv.home) | set(tv.away))
    rows = {t["id"]: {"espn_id": t["id"], "abbreviation": t["abbreviation"], "location": t["location"],
                      "torvik_name": old_by_id.get(t["id"], {}).get("torvik_name"),
                      "kalshi_codes": list(old_by_id.get(t["id"], {}).get("kalshi_codes", []))} for t in teams}
    taken = {r["torvik_name"] for r in rows.values() if r["torvik_name"]}
    unmatched_tv = []
    for n in tv_names:
        if n in taken:
            continue
        tid = by_norm.get(norm(n))
        if tid and not rows[tid]["torvik_name"]:
            rows[tid]["torvik_name"] = n
        else:
            unmatched_tv.append(n)
    abbr = {t["abbreviation"]: t["id"] for t in teams}
    known = {c for r in rows.values() for c in r["kalshi_codes"]} | set(old["non_d1_kalshi_codes"])
    unmatched_k = []
    for code, title in sorted(kalshi_titles().items()):
        if code in known:
            continue
        tid = abbr.get(code) or by_norm.get(norm(title))
        if tid:
            rows[tid]["kalshi_codes"].append(code)
        else:
            unmatched_k.append((code, title))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out = {**old, "teams": sorted(rows.values(), key=lambda r: r["location"]),
           "non_d1_kalshi_codes": sorted(old["non_d1_kalshi_codes"])}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print("ESPN teams without torvik_name:", [r["location"] for r in rows.values() if not r["torvik_name"]])
    print("Torvik names unmatched:", unmatched_tv)
    print("Kalshi codes unmatched:", unmatched_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
