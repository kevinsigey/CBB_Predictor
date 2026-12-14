"""One-off: record the picks of every cbb.json snapshot already in git history, oldest first, so the track
record starts at the first published snapshot (2026-12-10) and not at the ledger's first run. Grading happens on
the next snapshot run. Run from the repo root: PYTHONPATH=src python scripts/backfill_ledger.py"""
import json
import subprocess

from cbb_predictor.pipeline import ledger
from cbb_predictor.pipeline.snapshot import LEDGER

shas = subprocess.run(["git", "log", "--reverse", "--format=%H", "--", "data/site/cbb.json"],
                      capture_output=True, text=True, check=True).stdout.split()
led = ledger.load(LEDGER)
for sha in shas:
    snap = json.loads(subprocess.run(["git", "show", f"{sha}:data/site/cbb.json"], capture_output=True, text=True, check=True).stdout)
    led = ledger.record(led, snap["games"], made_at=snap["generated_at"])
ledger.save(LEDGER, led)
print(f"{LEDGER}: {len(led)} picks from {len(shas)} snapshots")
