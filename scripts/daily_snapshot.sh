#!/usr/bin/env bash
# Refit and publish data/site/cbb.json from the main CBB_Predictor checkout on the Mac (Torvik blocks GitHub runners).
# Installed as a launchd job (scripts/launchd/com.kevinsigey.cbb-snapshot.plist), twice daily.
set -euo pipefail
REPO="${CBB_REPO:-$HOME/cbb-snapshot}"  # not under ~/Documents: macOS blocks launchd jobs there
cd "$REPO"
git pull -q --rebase origin main
PYTHONPATH=src uv run -q --python 3.11 python -m cbb_predictor.pipeline.snapshot
git add data/site/cbb.json data/site/cbb_ledger.json $(ls -d data/bracket 2>/dev/null)  # announced bracket, locked pool picks
git diff --cached --quiet && exit 0
git commit -q -m "snapshot: $(date -u +%Y-%m-%dT%H:%MZ)"
git pull -q --rebase origin main   # the Kalshi collector also commits to main
git push -q origin main
