# CBB_Predictor

Men's college basketball (NCAA D-I) predictor. Scope and plan: [Sports_Predictor docs/superpowers/specs/2026-12-09-college-basketball-scope.md](https://github.com/kevinsigey/Sports_Predictor/blob/docs/cbb-scope/docs/superpowers/specs/2026-12-09-college-basketball-scope.md).

**Live now:** the Kalshi line collector (`src/cbb_predictor/data/kalshi_lines.py`), run twice a day by
`.github/workflows/collect-kalshi-lines.yml`. It snapshots open game / spread / total markets and the March Madness
futures (make tournament, seed, reach round, champion), plus recently settled markets, into
`data/lines/kalshi_cbb_lines_YYYY-MM-DD.jsonl.gz`. Public data, no key.

Backfill: `python src/cbb_predictor/data/kalshi_lines.py --settled-days 60`

Tests: `PYTHONPATH=src python -m pytest -q tests`
