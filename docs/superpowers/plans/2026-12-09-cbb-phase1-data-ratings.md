# CBB Phase 1: Free Data + Ratings Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Load every free historical and live source for men's D-I basketball, map team identities across them, and produce causal opponent-adjusted efficiency ratings that predict margin and total for any game. This is the baseline for Phase 2's eval and Phase 4's bracket.

**Architecture:** Three loaders write cached, normalised frames:
- `data/torvik.py`: results plus Torvik's pregame line, 2008–2027;
- `data/hoopr.py`: ESPN player box parquet, for minutes;
- `data/espn.py`: today's slate.

They share one team table, `data/teams.json`, keyed by ESPN team id. `models/ratings.py` fits points-per-100 offence/defence/tempo by weighted ridge toward a preseason prior (`features/priors.py`, regressed by returning minutes). `pipeline/backtest.py` walks a season date by date with strictly-earlier data and writes raw predictions.

**Tech Stack:** Python 3.11, pandas, numpy, scipy (sparse lsqr), pyarrow, requests, pytest. Run everything with `uv run --python 3.11`.

**Spec:** `Sports_Predictor/docs/superpowers/specs/2026-12-09-college-basketball-scope.md` (PR kevinsigey/Sports_Predictor#86). Read §1–3, "Kevin's decisions", and the Preregistration section.

## Global Constraints

- Free sources only. No KenPom, no paid odds. Never script past a bot wall or CAPTCHA (Torvik's `getadvstats.php` shows one; don't use it).
- **Season label = spring year:** the 2026-27 season is `2027` (Torvik's file naming).
- **No lookahead:** a prediction for a game on date `d` uses only games with date `< d` in the same season, plus the prior built from season `s−1`.
- Torvik's columns 9–11, 15–17 and the line in column 4 are computed from **end-of-season ratings** (hindsight). Never read them. The only Torvik prediction we use is the pregame list in column 54, and only as a benchmark, never as a feature.
- Raw model output is stored as-is. There is no correction layer in this phase.
- Phase 1 ships no model and gates nothing. The ship rule and preregistration belong to Phase 2.
- Cache under `data/cache/` (gitignored). Network fetches are throttled to ≥1 s apart per host.
- Public data only. No personal data leaves the machine.

## Review Focus

1. **Torvik returns an HTML bot-check page instead of CSV.** The loader raises `TorvikBlocked` and leaves the cache untouched. It never parses HTML as zero games. (Test in Task 1.)
2. **Unplayed future games in the current-season file** (empty scores). They are kept as `played=False`, are never used to fit, and are predictable. (Task 1.)
3. **Non-D-I opponents** (`col6 == "99"`, names like "Blue Mountain (MS)"). They are excluded from the rating fit, kept in the frame with `d1_both=False`, and never fail the alias check. (Tasks 1 and 4.)
4. **A team with zero games before date `d`** (season openers, new D-I programs). The prediction falls back to the prior, or to the league mean if there is no prior. It never produces NaN. (Task 5.)
5. **Neutral-site games:** home court is 0 for both sides. The neutral flag comes from Torvik `col7 == "1"` and ESPN `neutralSite`. (Tasks 1 and 5.)

---

### Task 1: Torvik season loader

**Files:**
- Create: `src/cbb_predictor/data/torvik.py`
- Test: `tests/test_torvik.py`, `tests/fixtures/torvik_sample.csv` (copy 6 real rows from `2025_super_sked.csv`: a home game, a neutral `vs.` game, a non-D-I `99` game, plus an unplayed row from `2027_super_sked.csv`. Add one HTML file `tests/fixtures/torvik_blocked.html` starting `<!DOCTYPE html>` with title "Human Verification".)
- Modify: `pyproject.toml`: add `pandas`, `numpy`, `scipy`, `pyarrow` to dependencies.

**Interfaces:**
- Produces:
  - `fetch_season(year: int, cache_dir: Path = CACHE / "torvik", max_age_hours: float = 20) -> Path`. Downloads `https://barttorvik.com/{year}_super_sked.csv`. Past seasons are cached forever; the current season is refreshed after `max_age_hours`.
  - `parse_season(path: Path, year: int) -> pd.DataFrame`, with columns:
    - `season:int, game_id:str (col0), date:datetime64 (col1, %m/%d/%y)`
    - `away:str (col8), home:str (col14)`: Torvik names. For neutral games, team1 is listed first; keep it in `away`.
    - `neutral:bool (col7=="1"), d1_both:bool (col6!="99")`
    - `poss:float (col25), away_pts:float (col27), home_pts:float (col28), played:bool` (both scores present)
    - `tv_away_pts:float, tv_home_pts:float`, from col54's list items 3 and 4, parsed with `ast.literal_eval`
  - `load_seasons(years: Iterable[int]) -> pd.DataFrame`, the concatenation.
  - `class TorvikBlocked(RuntimeError)`.

- [ ] **Step 1: Write failing tests**
```python
def test_parse_maps_columns():
    df = parse_season(FIX, 2025)
    # home row from fixture: South Florida at Utah St., 12/14/24
    r = df[df.game_id == "South FloridaUtah St.12-14"].iloc[0]
    assert (r.away, r.home, r.away_pts, r.home_pts) == ("South Florida", "Utah St.", 67.0, 88.0)
    assert r.poss == 71.05 and not r.neutral and r.d1_both and r.played
    assert round(r.tv_home_pts - r.tv_away_pts, 1) == 13.0   # pregame line, NOT col4's -19.7
def test_neutral_flag(): assert parse_season(FIX, 2025).query("game_id=='Ohio St.Texas11-4'").neutral.item()
def test_non_d1_kept_but_flagged(): assert not parse_season(FIX, 2025).query("away=='Blue Mountain (MS)'").d1_both.item()
def test_unplayed_row(): r = parse_season(FIX, 2027).query("not played"); assert len(r) == 1 and r.home_pts.isna().all()
def test_html_raises_and_cache_untouched(tmp_path, monkeypatch):  # stub requests to return the blocked fixture
    with pytest.raises(TorvikBlocked): fetch_season(2025, tmp_path)
    assert not any(tmp_path.iterdir())
```
- [ ] **Step 2:** `uv run --python 3.11 --with pytest pytest tests/test_torvik.py -q`. Expected: FAIL (ImportError).
- [ ] **Step 3:** Implement. Write to a temp file and rename only after the content passes `not text.lstrip().startswith("<")`.
- [ ] **Step 4:** Rerun. Expected: 5 passed.
- [ ] **Step 5:** Live check: `uv run ... python -c "from cbb_predictor.data.torvik import *; df=load_seasons(range(2008,2028)); print(df.groupby('season').size())"`. Expected: every season 2008–2027 has >4,000 rows; 2021 has fewer (COVID).
- [ ] **Step 6:** Commit `feat(data): Torvik season loader with bot-wall guard`.

### Task 2: hoopR player box + returning minutes

**Files:**
- Create: `src/cbb_predictor/data/hoopr.py`, `src/cbb_predictor/features/returning.py`
- Test: `tests/test_returning.py`

**Interfaces:**
- Produces:
  - `fetch_player_box(year: int) -> pd.DataFrame`. Source: `https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_mens_college_basketball_player_boxscores/player_box_{year}.parquet`, cached. Returns columns `season, game_id, game_date, athlete_id, team_id (str), minutes (float, NaN→0), did_not_play`.
  - `returning_minutes(prev: pd.DataFrame, cur: pd.DataFrame) -> pd.Series`. It is indexed by `team_id` and holds the share in [0, 1] of the team's season `s−1` minutes played by athletes who appear for **the same team_id** in season `s`.
  - Known approximation, kept: "appears in season s" uses the whole season's box scores. That stands in for the preseason roster, which is public before tip-off. It is not result leakage.

- [ ] **Step 1: Failing tests**
```python
def test_returning_share():
    prev = box([("T1","a",30),("T1","b",10),("T2","c",40)]); cur = box([("T1","a",5),("T2","d",20)])
    s = returning_minutes(prev, cur); assert s["T1"] == 0.75 and s["T2"] == 0.0
def test_transfer_does_not_count_for_new_team():
    prev = box([("T1","a",30)]); cur = box([("T2","a",30)]); assert returning_minutes(prev, cur).get("T2", 0.0) == 0.0
def test_new_program_absent_from_prev_is_nan(): assert np.isnan(returning_minutes(box([("T1","a",1)]), box([("T9","z",1)]))["T9"])
```
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. `box(...)` is a test helper building the frame.
- [ ] **Step 4:** Run. Expected: 3 passed. Live: `fetch_player_box(2025)` has >200k rows. The median share for 2026 vs 2025 should land in roughly 0.3–0.6; print it.
- [ ] **Step 5:** Commit `feat(data): hoopR player box and returning-minutes share`.

### Task 3: ESPN live slate

**Files:**
- Create: `src/cbb_predictor/data/espn.py`. Port `NBA_Predictor/src/nba_predictor/data/espn.py`'s `_fetch_json`, `_throttle` and cache helpers. Base `https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball`.
- Test: `tests/test_espn.py` with a recorded scoreboard fixture (`curl "<base>/scoreboard?dates=20261205&groups=50&limit=400"`, trimmed to 3 events, one with `neutralSite: true`).

**Interfaces:**
- Produces:
  - `get_scoreboard(date: str) -> list[dict]`, where `date` is `YYYYMMDD` and the query always carries `groups=50&limit=400`. Each dict has `espn_game_id, tipoff (UTC ISO), home_id, away_id (ESPN team ids as str), neutral: bool, conference_game: bool, status ('pre'|'in'|'post'), home_pts, away_pts (None until post)`.
  - `get_teams() -> list[dict]`, from `<base>/teams?groups=50&limit=500`: `id, abbreviation, location, short_name`. Expect 365.

- [ ] **Step 1:** Failing tests: the fixture parses to 3 dicts; the neutral one has `neutral=True`; a `pre` game has `home_pts is None`; `get_teams` on its fixture returns ids as strings.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: pass. Live: `len(get_scoreboard("20261205")) == 121` (checked on 2026-12-09).
- [ ] **Step 5:** Commit `feat(data): ESPN D-I scoreboard and team list`.

### Task 4: Team alias table

**Files:**
- Create: `src/cbb_predictor/data/teams.py`, `data/teams.json` (committed), `scripts/seed_teams.py`
- Test: `tests/test_teams.py`

**Interfaces:**
- Consumes: `get_teams()` (Task 3), `load_seasons` (Task 1), `fetch_player_box` (Task 2), and the collector snapshots in `data/lines/`.
- Produces:
  - `data/teams.json`: a list of `{espn_id, abbreviation, location, torvik_name, kalshi_codes: [str]}` for the 365 D-I teams, plus a top-level `non_d1_kalshi_codes: [str]`.
  - `teams.py`:
    - `by_torvik(name) -> str | None`
    - `by_kalshi(code) -> str | None`
    - `by_espn(id) -> dict`
    - all keyed to `espn_id`.

- [ ] **Step 1:** Write `scripts/seed_teams.py`, which proposes the table in three passes:
  1. Kalshi code = ESPN abbreviation (299 of 422 codes matched on 2026-12-09).
  2. Torvik name = ESPN `location` after normalising `St.`↔`State` and punctuation.
  3. Exact `team_location` from hoopR box for anything left.

  It prints every unmatched name. **Resolve the unmatched names by hand** in `teams.json`; that file is the reviewed artifact.
- [ ] **Step 2: Failing tests**
```python
def test_every_d1_torvik_team_maps():
    df = load_seasons([2025, 2026, 2027]).query("d1_both")
    missing = set(df.home) | set(df.away); missing = {n for n in missing if by_torvik(n) is None}
    assert not missing, sorted(missing)
def test_every_kalshi_game_code_is_mapped_or_known_non_d1():   # reads data/lines/*.jsonl.gz
    assert not unmapped_kalshi_codes(), sorted(unmapped_kalshi_codes())
def test_no_code_maps_to_two_teams(): ...  # kalshi_codes and torvik_name unique across rows
def test_365_teams(): assert len(load_table()["teams"]) == 365
```
- [ ] **Step 3:** Run. Expected: FAIL until the hand mapping is done; iterate on `teams.json` until all pass.
- [ ] **Step 4:** Commit `feat(data): reviewed ESPN/Torvik/Kalshi team table`.

### Task 5: Adjusted-efficiency ratings

**Files:**
- Create: `src/cbb_predictor/models/ratings.py`
- Test: `tests/test_ratings.py`

**Interfaces:**
- Consumes: the game frame from Task 1, with `home/away` mapped to `espn_id` via Task 4.
- Produces:
  - `@dataclass Params: half_life_days: float = 45.0; alpha: float = 10.0; prior_weight_games: float = 5.0`. These are the Phase 1 defaults; Phase 2 tunes them under preregistration.
  - `@dataclass Ratings: off: dict[str,float]; dfn: dict[str,float]; tempo: dict[str,float]; league_eff: float; league_tempo: float; hca: float; asof: date`. `off`/`dfn` are points per 100 possessions **relative to league**. `dfn` is points allowed, so higher is worse.
  - `fit_ratings(games: pd.DataFrame, asof: date, prior: Ratings | None, params: Params = Params()) -> Ratings`. Uses only rows with `played & d1_both & date < asof`.
  - `predict(r: Ratings, home: str, away: str, neutral: bool) -> tuple[float, float]` returns `(margin_home, total)`. Unknown team → its relative rating is 0.

- [ ] **Step 1: Failing tests**
```python
def test_recovers_planted_ratings():   # 40 synthetic teams, round-robin x2, true off/def/hca=3.0 per 100, noise sd 8
    r = fit_ratings(synth, date(2027,3,1), None); assert abs(r.hca - 3.0) < 0.6
    assert np.corrcoef(true_off, [r.off[t] for t in teams])[0,1] > 0.95
def test_no_lookahead(): r1 = fit_ratings(g, d, None); r2 = fit_ratings(pd.concat([g, future_games_on_or_after_d]), d, None); assert r1 == r2
def test_neutral_has_no_home_edge(): equal teams -> predict(..., neutral=True)[0] == pytest.approx(0, abs=1e-9)
def test_unknown_team_falls_back(): m, t = predict(r, "NEW", "NEW2", False); assert np.isfinite(m) and np.isfinite(t)
def test_prior_dominates_with_no_games(): fit_ratings(empty, d, prior).off == prior.off
```
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3: Implement the fit as below.** This is the algorithm the tests don't fully pin.
  - **Rows:** two per game (each side's offence). Target `y = 100·pts/poss − league_eff`, where `league_eff` is the weighted mean.
  - **Design:** `+1` at `off[team]`, `+1` at `dfn[opp]`, and an `hca` column that is `+1` if `team` is home, `−1` if away, `0` if neutral.
  - **Weights:** `w = 0.5 ** ((asof − date).days / half_life_days)`.
  - **Pull toward the prior:** subtract the prior from the target (`y − prior.off[team] − prior.dfn[opp]`) and penalise only the team columns, with `alpha` acting as pseudo-games. Then add the prior back. `hca` and the league mean are unpenalised.
  - **Solve:** `scipy.sparse.linalg.lsqr` on the system augmented with `sqrt(alpha)·I` rows for team columns.
  - **Tempo:** same method on `poss − league_tempo`, with design `+1 tempo[team] +1 tempo[opp]`, one row per game, no hca.
  - **Predict:**
    - `poss = league_tempo + tempo[h] + tempo[a]`
    - `h_pts = poss·(league_eff + off[h] + dfn[a] + hca·home)/100`
    - `a_pts = poss·(league_eff + off[a] + dfn[h] − hca·home)/100`
    - `home = 0 if neutral else 1`
    - Return `(h_pts − a_pts, h_pts + a_pts)`.
- [ ] **Step 4:** Run. Expected: 5 passed.
- [ ] **Step 5:** Commit `feat(model): opponent-adjusted efficiency and tempo ratings`.

### Task 6: Preseason prior

**Files:**
- Create: `src/cbb_predictor/features/priors.py` (CFB's `preseason_prior` shape, basketball inputs)
- Test: `tests/test_priors.py`

**Interfaces:**
- Consumes: `Ratings` (Task 5), `returning_minutes` (Task 2).
- Produces: `preseason_prior(final_prev: Ratings, returning: pd.Series, base_regress: float = 0.4, min_regress: float = 0.2, max_regress: float = 0.8) -> Ratings`.
  - Per team: `regress = clip(base_regress + (0.5 − returning)·0.6, min_regress, max_regress)`. So 50% returning gives 0.4, matching CFB's default; 0% gives 0.7; 100% gives 0.2.
  - `off = (1 − regress)·final.off`, same for `dfn` and `tempo`.
  - A NaN returning share uses `base_regress`. A team absent from `final_prev` gets 0.

- [ ] **Step 1:** Failing tests: 50% returning gives `off == 0.6·final.off`; full returning keeps more of the rating than none does; a NaN share uses 0.4; a missing team is 0.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: pass.
- [ ] **Step 5:** Commit `feat(features): returning-minutes preseason prior`.

### Task 7: Daily walk-forward predictions + range check

**Files:**
- Create: `src/cbb_predictor/pipeline/backtest.py`, `scripts/range_check.py`
- Test: `tests/test_backtest.py`

**Interfaces:**
- Consumes: Tasks 1, 2, 4, 5, 6.
- Produces:
  - `walk_season(season: int, games: pd.DataFrame, prior: Ratings | None, params: Params = Params()) -> pd.DataFrame`. For each distinct game date `d`, it fits on `< d` and predicts every `d1_both` game on `d`.
  - Output rows: `season, date, game_id, home, away, neutral, pred_margin, pred_total, tv_margin (tv_home_pts − tv_away_pts), tv_total, actual_margin, actual_total` (NaN if unplayed).
  - It writes raw output to `data/predictions/raw_{season}.parquet`. There is no corrected file in Phase 1.
  - `final_ratings(season, games, prior) -> Ratings`, which is `fit_ratings` as of the day after the last game. It feeds the next season's prior.

- [ ] **Step 1:** Failing tests on a 3-date synthetic season:
  - A game on date 2 is predicted without its own result (perturb its score and the prediction is unchanged).
  - Unplayed games get predictions with NaN actuals.
  - The output file exists with exactly the columns above.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: pass.
- [ ] **Step 5: Range check (not a gate).** Run `scripts/range_check.py` for 2025 and 2026 (2024's final ratings + returning minutes → 2025 prior, and so on). It prints, per season, MAE of our margin and of Torvik's pregame margin against actual, for all games and for games where both teams are in our top 100 at prediction time.
  - **Expected:** ours is within ~1.5 points of Torvik's.
  - **If it's worse:** suspect bugs first (aliasing, sign of `dfn`, hca); do not tune.
  - **Also:** if Torvik's margin MAE is below ~6, column 54 is post-game. Stop and tell Kevin, because the benchmark would be hindsight.
- [ ] **Step 6:** Commit `feat(pipeline): causal daily walk-forward predictions with Torvik range check`. Paste the range-check table into the commit body and into `docs/phase1-range-check.md`.

---

**Deferred to their phases:**
- Elo floor, gradient boosting, sigma fit, ship gate, and preregistration (Phase 2).
- CollegeBasketballData: needs a free key, and that account is Kevin's to create. It feeds transfers in Phase 2.
- The Odds API current lines (Phase 5).
- The CBB tab (Phase 3).
- The bracket and pool optimiser (Phase 4).
