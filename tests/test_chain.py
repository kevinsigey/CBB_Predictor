import pandas as pd

from cbb_predictor.pipeline.chain import run_chain


def two_seasons():
    rows = []
    for season, d0 in ((2026, "2025-11-03"), (2027, "2026-11-03")):
        for k, (h, a) in enumerate([("A", "B"), ("C", "D"), ("A", "C"), ("B", "D"), ("A", "D"), ("B", "C")]):
            rows.append({"season": season, "game_id": f"{season}-{k}", "date": pd.Timestamp(d0) + pd.Timedelta(days=2 * (k // 2)),
                         "home": h, "away": a, "neutral": False, "d1_both": True, "played": True, "poss": 70.0,
                         "home_pts": 90.0 if h == "A" else 70.0, "away_pts": 70.0,
                         "tv_home_pts": 75.0, "tv_away_pts": 70.0})
    return pd.DataFrame(rows)


def test_chain_scores_every_season_and_carries_the_prior(tmp_path):
    seen = []
    out = run_chain(two_seasons(), 2026, 2027, returning_fn=lambda s: seen.append(s) or pd.Series(dtype=float),
                    out_dir=tmp_path)
    assert set(out.season) == {2026, 2027}
    assert seen == [2027]                      # returning minutes asked for each season that gets a prior
    day1 = out[(out.season == 2027) & (out.home == "A")].sort_values("date").iloc[0]
    assert day1.pred_margin > 0                # A was strong last season; the prior says so on opening day
    assert (tmp_path / "raw_2027.parquet").exists()


def test_chain_defaults_are_the_shipped_phase2_model():
    import inspect

    from cbb_predictor.models.ratings import SHIPPED, Params
    sig = inspect.signature(run_chain).parameters
    assert SHIPPED == Params(half_life_days=90.0, alpha=5.0, hca_alpha=300.0)  # docs/phase2-eval.md: A-tuned ships
    assert sig["params"].default == SHIPPED and sig["base_regress"].default == 0.3
