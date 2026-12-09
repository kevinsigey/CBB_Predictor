import numpy as np
import pandas as pd

from cbb_predictor.features.returning import returning_minutes


def box(rows):
    return pd.DataFrame(rows, columns=["team_id", "athlete_id", "minutes"])


def test_returning_share():
    prev = box([("T1", "a", 30), ("T1", "b", 10), ("T2", "c", 40)])
    cur = box([("T1", "a", 5), ("T2", "d", 20)])
    s = returning_minutes(prev, cur)
    assert s["T1"] == 0.75 and s["T2"] == 0.0


def test_transfer_does_not_count_for_new_team():
    prev = box([("T1", "a", 30), ("T2", "b", 30)])
    cur = box([("T2", "a", 30)])
    assert returning_minutes(prev, cur)["T2"] == 0.0


def test_new_program_absent_from_prev_is_nan():
    assert np.isnan(returning_minutes(box([("T1", "a", 1)]), box([("T9", "z", 1)]))["T9"])


def test_player_box_ids_match_across_int_and_float_seasons(tmp_path):
    from cbb_predictor.data.hoopr import fetch_player_box
    base = {"season": 2024, "game_id": 1, "game_date": pd.Timestamp("2023-11-06"), "team_id": 150, "minutes": "30",
            "did_not_play": False}
    pd.DataFrame([{**base, "athlete_id": 4897438.0}, {**base, "athlete_id": np.nan}]).to_parquet(tmp_path / "player_box_2024.parquet")
    pd.DataFrame([{**base, "season": 2025, "athlete_id": np.int32(4897438)}]).to_parquet(tmp_path / "player_box_2025.parquet")
    a, b = fetch_player_box(2024, tmp_path), fetch_player_box(2025, tmp_path)
    assert list(a.athlete_id) == ["4897438"] and list(b.athlete_id) == ["4897438"]   # NaN id dropped, not "nan"
    assert returning_minutes(a, b)["150"] == 1.0


def test_early_roster_uses_only_the_first_weeks():
    from cbb_predictor.features.returning import early_roster
    cur = pd.DataFrame({"team_id": ["T1", "T1"], "athlete_id": ["a", "b"], "minutes": [10, 10],
                        "game_date": pd.to_datetime(["2026-11-03", "2027-01-20"])})
    assert list(early_roster(cur).athlete_id) == ["a"]
