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
