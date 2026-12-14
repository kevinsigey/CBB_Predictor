import pandas as pd

from cbb_predictor.pipeline.ledger import grade, record, results_block


def game(date="2026-12-10", home="Duke", away="UCLA", p=0.7, margin=6.0, kalshi=None, tip="2026-12-11T00:00:00Z"):
    return {"date": date, "home": home, "away": away, "tip_off": tip, "home_win_prob": p, "pred_margin": margin,
            "pred_total": 140.0, "kalshi_home_prob": kalshi}


def played(rows):
    return pd.DataFrame([{"date": pd.Timestamp(d), "home": h, "away": a, "played": hp is not None,
                          "home_pts": hp, "away_pts": ap} for d, h, a, hp, ap in rows])


def test_the_first_recorded_pick_is_kept_and_reruns_never_replace_it():
    led = record({}, [game(p=0.7)], made_at="2026-12-10T15:00:00Z")
    led = record(led, [game(p=0.4)], made_at="2026-12-10T20:00:00Z")
    (pick,) = led.values()
    assert pick["home_win_prob"] == 0.7 and pick["made_at"] == "2026-12-10T15:00:00Z"


def test_grade_fills_final_scores_once_played():
    led = record({}, [game(), game(home="Kansas", away="Iowa")], made_at="2026-12-10T15:00:00Z")
    led = grade(led, played([("2026-12-10", "Duke", "UCLA", 80.0, 70.0), ("2026-12-10", "Kansas", "Iowa", None, None)]))
    assert led["2026-12-10:Duke:UCLA"]["home_pts"] == 80 and led["2026-12-10:Duke:UCLA"]["away_pts"] == 70
    assert "home_pts" not in led["2026-12-10:Kansas:Iowa"]


def test_results_count_every_pick_and_mark_the_pre_tip_subset():
    led = record({}, [game(p=0.7, kalshi=0.6)], made_at="2026-12-10T15:00:00Z")           # pre-tip, right
    led = record(led, [game(home="A", away="B", p=0.3, margin=-3.0)], made_at="2026-12-11T01:00:00Z")  # after tip, right
    led = record(led, [game(home="C", away="D", p=0.8, tip=None)], made_at="2026-12-10T15:00:00Z")    # no tip time, wrong
    led = grade(led, played([("2026-12-10", "Duke", "UCLA", 80.0, 70.0), ("2026-12-10", "A", "B", 60.0, 70.0),
                             ("2026-12-10", "C", "D", 50.0, 70.0)]))
    out = results_block(led)
    assert out["counted"] == {"correct": 2, "n": 3}
    assert out["pre_tip"] == {"correct": 1, "n": 1}  # no tip time proves nothing, so C-D is not pre-tip
    assert out["margin_mae"] == round((4 + 7 + abs(6 - -20)) / 3, 2)
    assert out["vs_market"] == {"n": 1, "model_brier": round(0.3 ** 2, 4), "market_brier": round(0.4 ** 2, 4)}
    first = out["picks"][0]
    assert first["pick"] == "Duke" and first["hit"] is True and first["pre_tip"] is True
    assert first["tip_off"] == "2026-12-11T00:00:00Z"


def test_picks_are_newest_first_and_capped():
    led = {}
    for i in range(1, 6):
        led = record(led, [game(date=f"2026-12-0{i}", tip=None)], made_at="2026-12-01T00:00:00Z")
    led = grade(led, played([(f"2026-12-0{i}", "Duke", "UCLA", 80.0, 70.0) for i in range(1, 6)]))
    out = results_block(led, keep=3)
    assert [p["date"] for p in out["picks"]] == ["2026-12-05", "2026-12-04", "2026-12-03"]
    assert out["counted"]["n"] == 5


def test_no_graded_picks_gives_empty_tallies():
    out = results_block(record({}, [game()], made_at="2026-12-10T15:00:00Z"))
    assert out["counted"] == {"correct": 0, "n": 0} and out["picks"] == [] and out["margin_mae"] is None


def test_a_pick_made_before_the_game_date_in_eastern_time_is_pre_tip_without_a_tip_time():
    led = record({}, [game(date="2026-12-11", tip=None)], made_at="2026-12-11T04:59:00Z")  # 23:59 ET on the 10th
    led = record(led, [game(date="2026-12-11", home="A", away="B", tip=None)], made_at="2026-12-11T05:00:00Z")  # midnight ET
    led = grade(led, played([("2026-12-11", "Duke", "UCLA", 80.0, 70.0), ("2026-12-11", "A", "B", 80.0, 70.0)]))
    assert results_block(led)["pre_tip"]["n"] == 1


def test_a_failed_snapshot_write_leaves_the_ledger_as_it_was(tmp_path):
    import pytest
    from cbb_predictor.pipeline.snapshot import publish
    led_path = tmp_path / "cbb_ledger.json"
    led_path.write_text('{"old": 1}')
    out = tmp_path / "cbb.json"
    out.with_suffix(".tmp").mkdir()  # the snapshot temp file cannot be written
    with pytest.raises(OSError):
        publish({"games": [], "rankings": []}, {"new": 2}, out=out, ledger_path=led_path)
    assert led_path.read_text() == '{"old": 1}' and not out.exists()


def test_a_failed_first_snapshot_write_leaves_no_ledger(tmp_path):
    import pytest
    from cbb_predictor.pipeline.snapshot import publish
    out = tmp_path / "cbb.json"
    out.with_suffix(".tmp").mkdir()
    with pytest.raises(OSError):
        publish({"games": [], "rankings": []}, {"new": 2}, out=out, ledger_path=tmp_path / "cbb_ledger.json")
    assert not (tmp_path / "cbb_ledger.json").exists()


def test_publish_writes_both(tmp_path):
    from cbb_predictor.pipeline.snapshot import publish
    out, led_path = tmp_path / "cbb.json", tmp_path / "cbb_ledger.json"
    publish({"games": []}, {"k": 1}, out=out, ledger_path=led_path)
    assert out.read_text() == '{"games":[]}' and led_path.read_text() == '{"k":1}'


def test_a_second_fault_during_rollback_never_leaves_a_half_written_ledger(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    import pytest
    from cbb_predictor.pipeline.snapshot import publish
    led_path = tmp_path / "cbb_ledger.json"
    led_path.write_text('{"old": 1}')
    out = tmp_path / "cbb.json"
    out.with_suffix(".tmp").mkdir()  # first fault: the snapshot cannot be written
    real = Path.write_bytes

    def half_then_fail(self, data):  # second fault: the disk fails partway through the restore
        real(self, data[: len(data) // 2])
        raise OSError("disk full")
    monkeypatch.setattr(Path, "write_bytes", half_then_fail)
    with pytest.raises(OSError):
        publish({"games": []}, {"new": 2}, out=out, ledger_path=led_path)
    assert json.loads(led_path.read_text()) in ({"old": 1}, {"new": 2})
