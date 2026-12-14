from cbb_predictor.data.tourney import build_bracket

# A 4-team bracket plus one play-in: P1 beats P2 for the D slot; A beats D, B beats C; A wins the final.
ROWS = [
    {"id": "9", "date": "2025-03-18", "teams": [("P1", 16), ("P2", 16)], "winner": "P1"},
    {"id": "1", "date": "2025-03-20", "teams": [("A", 1), ("P1", 16)], "winner": "A"},
    {"id": "2", "date": "2025-03-20", "teams": [("B", 2), ("C", 3)], "winner": "B"},
    {"id": "3", "date": "2025-04-07", "teams": [("B", 2), ("A", 1)], "winner": "A"},
]


def test_rounds_count_back_from_the_final_and_sides_chain_winners():
    games, seeds, reached, champion = build_bracket(ROWS)
    by_id = {g["id"]: g for g in games}
    assert by_id["3"]["round"] == max(g["round"] for g in games)
    assert by_id["1"]["round"] == by_id["2"]["round"] == by_id["3"]["round"] - 1
    assert by_id["9"]["round"] == by_id["1"]["round"] - 1
    assert {by_id["1"]["a"], by_id["1"]["b"]} == {"A", "W:9"}
    assert {by_id["3"]["a"], by_id["3"]["b"]} == {"W:1", "W:2"}
    assert all(g["winner"] is None and g["site"] == "neutral" for g in games)
    assert seeds == {"P1": 16, "P2": 16, "A": 1, "B": 2, "C": 3}
    assert reached == {"P1": 1, "P2": 0, "A": 2, "B": 2, "C": 1}  # highest round played
    assert champion == "A"


def test_bad_tree_raises():
    import pytest
    with pytest.raises(ValueError):
        build_bracket(ROWS[:2] + [{"id": "3", "date": "2025-04-07", "teams": [("B", 2), ("Z", 1)], "winner": "B"}])
