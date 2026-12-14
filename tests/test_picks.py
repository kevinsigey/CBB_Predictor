from cbb_predictor.data.picks import parse_table


def cell(rnd, seed, name, pct):
    return (f'<td class="seed{seed}_round{rnd}"><span class="seed">{seed}</span><span class="teamName">{name}</span>'
            f'<span class="separator">-</span><span class="percentage">{pct}%</span></td>')


def test_parse_matches_names_by_seed_and_reads_all_rounds():
    field = {"Connecticut": 1, "North Dakota St.": 16, "Duke": 2}
    page = "".join(cell(r, 1, "UConn", 90 - 10 * r) + cell(r, 16, "N Dakota St", 1.5) for r in range(6))
    page += cell(0, 2, "Duke", 95.0)  # incomplete: only one round
    out = parse_table(page, field)
    assert set(out) == {"Connecticut", "North Dakota St."}
    assert out["Connecticut"] == [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
    assert out["North Dakota St."][5] == 0.015
