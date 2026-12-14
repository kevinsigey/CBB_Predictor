# Blowout cap (candidate D)

Preregistered in `docs/preregistration-blowout-cap.md`. Cap = 60.0 points per 100 possessions (tuned on 2010-2014, `docs/blowout-cap-tuning.md`).

**Gate: FAIL** (game level: fail; tournament nothing-worse: fail).

## Game level, test seasons 2015-2026

### all (n = 65396)

| metric | A-tuned | D | D − A-tuned, 95% CI |
|---|---|---|---|
| win log_loss | 0.5328 | 0.5330 | +0.0002 [+0.0001, +0.0004] |
| win brier | 0.1800 | 0.1800 | +0.0000 [-0.0000, +0.0001] |
| win auc | 0.7796 | 0.7795 | -0.0000 [-0.0002, +0.0001] |
| margin mae | 9.0194 | 9.0265 | +0.0071 [+0.0047, +0.0096] |
| total mae | 13.4446 | 13.4446 | +0.0000 [-0.0000, +0.0000] |
| cal. gap | 0.0294 | 0.0326 | widened: False |

Improved: -. Significantly worse: win log_loss, margin mae. Ships on this subset: **False**.

### top100 (n = 10672)

| metric | A-tuned | D | D − A-tuned, 95% CI |
|---|---|---|---|
| win log_loss | 0.5964 | 0.5964 | +0.0001 [-0.0004, +0.0005] |
| win brier | 0.2052 | 0.2052 | +0.0000 [-0.0002, +0.0002] |
| win auc | 0.7085 | 0.7084 | -0.0001 [-0.0008, +0.0005] |
| margin mae | 8.8876 | 8.8873 | -0.0002 [-0.0075, +0.0064] |
| total mae | 13.1933 | 13.1933 | +0.0000 [+0.0000, +0.0000] |
| cal. gap | 0.0227 | 0.0308 | widened: False |

Improved: -. Significantly worse: total mae. Ships on this subset: **False**.

## Tournament P(advance), 2011-2026, year-clustered (positive = D better)

| events | A-tuned − D log-loss, 95% CI |
|---|---|
| all | -0.00022 [-0.00090, +0.00043] |
| r32 | -0.00099 [-0.00243, +0.00050] |
| s16 | -0.00159 [-0.00288, -0.00033] |
| e8 | +0.00018 [-0.00093, +0.00124] |
| f4 | +0.00073 [-0.00003, +0.00149] |
| final | +0.00026 [-0.00033, +0.00083] |
| title | +0.00006 [-0.00029, +0.00037] |

## Reported, not gated

Share of test games with |efficiency margin| above the cap: 1.1%.

Illinois on 2026-12-14, live outlook with the shipped drift table (σ_drift 3.70). Torvik gap 4.5, Kalshi title 26%.

| ratings | Illinois | #2 | gap | title chance |
|---|---|---|---|---|
| A-tuned | +40.4 | Vanderbilt +28.9 | 11.6 | 43.7% |
| D | +35.4 | Houston +28.1 | 7.3 | 30.0% |
