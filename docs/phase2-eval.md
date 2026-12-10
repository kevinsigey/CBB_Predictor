# Phase 2 eval: the candidate race

**Verdict: A-tuned ships** (passes the ship rule on both subsets).

Preregistered in `docs/preregistration-phase2.md`. Test folds 2015-2026 pooled; top100 = both teams ranked <= 100 by baseline A at prediction time. Bootstrap: one row per game, shared seed, 2,000 resamples.

## Subset: all (n = 65396)

| model | margin MAE | total MAE | win log-loss | Brier | AUC | cal. gap |
|---|---|---|---|---|---|---|
| A | 9.426 | 13.501 | 0.5549 | 0.1885 | 0.7636 | 0.1013 |
| A-tuned | 9.019 | 13.445 | 0.5328 | 0.1800 | 0.7796 | 0.0294 |
| B | 9.097 | 13.501 | 0.5388 | 0.1821 | 0.7728 | 0.0102 |
| C | 9.607 | 13.501 | 0.5621 | 0.1902 | 0.7630 | 0.0907 |
| Torvik (benchmark, 2016-2026 only) | 8.958 | 13.528 | 0.5284 | | | |

| candidate vs A | improved | significantly worse | gap ok | ships |
|---|---|---|---|---|
| A-tuned | win log_loss, win brier, win auc, margin mae, total mae | - | True | True |
| B | win log_loss, win brier, win auc, margin mae | - | True | True |
| C | - | win log_loss, win brier, margin mae | False | False |

## Subset: top100 (n = 9116)

| model | margin MAE | total MAE | win log-loss | Brier | AUC | cal. gap |
|---|---|---|---|---|---|---|
| A | 9.120 | 13.284 | 0.6093 | 0.2106 | 0.6870 | 0.0427 |
| A-tuned | 8.919 | 13.262 | 0.5963 | 0.2052 | 0.7066 | 0.0220 |
| B | 9.057 | 13.284 | 0.6056 | 0.2090 | 0.6924 | 0.0273 |
| C | 9.252 | 13.284 | 0.6161 | 0.2134 | 0.6856 | 0.0719 |
| Torvik (benchmark, 2016-2026 only) | 8.916 | 13.323 | 0.5953 | | | |

| candidate vs A | improved | significantly worse | gap ok | ships |
|---|---|---|---|---|
| A-tuned | win log_loss, win brier, win auc, margin mae | - | True | True |
| B | win log_loss, win brier, win auc, margin mae | - | True | True |
| C | - | win log_loss, win brier, margin mae | False | False |

## Differences (candidate - A), 95% CI

| candidate | subset | metric | diff | CI |
|---|---|---|---|---|
| A-tuned | all | win log_loss | -0.0221 | [-0.0232, -0.0210] |
| A-tuned | all | win brier | -0.0085 | [-0.0089, -0.0080] |
| A-tuned | all | win auc | +0.0160 | [+0.0150, +0.0171] |
| A-tuned | all | margin mae | -0.4069 | [-0.4266, -0.3890] |
| A-tuned | all | total mae | -0.0560 | [-0.0749, -0.0371] |
| B | all | win log_loss | -0.0161 | [-0.0174, -0.0148] |
| B | all | win brier | -0.0064 | [-0.0069, -0.0058] |
| B | all | win auc | +0.0092 | [+0.0080, +0.0103] |
| B | all | margin mae | -0.3289 | [-0.3519, -0.3065] |
| B | all | total mae | +0.0000 | [+0.0000, +0.0000] |
| C | all | win log_loss | +0.0072 | [+0.0060, +0.0085] |
| C | all | win brier | +0.0017 | [+0.0012, +0.0022] |
| C | all | win auc | -0.0006 | [-0.0025, +0.0011] |
| C | all | margin mae | +0.1802 | [+0.1607, +0.2003] |
| C | all | total mae | +0.0000 | [+0.0000, +0.0000] |
| A-tuned | top100 | win log_loss | -0.0130 | [-0.0156, -0.0104] |
| A-tuned | top100 | win brier | -0.0054 | [-0.0066, -0.0043] |
| A-tuned | top100 | win auc | +0.0196 | [+0.0154, +0.0237] |
| A-tuned | top100 | margin mae | -0.2009 | [-0.2403, -0.1617] |
| A-tuned | top100 | total mae | -0.0219 | [-0.0724, +0.0261] |
| B | top100 | win log_loss | -0.0037 | [-0.0059, -0.0015] |
| B | top100 | win brier | -0.0016 | [-0.0025, -0.0007] |
| B | top100 | win auc | +0.0054 | [+0.0014, +0.0094] |
| B | top100 | margin mae | -0.0633 | [-0.0953, -0.0322] |
| B | top100 | total mae | +0.0000 | [+0.0000, +0.0000] |
| C | top100 | win log_loss | +0.0068 | [+0.0037, +0.0098] |
| C | top100 | win brier | +0.0027 | [+0.0014, +0.0040] |
| C | top100 | win auc | -0.0014 | [-0.0075, +0.0046] |
| C | top100 | margin mae | +0.1316 | [+0.0821, +0.1787] |
| C | top100 | total mae | +0.0000 | [+0.0000, +0.0000] |

## Per season, margin MAE (not gated; 2021 = COVID season)

| season | n | A | A-tuned | B | C | Torvik |
|---|---|---|---|---|---|---|
| 2015 | 5499 | 8.959 | 8.586 | 8.706 | 9.125 | 8.426 |
| 2016 | 5516 | 9.159 | 8.750 | 8.838 | 9.373 | 8.703 |
| 2017 | 5535 | 9.285 | 8.826 | 8.946 | 9.489 | 8.752 |
| 2018 | 5540 | 9.409 | 8.995 | 9.113 | 9.632 | 8.898 |
| 2019 | 5603 | 9.399 | 8.994 | 9.097 | 9.561 | 8.954 |
| 2020 | 5328 | 9.346 | 9.004 | 9.099 | 9.493 | 8.950 |
| 2021 | 3944 | 9.795 | 9.405 | 9.462 | 9.915 | 9.331 |
| 2022 | 5475 | 9.240 | 8.888 | 8.936 | 9.435 | 8.826 |
| 2023 | 5714 | 9.395 | 9.073 | 9.107 | 9.536 | 8.958 |
| 2024 | 5726 | 9.592 | 9.183 | 9.206 | 9.799 | 9.072 |
| 2025 | 5764 | 9.686 | 9.210 | 9.268 | 9.857 | 9.021 |
| 2026 | 5752 | 9.913 | 9.393 | 9.466 | 10.108 | 9.164 |

## Notes (Claude, 2026-12-10)

- **Shipped:** A-tuned is now the default (`ratings.SHIPPED`, `run_chain(base_regress=0.3)`). `Params()` stays baseline A for reference.
- **The gap to Torvik closes from ~0.47 to ~0.06 points of margin MAE** (2016-2026, all games); Torvik is a benchmark, not a gate.
- **The tuned point sits at a corner of the preregistered grid** (longest half-life, smallest alpha, least regression). A wider grid is the obvious next candidate; it needs its own preregistration.
- **B was built on baseline A, as preregistered.** B on top of A-tuned is untested; next race.
- **C (Elo) is significantly worse** on both subsets: it stays the floor.
- Baseline A's all-games calibration gap (0.101) was over the 0.0591 bar; A-tuned (0.029) is under it.
- Raw walk-forward output for every candidate: `data/predictions/<candidate>/raw_<season>.parquet` (`pred_margin` beside `win_prob`).
