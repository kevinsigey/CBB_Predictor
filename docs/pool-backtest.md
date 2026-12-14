# Pool optimiser backtest

Preregistered in `docs/preregistration-pool-optimiser.md`. Seasons 2014-2026 (no 2020), 64-team bracket, ESPN scoring 10-20-40-80-160-320. O = optimiser, C = model chalk, P = public chalk (report only).

## Pool of 10

Realised P(win), mean over seasons: O 0.1001, C 0.1085, P 0.1021. O − C -0.0084 [-0.0450, +0.0293]. **Gate (CI not entirely below 0): PASS.**

| Season | O champion (public %) | O exp. | O realised | C champion | C exp. | C realised | P realised | picks changed |
|---|---|---|---|---|---|---|---|---|
| 2014 | Louisville (9%) | 0.309 | 0.000 | Louisville | 0.287 | 0.017 | 0.083 | 3 |
| 2015 | Wisconsin (10%) | 0.230 | 0.043 | Kentucky | 0.192 | 0.027 | 0.162 | 5 |
| 2016 | Virginia (5%) | 0.241 | 0.027 | Michigan St. | 0.134 | 0.129 | 0.044 | 12 |
| 2017 | Gonzaga (8%) | 0.338 | 0.125 | Gonzaga | 0.309 | 0.198 | 0.512 | 4 |
| 2018 | Villanova (16%) | 0.243 | 0.185 | Villanova | 0.181 | 0.211 | 0.025 | 5 |
| 2019 | Gonzaga (9%) | 0.360 | 0.404 | Gonzaga | 0.341 | 0.318 | 0.011 | 1 |
| 2021 | Gonzaga (34%) | 0.312 | 0.052 | Gonzaga | 0.311 | 0.052 | 0.012 | 2 |
| 2022 | Gonzaga (27%) | 0.288 | 0.000 | Gonzaga | 0.287 | 0.000 | 0.007 | 3 |
| 2023 | Houston (16%) | 0.255 | 0.336 | Houston | 0.239 | 0.215 | 0.006 | 5 |
| 2024 | Houston (14%) | 0.251 | 0.000 | Houston | 0.213 | 0.005 | 0.286 | 5 |
| 2025 | Houston (9%) | 0.235 | 0.029 | Duke | 0.225 | 0.009 | 0.071 | 3 |
| 2026 | Duke (23%) | 0.215 | 0.001 | Duke | 0.172 | 0.120 | 0.007 | 4 |

## Pool of 50

Realised P(win), mean over seasons: O 0.0462, C 0.0002, P 0.0023. O − C +0.0460 [-0.0001, +0.1376]. **Gate (CI not entirely below 0): PASS.**

| Season | O champion (public %) | O exp. | O realised | C champion | C exp. | C realised | P realised | picks changed |
|---|---|---|---|---|---|---|---|---|
| 2014 | Louisville (9%) | 0.124 | 0.000 | Louisville | 0.094 | 0.000 | 0.000 | 4 |
| 2015 | Arizona (7%) | 0.100 | 0.000 | Kentucky | 0.035 | 0.000 | 0.000 | 6 |
| 2016 | Villanova (3%) | 0.118 | 0.547 | Michigan St. | 0.017 | 0.000 | 0.000 | 13 |
| 2017 | Gonzaga (8%) | 0.167 | 0.000 | Gonzaga | 0.130 | 0.000 | 0.026 | 9 |
| 2018 | Cincinnati (2%) | 0.096 | 0.000 | Villanova | 0.032 | 0.000 | 0.000 | 7 |
| 2019 | Gonzaga (9%) | 0.126 | 0.007 | Gonzaga | 0.120 | 0.002 | 0.000 | 3 |
| 2021 | Houston (3%) | 0.140 | 0.000 | Gonzaga | 0.105 | 0.000 | 0.000 | 5 |
| 2022 | Gonzaga (27%) | 0.148 | 0.000 | Gonzaga | 0.147 | 0.000 | 0.000 | 3 |
| 2023 | Gonzaga (4%) | 0.128 | 0.000 | Houston | 0.060 | 0.000 | 0.000 | 8 |
| 2024 | Houston (14%) | 0.089 | 0.000 | Houston | 0.048 | 0.000 | 0.001 | 7 |
| 2025 | Houston (9%) | 0.097 | 0.000 | Duke | 0.044 | 0.000 | 0.000 | 6 |
| 2026 | Iowa St. (3%) | 0.095 | 0.000 | Duke | 0.028 | 0.000 | 0.000 | 9 |

## Pool of 1000

Realised P(win), mean over seasons: O 0.0000, C 0.0000, P 0.0000. O − C +0.0000 [-0.0000, +0.0000]. **Gate (CI not entirely below 0): PASS.**

| Season | O champion (public %) | O exp. | O realised | C champion | C exp. | C realised | P realised | picks changed |
|---|---|---|---|---|---|---|---|---|
| 2014 | Louisville (9%) | 0.043 | 0.000 | Louisville | 0.003 | 0.000 | 0.000 | 9 |
| 2015 | Kentucky (48%) | 0.032 | 0.000 | Kentucky | 0.001 | 0.000 | 0.000 | 7 |
| 2016 | Purdue (0%) | 0.051 | 0.000 | Michigan St. | 0.000 | 0.000 | 0.000 | 15 |
| 2017 | SMU (0%) | 0.074 | 0.000 | Gonzaga | 0.013 | 0.000 | 0.000 | 15 |
| 2018 | Gonzaga (2%) | 0.029 | 0.000 | Villanova | 0.001 | 0.000 | 0.000 | 5 |
| 2019 | Gonzaga (9%) | 0.033 | 0.000 | Gonzaga | 0.009 | 0.000 | 0.000 | 8 |
| 2021 | San Diego St. (0%) | 0.022 | 0.000 | Gonzaga | 0.006 | 0.000 | 0.000 | 15 |
| 2022 | Houston (1%) | 0.084 | 0.000 | Gonzaga | 0.039 | 0.000 | 0.000 | 3 |
| 2023 | Tennessee (2%) | 0.044 | 0.000 | Houston | 0.004 | 0.000 | 0.000 | 4 |
| 2024 | Saint Mary's (0%) | 0.046 | 0.000 | Houston | 0.002 | 0.000 | 0.000 | 9 |
| 2025 | Iowa St. (1%) | 0.043 | 0.000 | Duke | 0.002 | 0.000 | 0.000 | 10 |
| 2026 | Gonzaga (2%) | 0.032 | 0.000 | Duke | 0.001 | 0.000 | 0.000 | 6 |

## Power

Twelve seasons can only catch an optimiser that clearly hurts. A pass means "not shown worse than model chalk", not "shown better". Realised P(win) is a single tournament per season and is very noisy.

Public-pick sources: ESPN challenge API for 2023-2026; Internet Archive snapshots of whopickedwhom for 2014-2022, the snapshot closest to noon on the first round-of-64 day (cached in data/cache/espn_picks).

| Season | Lock day | Source (archive timestamp before the lock day = taken before picks closed) |
|---|---|---|
| 2014 | 2014-03-20 | http://web.archive.org/web/20140321035844/http://games.espn.go.com:80/tournament-challenge-bracket/2014/en/whopickedwhom? |
| 2015 | 2015-03-19 | http://web.archive.org/web/20150321015030/http://games.espn.go.com:80/tournament-challenge-bracket/2015/en/whopickedwhom? |
| 2016 | 2016-03-17 | http://web.archive.org/web/20161227190206/http://games.espn.com/tournament-challenge-bracket/2016/en/whopickedwhom |
| 2017 | 2017-03-16 | http://web.archive.org/web/20170315003108/http://games.espn.com/tournament-challenge-bracket/2017/en/whopickedwhom |
| 2018 | 2018-03-15 | http://web.archive.org/web/20180315094020/http://games.espn.com/tournament-challenge-bracket/2018/en/whopickedwhom |
| 2019 | 2019-03-21 | http://web.archive.org/web/20190321235930/http://fantasy.espn.com/tournament-challenge-bracket/2019/en/whopickedwhom |
| 2021 | 2021-03-19 | http://web.archive.org/web/20210319192938/https://fantasy.espn.com/tournament-challenge-bracket/2021/en/whopickedwhom |
| 2022 | 2022-03-17 | http://web.archive.org/web/20220316032916/https://fantasy.espn.com/tournament-challenge-bracket/2022/en/whopickedwhom |
| 2023 | 2023-03-16 | ESPN API |
| 2024 | 2024-03-21 | ESPN API |
| 2025 | 2025-03-20 | ESPN API |
| 2026 | 2026-03-19 | ESPN API |
