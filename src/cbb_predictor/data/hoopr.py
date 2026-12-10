"""hoopR / sportsdataverse ESPN men's college basketball player box scores, as free parquet release files."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

from cbb_predictor.config import CACHE

URL = ("https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
       "espn_mens_college_basketball_player_boxscores/player_box_{year}.parquet")
COLUMNS = ["season", "game_id", "game_date", "athlete_id", "team_id", "minutes", "did_not_play"]


def fetch_player_box(year: int, cache_dir: Path = CACHE / "hoopr") -> pd.DataFrame:
    path = Path(cache_dir) / f"player_box_{year}.parquet"
    if not path.exists():
        r = requests.get(URL.format(year=year), timeout=120)
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(r.content)
        tmp.replace(path)
    df = pd.read_parquet(path, columns=COLUMNS)
    # hoopR stores ids as int32 in some seasons and float64 in others: "4897438.0" != "4897438". Normalise through Int64,
    # and drop rows with no athlete id (they would otherwise all become "nan" and match each other across seasons).
    for col in ("team_id", "athlete_id"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    df = df.dropna(subset=["team_id", "athlete_id"]).astype({"team_id": str, "athlete_id": str})
    df["minutes"] = pd.to_numeric(df.minutes, errors="coerce").fillna(0.0)
    return df
