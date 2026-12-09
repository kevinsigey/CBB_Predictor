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
    df["team_id"] = df.team_id.astype(str)
    df["athlete_id"] = df.athlete_id.astype(str)
    df["minutes"] = pd.to_numeric(df.minutes, errors="coerce").fillna(0.0)
    return df
