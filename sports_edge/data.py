"""Carga de datos históricos. Fuente recomendada: football-data.co.uk (CSV gratis con momios)."""
from __future__ import annotations

import pandas as pd

FOOTBALL_DATA_URL = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"


def load_football_data(path_or_url: str) -> pd.DataFrame:
    """Normaliza un CSV de football-data.co.uk a: date, home, away, hg, ag, odds_h/d/a."""
    df = pd.read_csv(path_or_url)
    df = df.rename(columns={"HomeTeam": "home", "AwayTeam": "away", "FTHG": "hg", "FTAG": "ag",
                            "Date": "date", "B365H": "odds_h", "B365D": "odds_d", "B365A": "odds_a"})
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)
    keep = [c for c in ["date", "home", "away", "hg", "ag", "odds_h", "odds_d", "odds_a"] if c in df.columns]
    return df[keep].dropna(subset=["hg", "ag"]).sort_values("date").reset_index(drop=True)
