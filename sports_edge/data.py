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


def load_many(paths) -> pd.DataFrame:
    """Une varios CSV de football-data.co.uk. Agrega liga (Div), momios Pinnacle y over/under 2.5."""
    frames = []
    for p in paths:
        raw = pd.read_csv(p, encoding="latin-1")
        raw.columns = [c.replace("ï»¿", "").replace("\ufeff", "").strip() for c in raw.columns]  # quita BOM
        raw = raw.dropna(subset=["FTHG", "FTAG"])
        out = pd.DataFrame({
            "date": pd.to_datetime(raw["Date"], dayfirst=True, format="mixed"),
            "league": raw["Div"],
            "home": raw["HomeTeam"], "away": raw["AwayTeam"],
            "hg": raw["FTHG"].astype(int), "ag": raw["FTAG"].astype(int),
        })
        for src, dst in [("PSH", "ps_h"), ("PSD", "ps_d"), ("PSA", "ps_a"),
                         ("P>2.5", "ps_over"), ("P<2.5", "ps_under"),
                         ("B365H", "b365_h"), ("B365D", "b365_d"), ("B365A", "b365_a")]:
            out[dst] = raw[src] if src in raw.columns else float("nan")
        frames.append(out)
    return pd.concat(frames).sort_values("date").reset_index(drop=True)
