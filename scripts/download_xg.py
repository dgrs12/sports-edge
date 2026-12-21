"""Baja xG por jugador de la Premier (repo vaastav/Fantasy-Premier-League) y lo agrega a xG por equipo y partido.
Salida: data/xg_epl.csv con date, home, away, xg_h, xg_a (nombres como football-data.co.uk)."""
import io, urllib.request
from pathlib import Path
import pandas as pd

BASE = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{s}/gws/merged_gw.csv"
SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]
NAMES = {"Man Utd": "Man United", "Spurs": "Tottenham", "Nott'm Forest": "Nott'm Forest", "Newcastle": "Newcastle",
         "Wolves": "Wolves", "Leicester": "Leicester", "Sheffield Utd": "Sheffield United", "Luton": "Luton",
         "Hull City": "Hull", "Coventry City": "Coventry", "Ipswich Town": "Ipswich", "Leeds United": "Leeds"}
out = Path(__file__).resolve().parent.parent / "data" / "xg_epl.csv"
frames = []
for s in SEASONS:
    try:
        raw = urllib.request.urlopen(BASE.format(s=s), timeout=60).read()
    except Exception as e:
        print("sin datos", s, e); continue
    d = pd.read_csv(io.BytesIO(raw), usecols=["team", "expected_goals", "fixture", "was_home", "kickoff_time", "round"],
                    on_bad_lines="skip", low_memory=False)
    d["was_home"] = d["was_home"].astype(str).str.lower().eq("true")
    d["expected_goals"] = pd.to_numeric(d["expected_goals"], errors="coerce").fillna(0)
    d["season"] = s
    frames.append(d)
d = pd.concat(frames)
g = d.groupby(["season", "fixture", "was_home"]).agg(team=("team", "first"), xg=("expected_goals", "sum"),
                                                      kick=("kickoff_time", "first")).reset_index()
h = g[g.was_home].rename(columns={"team": "home", "xg": "xg_h"}).drop(columns="was_home")
a = g[~g.was_home].rename(columns={"team": "away", "xg": "xg_a"}).drop(columns=["was_home", "kick"])
m = h.merge(a, on=["season", "fixture"])
m["date"] = pd.to_datetime(m["kick"]).dt.tz_localize(None).dt.normalize()
for c in ("home", "away"):
    m[c] = m[c].replace(NAMES)
m[["date", "home", "away", "xg_h", "xg_a"]].sort_values("date").to_csv(out, index=False)
print(len(m), "partidos con xG ->", out)
