"""Datos en vivo: momios (The Odds API, requiere llave) y lesiones/calendario (API pública de Fantasy Premier League).

Las funciones parse_* son puras (se prueban sin internet). Las fetch_* hacen la llamada de red.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from collections import defaultdict

from .names import canon

ODDS_URL = "https://api.the-odds-api.com/v4/sports/{sport}/odds"
FPL_BOOT = "https://fantasy.premierleague.com/api/bootstrap-static/"
FPL_FIX = "https://fantasy.premierleague.com/api/fixtures/?future=1"
UA = {"User-Agent": "Mozilla/5.0"}


def _get(url: str, timeout: int = 40):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8")), dict(r.headers)


# ---------------------------------------------------------------- Momios en vivo
def fetch_odds(api_key: str, sport: str = "soccer_epl", regions: str = "uk,eu"):
    q = urllib.parse.urlencode({"apiKey": api_key, "regions": regions, "markets": "h2h,totals", "oddsFormat": "decimal"})
    data, headers = _get(ODDS_URL.format(sport=sport) + "?" + q)
    return data, headers.get("x-requests-remaining")


def parse_odds(events: list) -> dict:
    """{(local, visita): {avg:{H,D,A}, max:{H,D,A}, over_avg, under_avg, books, commence}} con nombres canónicos."""
    out = {}
    for ev in events:
        home, away = ev["home_team"], ev["away_team"]
        h2h, over, under = defaultdict(list), [], []
        for bk in ev.get("bookmakers", []):
            for mk in bk.get("markets", []):
                if mk["key"] == "h2h":
                    for o in mk["outcomes"]:
                        key = "H" if o["name"] == home else "A" if o["name"] == away else "D"
                        h2h[key].append(float(o["price"]))
                elif mk["key"] == "totals":
                    for o in mk["outcomes"]:
                        if float(o.get("point", 0)) == 2.5:
                            (over if o["name"] == "Over" else under).append(float(o["price"]))
        if not all(h2h[k] for k in "HDA"):
            continue
        mean = lambda v: sum(v) / len(v)
        out[(canon(home), canon(away))] = {
            "avg": {k: mean(h2h[k]) for k in "HDA"}, "max": {k: max(h2h[k]) for k in "HDA"},
            "over_avg": mean(over) if over else None, "under_avg": mean(under) if under else None,
            "books": len(h2h["H"]), "commence": ev.get("commence_time"),
        }
    return out


# ------------------------------------------------------------ Lesiones y calendario (FPL)
def fetch_fpl():
    boot, _ = _get(FPL_BOOT, 60)
    fix, _ = _get(FPL_FIX, 60)
    return boot, fix


def parse_fixtures(boot: dict, fixtures: list) -> list[dict]:
    names = {t["id"]: canon(t["name"]) for t in boot["teams"]}
    out = []
    for f in fixtures:
        if f.get("finished") or not f.get("kickoff_time"):
            continue
        out.append({"date": f["kickoff_time"].replace("T", " ")[:16], "home": names[f["team_h"]], "away": names[f["team_a"]],
                    "round": f.get("event")})
    return sorted(out, key=lambda x: x["date"])


def parse_absences(boot: dict, min_share: float = 0.02) -> dict:
    """Por equipo: bajas (lesión, duda, suspensión) y qué fracción del peso ofensivo/de puntos del equipo se pierde.

    Importancia de un jugador = promedio de su proporción de xG+xA del equipo y su proporción de puntos del equipo
    en la temporada. Es una heurística: sirve para avisar y bloquear señales, no para ajustar probabilidades.
    Los jugadores con estado 'u' (se fueron del club, cedidos) se ignoran.
    """
    names = {t["id"]: canon(t["name"]) for t in boot["teams"]}
    tot_xgi, tot_pts = defaultdict(float), defaultdict(float)
    for p in boot["elements"]:
        tot_xgi[p["team"]] += float(p.get("expected_goal_involvements") or 0)
        tot_pts[p["team"]] += float(p.get("total_points") or 0)
    res: dict = {n: {"loss": 0.0, "players": []} for n in names.values()}
    for p in boot["elements"]:
        if p["status"] not in ("i", "d", "s"):
            continue
        chance = p.get("chance_of_playing_next_round")
        if chance is None:
            chance = 50 if p["status"] == "d" else 0
        t = p["team"]
        sx = float(p.get("expected_goal_involvements") or 0) / tot_xgi[t] if tot_xgi[t] else 0.0
        sp = float(p.get("total_points") or 0) / tot_pts[t] if tot_pts[t] else 0.0
        share = (sx + sp) / 2
        missing = share * (1 - chance / 100)
        if share < min_share:
            continue
        team = res[names[t]]
        team["loss"] += missing
        team["players"].append({"name": p["web_name"], "status": p["status"], "news": p.get("news", ""),
                                "chance": chance, "share": round(share, 3)})
    for v in res.values():
        v["loss"] = round(v["loss"], 3)
        v["players"].sort(key=lambda x: -x["share"])
    return res
