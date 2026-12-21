"""Premier League: genera predicciones para TODOS los partidos que faltan y las escribe en web/predictions.js.

Fuentes (cada una es opcional salvo los históricos):
  - data/E0_*.csv            resultados y momios históricos (football-data.co.uk)
  - data/xg_epl.csv          xG por equipo y partido (repo vaastav/Fantasy-Premier-League)
  - API de Fantasy Premier   calendario completo + lesiones/dudas/suspensiones en vivo (sin llave)
  - The Odds API             momios en vivo (variable de entorno ODDS_API_KEY)
  - data/fixtures.csv        momios de los próximos días si no hay Odds API
"""
from __future__ import annotations

import glob
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import live
from .data import attach_xg, load_many
from .names import canon
from .odds import devig
from .uncertainty import EnsembleModel

MIN_GAMES = 38      # partidos mínimos por equipo (una temporada completa) en la ventana de entrenamiento
MAX_GAP = 0.12      # diferencia máxima con el mercado para confiar en una señal
MAX_ABSENCE = 0.15  # pérdida máxima de "peso" por bajas; marca ~15% de los equipos (heurística, no probada en backtest)
XG_WEIGHT = 0.5     # mitad xG, mitad goles (mejor resultado en el backtest)
WINDOW_DAYS = 1100


def _f(x):
    try:
        v = float(x)
        return v if np.isfinite(v) and v > 1 else None
    except (TypeError, ValueError):
        return None


def _csv_odds(root: Path) -> dict:
    """Momios de fixtures.csv (próximos días) por (local, visita)."""
    path = root / "data" / "fixtures.csv"
    if not path.exists():
        return {}
    fx = pd.read_csv(path, encoding="utf-8-sig")
    fx = fx[fx["Div"] == "E0"]
    out = {}
    for _, r in fx.iterrows():
        out[(r["HomeTeam"], r["AwayTeam"])] = {
            "avg": {"H": _f(r.get("AvgH") or r.get("B365H")), "D": _f(r.get("AvgD") or r.get("B365D")), "A": _f(r.get("AvgA") or r.get("B365A"))},
            "max": {"H": _f(r.get("MaxH")), "D": _f(r.get("MaxD")), "A": _f(r.get("MaxA"))},
            "over_avg": _f(r.get("Avg>2.5")), "under_avg": _f(r.get("Avg<2.5")), "source": "football-data.co.uk",
            "ref": {"H": _f(r.get("B365H")), "D": _f(r.get("B365D")), "A": _f(r.get("B365A"))},
        }
    return out


def build(root: Path, fpl=None, odds_events=None, grid: int = 6, k: int = 20) -> dict:
    hist = load_many(sorted(glob.glob(str(root / "data" / "E0_[0-9][0-9][0-9][0-9].csv"))))
    xg_path = root / "data" / "xg_epl.csv"
    if xg_path.exists():
        hist = attach_xg(hist, xg_path)
    last = hist["date"].max()
    g = hist[hist["date"] >= last - pd.Timedelta(days=WINDOW_DAYS)]
    cols = ["date", "home", "away", "hg", "ag"] + (["xg_h", "xg_a"] if "xg_h" in g.columns else [])
    model = EnsembleModel(k=k, xg_weight=XG_WEIGHT if "xg_h" in g.columns else 0.0).fit(g[cols])
    known = model.teams

    sources = ["football-data.co.uk (históricos)"] + (["xG (Fantasy Premier League)"] if "xg_h" in g.columns else [])
    odds_map = _csv_odds(root)
    if odds_events:
        live_odds = live.parse_odds(odds_events)
        for key, v in live_odds.items():
            v["source"] = "The Odds API (en vivo)"
            v["ref"] = v["avg"]
            odds_map[key] = v
        sources.append("The Odds API (momios en vivo)")

    absences, fixtures = {}, []
    if fpl:
        boot, fx = fpl
        absences = live.parse_absences(boot)
        fixtures = live.parse_fixtures(boot, fx)
        sources.append("Fantasy Premier League (calendario y lesiones en vivo)")
    else:
        fx = pd.read_csv(root / "data" / "fixtures.csv", encoding="utf-8-sig")
        fx = fx[fx["Div"] == "E0"]
        for _, r in fx.iterrows():
            dt = pd.to_datetime(f"{r['Date']} {r.get('Time', '00:00')}", dayfirst=True, errors="coerce")
            fixtures.append({"date": dt.strftime("%Y-%m-%d %H:%M"), "home": r["HomeTeam"], "away": r["AwayTeam"], "round": None})

    out = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "data_until": str(last.date()),
           "matches_used": int(len(g)), "sources": sources, "fixtures": []}
    for f in fixtures:
        h, a = f["home"], f["away"]
        if h not in known or a not in known:
            continue
        m = np.mean([x.score_matrix(h, a) for x in model.members], axis=0)
        p = model.predict(h, a)
        i, j = np.indices(m.shape)
        top = sorted(((float(m[x, y]), int(x), int(y)) for x in range(grid) for y in range(grid)), reverse=True)[:3]
        od = odds_map.get((h, a))
        market = market_over = None
        odds_view = {}
        if od and all(od["avg"].get(c) for c in "HDA"):
            q = devig([od["avg"][c] for c in "HDA"])
            market = {"home": float(q[0]), "draw": float(q[1]), "away": float(q[2])}
            odds_view = {"avg": od["avg"], "max": od.get("max", {}), "source": od.get("source")}
            if od.get("over_avg") and od.get("under_avg"):
                market_over = float(devig([od["over_avg"], od["under_avg"]])[0])

        gh = int(((g.home == h) | (g.away == h)).sum())
        ga = int(((g.home == a) | (g.away == a)).sum())
        warnings = []
        if min(gh, ga) < MIN_GAMES:
            warnings.append(f"Equipo con pocos datos ({min(gh, ga)} partidos): el modelo casi no lo conoce")
        if market:
            gap = max(abs(p[x] - market[x]) for x in market)
            if gap > MAX_GAP:
                warnings.append(f"El modelo difiere {gap*100:.0f} pts del mercado: probable error del modelo")
        abs_info = {}
        for side, team in (("home", h), ("away", a)):
            ab = absences.get(team)
            if ab and ab["players"]:
                abs_info[side] = ab
            if ab and ab["loss"] >= MAX_ABSENCE:
                names = ", ".join(x["name"] for x in ab["players"][:3])
                warnings.append(f"Bajas importantes en {team} ({names}): el modelo no las conoce")

        signals = []
        ref = (od or {}).get("ref") or {}
        for key, c in (("home", "H"), ("draw", "D"), ("away", "A")):
            if ref.get(c) and not warnings:
                lo = max(0.0, p[key] - p[key + "_sd"])
                if lo * ref[c] - 1 > 0.05:
                    signals.append({"pick": key, "odds": round(ref[c], 2), "p": round(p[key], 4), "p_low": round(lo, 4),
                                    "ev_low": round(lo * ref[c] - 1, 4)})
        out["fixtures"].append({
            "date": f["date"], "round": f.get("round"), "home": h, "away": a,
            "model": {k_: round(v, 4) for k_, v in p.items()},
            "expected_goals": [round(p["xg_home"], 2), round(p["xg_away"], 2)],
            "top_scores": [{"score": f"{x}-{y}", "p": round(pr, 4)} for pr, x, y in top],
            "matrix": np.round(m[:grid, :grid], 4).tolist(),
            "market": market, "market_over": market_over, "odds": odds_view,
            "signals": signals, "warnings": warnings, "games": [gh, ga], "absences": abs_info,
        })
    out["fixtures"].sort(key=lambda x: x["date"])
    return out


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    fpl = events = None
    try:
        fpl = live.fetch_fpl()
        print("Fantasy Premier League: OK (calendario y lesiones)")
    except Exception as e:  # sin internet o sitio caído: se usa fixtures.csv
        print("Fantasy Premier League no disponible:", e)
    key = os.environ.get("ODDS_API_KEY")
    if key:
        try:
            events, remaining = live.fetch_odds(key)
            print(f"The Odds API: OK ({len(events)} partidos, créditos restantes: {remaining})")
        except Exception as e:
            print("The Odds API falló:", e)
    else:
        print("Sin ODDS_API_KEY: momios de football-data.co.uk (solo próximos días)")
    data = build(root, fpl, events)
    (root / "web" / "predictions.js").write_text("window.PREDICTIONS = " + json.dumps(data, ensure_ascii=False) + ";\n", encoding="utf-8")
    print(f"{len(data['fixtures'])} partidos -> web/predictions.js (históricos hasta {data['data_until']})")


if __name__ == "__main__":
    main()
