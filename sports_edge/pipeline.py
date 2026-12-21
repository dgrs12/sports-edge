"""Genera predicciones para los partidos próximos y las escribe para la web (web/predictions.js)."""
from __future__ import annotations

import glob
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_many
from .odds import devig
from .poisson import PoissonModel

LEAGUE_NAMES = {"E0": "Premier League", "SP1": "La Liga", "D1": "Bundesliga", "I1": "Serie A", "F1": "Ligue 1"}


def _f(x):
    try:
        v = float(x)
        return v if np.isfinite(v) and v > 1 else None
    except (TypeError, ValueError):
        return None


def build(root: Path, window_days: int = 1100, half_life_days: float = 365.0, grid: int = 6) -> dict:
    hist = load_many(sorted(glob.glob(str(root / "data" / "*_[0-9][0-9][0-9][0-9].csv"))))
    fx = pd.read_csv(root / "data" / "fixtures.csv", encoding="utf-8-sig")
    fx = fx[fx["Div"].isin(LEAGUE_NAMES)].copy()
    fx["dt"] = pd.to_datetime(fx["Date"] + " " + fx["Time"].fillna("00:00"), dayfirst=True, errors="coerce")
    last = hist["date"].max()
    out = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "data_until": str(last.date()), "matches_used": int(len(hist)), "leagues": LEAGUE_NAMES, "fixtures": []}
    for lg, name in LEAGUE_NAMES.items():
        g = hist[(hist.league == lg) & (hist.date >= last - pd.Timedelta(days=window_days))]
        model = PoissonModel(half_life_days=half_life_days).fit(g)
        known = set(model.teams)
        for r in fx[fx["Div"] == lg].itertuples():
            if r.HomeTeam not in known or r.AwayTeam not in known:
                continue
            m = model.score_matrix(r.HomeTeam, r.AwayTeam)
            p = model.predict(r.HomeTeam, r.AwayTeam)
            i, j = np.indices(m.shape)
            top = sorted(((float(m[a, b]), int(a), int(b)) for a in range(grid) for b in range(grid)), reverse=True)[:3]
            odds = {k: _f(getattr(r, k)) for k in ["B365H", "B365D", "B365A", "MaxH", "MaxD", "MaxA", "AvgH", "AvgD", "AvgA"]}
            row = fx.loc[r.Index]
            market = None
            if all(odds[k] for k in ("AvgH", "AvgD", "AvgA")):
                q = devig([odds["AvgH"], odds["AvgD"], odds["AvgA"]])
                market = {"home": float(q[0]), "draw": float(q[1]), "away": float(q[2])}
            over_odds, under_odds = _f(row.get("Avg>2.5")), _f(row.get("Avg<2.5"))
            market_over = float(devig([over_odds, under_odds])[0]) if over_odds and under_odds else None
            out["fixtures"].append({
                "league": lg, "league_name": name,
                "date": r.dt.strftime("%Y-%m-%d %H:%M") if pd.notna(r.dt) else r.Date,
                "home": r.HomeTeam, "away": r.AwayTeam,
                "model": {k: round(v, 4) for k, v in p.items()},
                "expected_goals": [round(float((m * i).sum()), 2), round(float((m * j).sum()), 2)],
                "top_scores": [{"score": f"{a}-{b}", "p": round(pr, 4)} for pr, a, b in top],
                "matrix": np.round(m[:grid, :grid], 4).tolist(),
                "market": market, "market_over": market_over,
                "odds": {k: v for k, v in odds.items() if v},
                "odds_over": over_odds, "odds_under": under_odds,
            })
    out["fixtures"].sort(key=lambda x: x["date"])
    return out


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data = build(root)
    (root / "web" / "predictions.js").write_text("window.PREDICTIONS = " + json.dumps(data, ensure_ascii=False) + ";\n", encoding="utf-8")
    print(f"{len(data['fixtures'])} partidos -> web/predictions.js (datos hasta {data['data_until']})")


if __name__ == "__main__":
    main()
