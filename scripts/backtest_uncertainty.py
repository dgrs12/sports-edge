"""¿Ayuda apostar solo cuando el modelo está seguro? Walk-forward en la Premier League.
Uso: python scripts/backtest_uncertainty.py [E0] [fecha_inicio_prueba]"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from sports_edge.data import load_many
from sports_edge.uncertainty import EnsembleModel, conservative

lg = sys.argv[1] if len(sys.argv) > 1 else "E0"
start = pd.Timestamp(sys.argv[2] if len(sys.argv) > 2 else "2023-08-01")
root = Path(__file__).resolve().parent.parent
df = load_many(sorted(glob.glob(str(root / "data" / f"{lg}_[0-9][0-9][0-9][0-9].csv"))))
rows, cursor, end = [], start, df.date.max()
while cursor <= end:
    nxt = cursor + pd.Timedelta(days=30)
    train = df[(df.date < cursor) & (df.date >= cursor - pd.Timedelta(days=1100))]
    chunk = df[(df.date >= cursor) & (df.date < nxt)]
    if len(chunk):
        ens = EnsembleModel(k=20).fit(train[["date", "home", "away", "hg", "ag"]])
        known = ens.teams
        for r in chunk.itertuples():
            if r.home in known and r.away in known:
                p = ens.predict(r.home, r.away)
                gh = int(((train.home == r.home) | (train.away == r.home)).sum())
                ga = int(((train.home == r.away) | (train.away == r.away)).sum())
                rows.append({"date": r.date, "team_h": r.home, "team_a": r.away, "games_h": gh, "games_a": ga,
                             "hg": r.hg, "ag": r.ag, **p,
                             "ps": (r.ps_h, r.ps_d, r.ps_a), "b365": (r.b365_h, r.b365_d, r.b365_a)})
    cursor = nxt
res = pd.DataFrame(rows)
res.to_pickle(root / "data" / f"unc_{lg}.pkl")
print(len(res), "partidos de prueba")
