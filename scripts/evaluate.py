"""Evaluación walk-forward del modelo contra el mercado (Pinnacle devigged). Uso: python scripts/evaluate.py"""
import glob
from pathlib import Path

import numpy as np

from sports_edge.data import load_many
from sports_edge.evaluate import logloss_1x2, rps_1x2, walk_forward

root = Path(__file__).resolve().parent.parent
df = load_many(sorted(glob.glob(str(root / "data" / "*_[0-9][0-9][0-9][0-9].csv"))))
res = walk_forward(df, "2022-08-01")
r = res.dropna(subset=["k_h", "m_h"])
r = r[np.isfinite(r[["k_h", "k_d", "k_a"]]).all(axis=1)]
print(f"{len(r)} partidos de prueba (entrenando solo con el pasado)")
for name, c in [("Modelo Poisson", ("m_h", "m_d", "m_a")), ("Mercado (Pinnacle)", ("k_h", "k_d", "k_a"))]:
    print(f"{name:20s} RPS {rps_1x2(r[c[0]], r[c[1]], r[c[2]], r.hg, r.ag).mean():.4f}  "
          f"logloss {logloss_1x2(r[c[0]], r[c[1]], r[c[2]], r.hg, r.ag).mean():.4f}")
