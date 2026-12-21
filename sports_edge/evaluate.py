"""Evaluación walk-forward: entrena solo con el pasado y compara contra el mercado (Pinnacle)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .odds import devig
from .poisson import PoissonModel


def walk_forward(df: pd.DataFrame, test_from: str, refit_days: int = 30, window_days: int = 1100,
                 half_life_days: float = 365.0) -> pd.DataFrame:
    """Devuelve una fila por partido de prueba con probabilidades del modelo y del mercado."""
    test_from = pd.Timestamp(test_from)
    rows = []
    for league, g in df.groupby("league"):
        g = g.sort_values("date").reset_index(drop=True)
        t = g.loc[g["date"] >= test_from, "date"]
        if t.empty:
            continue
        cursor = t.min()
        end = g["date"].max()
        while cursor <= end:
            nxt = cursor + pd.Timedelta(days=refit_days)
            train = g[(g["date"] < cursor) & (g["date"] >= cursor - pd.Timedelta(days=window_days))]
            chunk = g[(g["date"] >= cursor) & (g["date"] < nxt)]
            if len(train) > 200 and len(chunk):
                m = PoissonModel(half_life_days=half_life_days).fit(train)
                known = set(m.teams)
                for r in chunk.itertuples():
                    if r.home not in known or r.away not in known:
                        continue
                    p = m.predict(r.home, r.away)
                    row = {"date": r.date, "league": league, "home": r.home, "away": r.away,
                           "hg": r.hg, "ag": r.ag,
                           "m_h": p["home"], "m_d": p["draw"], "m_a": p["away"], "m_over": p["over"]}
                    if not np.isnan([r.ps_h, r.ps_d, r.ps_a]).any():
                        q = devig([r.ps_h, r.ps_d, r.ps_a])
                        row.update(k_h=q[0], k_d=q[1], k_a=q[2], o_h=r.ps_h, o_d=r.ps_d, o_a=r.ps_a)
                    if not np.isnan([r.ps_over, r.ps_under]).any():
                        q = devig([r.ps_over, r.ps_under])
                        row.update(k_over=q[0], o_over=r.ps_over, o_under=r.ps_under)
                    rows.append(row)
            cursor = nxt
    return pd.DataFrame(rows)


def rps_1x2(ph, pd_, pa, hg, ag) -> np.ndarray:
    """Ranked Probability Score (menor = mejor) para resultado 1X2 ordenado L-E-V."""
    out = np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
    y = np.eye(3)[out]
    cp = np.cumsum(np.c_[ph, pd_, pa], axis=1)[:, :2]
    cy = np.cumsum(y, axis=1)[:, :2]
    return ((cp - cy) ** 2).sum(axis=1) / 2


def logloss_1x2(ph, pd_, pa, hg, ag) -> np.ndarray:
    out = np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
    p = np.c_[ph, pd_, pa][np.arange(len(out)), out]
    return -np.log(np.clip(p, 1e-12, 1))
