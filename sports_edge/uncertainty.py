"""Modelo con incertidumbre: ensamble de Poisson ajustados con bootstrap y distintas memorias.

Cada miembro ve una muestra distinta de partidos (bootstrap) y usa una "vida media" distinta
(qué tan rápido se olvidan los partidos viejos). La dispersión entre miembros mide cuánto
no sabe el modelo: pocos datos, equipo recién ascendido, rachas ambiguas, etc.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .poisson import PoissonModel


class EnsembleModel:
    def __init__(self, k: int = 20, half_lives=(180.0, 365.0, 730.0), seed: int = 0, xg_weight: float = 0.0):
        self.k, self.half_lives, self.seed, self.xg_weight = k, half_lives, seed, xg_weight
        self.members: list[PoissonModel] = []

    def fit(self, df: pd.DataFrame) -> "EnsembleModel":
        rng = np.random.default_rng(self.seed)
        self.members = []
        ref = pd.to_datetime(df["date"]).max()
        for i in range(self.k):
            sample = df.iloc[rng.integers(0, len(df), len(df))].copy()
            # el decaimiento se mide contra la fecha más reciente real, no la del remuestreo
            sample.loc[sample.index[0], "date"] = ref
            m = PoissonModel(half_life_days=self.half_lives[i % len(self.half_lives)], xg_weight=self.xg_weight)
            self.members.append(m.fit(sample))
        return self

    @property
    def teams(self) -> set:
        return set.intersection(*[set(m.teams) for m in self.members])

    def predict(self, home: str, away: str, line: float = 2.5) -> dict:
        preds = [m.predict(home, away, line) for m in self.members]
        out = {}
        for key in ("home", "draw", "away", "over", "under", "btts", "xg_home", "xg_away"):
            v = np.array([p[key] for p in preds])
            out[key] = float(v.mean())
            out[key + "_sd"] = float(v.std(ddof=1))
        return out


def conservative(p: float, sd: float, z: float = 1.0) -> float:
    """Probabilidad pesimista: media menos z desviaciones."""
    return max(0.0, p - z * sd)
