"""Modelo de goles tipo Dixon-Coles simplificado para fútbol (1X2, over/under, BTTS)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson


class PoissonModel:
    """Fuerza de ataque/defensa por equipo con decaimiento temporal de los partidos."""

    def __init__(self, half_life_days: float = 365.0, max_goals: int = 10):
        self.half_life_days = half_life_days
        self.max_goals = max_goals
        self.teams: list[str] = []
        self.attack: dict[str, float] = {}
        self.defense: dict[str, float] = {}
        self.home_adv = 0.25
        self.mu = 0.0

    def fit(self, df: pd.DataFrame) -> "PoissonModel":
        """df con columnas: date, home, away, hg, ag."""
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        age = (df["date"].max() - df["date"]).dt.days.to_numpy()
        w = 0.5 ** (age / self.half_life_days)
        self.teams = sorted(set(df["home"]) | set(df["away"]))
        idx = {t: i for i, t in enumerate(self.teams)}
        n = len(self.teams)
        h = df["home"].map(idx).to_numpy()
        a = df["away"].map(idx).to_numpy()
        hg = df["hg"].to_numpy(float)
        ag = df["ag"].to_numpy(float)

        def nll(params):
            att, dfn = params[:n], params[n : 2 * n]
            mu, ha = params[2 * n], params[2 * n + 1]
            lam_h = np.exp(mu + ha + att[h] - dfn[a])
            lam_a = np.exp(mu + att[a] - dfn[h])
            ll = w * (poisson.logpmf(hg, lam_h) + poisson.logpmf(ag, lam_a))
            # regularización suave: equipos con pocos datos tienden al promedio
            reg = 0.01 * (np.sum(att**2) + np.sum(dfn**2))
            return -ll.sum() + reg

        x0 = np.zeros(2 * n + 2)
        x0[2 * n] = np.log(max(hg.mean(), 0.1))
        res = minimize(nll, x0, method="L-BFGS-B")
        p = res.x
        self.attack = {t: p[i] for t, i in idx.items()}
        self.defense = {t: p[n + i] for t, i in idx.items()}
        self.mu, self.home_adv = p[2 * n], p[2 * n + 1]
        return self

    def score_matrix(self, home: str, away: str) -> np.ndarray:
        lam_h = np.exp(self.mu + self.home_adv + self.attack.get(home, 0) - self.defense.get(away, 0))
        lam_a = np.exp(self.mu + self.attack.get(away, 0) - self.defense.get(home, 0))
        g = np.arange(self.max_goals + 1)
        m = np.outer(poisson.pmf(g, lam_h), poisson.pmf(g, lam_a))
        return m / m.sum()

    def predict(self, home: str, away: str, line: float = 2.5) -> dict:
        m = self.score_matrix(home, away)
        i, j = np.indices(m.shape)
        return {
            "home": float(m[i > j].sum()),
            "draw": float(m[i == j].sum()),
            "away": float(m[i < j].sum()),
            "over": float(m[(i + j) > line].sum()),
            "under": float(m[(i + j) < line].sum()),
            "btts": float(m[(i > 0) & (j > 0)].sum()),
        }
