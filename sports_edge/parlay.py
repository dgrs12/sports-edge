"""Parlays con correlación entre patas (cópula gaussiana, Monte Carlo)."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def nearest_psd(corr: np.ndarray) -> np.ndarray:
    """Asegura que la matriz de correlación sea válida (semidefinida positiva)."""
    c = (corr + corr.T) / 2
    vals, vecs = np.linalg.eigh(c)
    vals = np.clip(vals, 1e-8, None)
    c = vecs @ np.diag(vals) @ vecs.T
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d)


def parlay_prob(probs, corr=None, n_sims: int = 200_000, seed: int = 0) -> float:
    """Probabilidad de que todas las patas ganen, dadas sus probabilidades marginales
    y una matriz de correlación. Sin corr, equivale al producto (independencia)."""
    probs = np.asarray(probs, dtype=float)
    if corr is None:
        return float(np.prod(probs))
    corr = nearest_psd(np.asarray(corr, dtype=float))
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal(np.zeros(len(probs)), corr, size=n_sims)
    wins = z < norm.ppf(probs)
    return float(wins.all(axis=1).mean())


def parlay_ev(probs, decimals, corr=None, **kw) -> dict:
    """EV de un parlay: la casa paga el producto de los momios."""
    payout = float(np.prod(decimals))
    p = parlay_prob(probs, corr, **kw)
    p_indep = float(np.prod(probs))
    return {
        "payout": payout,
        "prob": p,
        "prob_independent": p_indep,
        "ev": p * payout - 1.0,
        "ev_independent": p_indep * payout - 1.0,
    }
