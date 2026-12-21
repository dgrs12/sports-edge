"""Métricas de calidad y backtest de apuestas."""
from __future__ import annotations

import numpy as np


def brier(probs, outcomes) -> float:
    p, y = np.asarray(probs, float), np.asarray(outcomes, float)
    return float(np.mean((p - y) ** 2))


def log_loss(probs, outcomes, eps: float = 1e-12) -> float:
    p = np.clip(np.asarray(probs, float), eps, 1 - eps)
    y = np.asarray(outcomes, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration_table(probs, outcomes, bins: int = 10):
    """Devuelve [(prob_media_predicha, frecuencia_real, n)] por bin."""
    p, y = np.asarray(probs, float), np.asarray(outcomes, float)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            out.append((float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    return out


def clv(taken_decimal, closing_decimal) -> float:
    """Closing line value: >0 significa que tomaste mejor precio que el cierre."""
    return float(taken_decimal / closing_decimal - 1.0)


def simulate_bets(probs, decimals, outcomes, min_edge: float = 0.03, kelly: float = 0.25, bankroll: float = 100.0):
    """Apuesta solo si EV >= min_edge, con Kelly fraccionado. Devuelve resumen."""
    from .odds import expected_value, kelly_fraction

    bank, staked, n = bankroll, 0.0, 0
    curve = [bank]
    for p, d, y in zip(probs, decimals, outcomes):
        if expected_value(p, d) < min_edge:
            curve.append(bank)
            continue
        stake = bank * kelly_fraction(p, d, kelly)
        if stake <= 0:
            curve.append(bank)
            continue
        bank += stake * (d - 1) if y else -stake
        staked += stake
        n += 1
        curve.append(bank)
    return {
        "bets": n,
        "final_bankroll": bank,
        "roi_on_staked": (bank - bankroll) / staked if staked else 0.0,
        "curve": curve,
    }
