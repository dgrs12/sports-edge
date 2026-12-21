"""Utilidades de momios: conversión, quitar el margen (vig), EV y Kelly."""
from __future__ import annotations

import numpy as np


def american_to_decimal(american: float) -> float:
    if american == 0:
        raise ValueError("momio americano no puede ser 0")
    return 1 + american / 100 if american > 0 else 1 + 100 / abs(american)


def decimal_to_american(decimal: float) -> float:
    if decimal <= 1:
        raise ValueError("momio decimal debe ser > 1")
    return (decimal - 1) * 100 if decimal >= 2 else -100 / (decimal - 1)


def implied_prob(decimal: float) -> float:
    """Probabilidad implícita (incluye margen de la casa)."""
    return 1.0 / decimal


def devig(decimals, method: str = "power") -> np.ndarray:
    """Quita el margen de una lista de momios decimales de un mismo mercado.

    - "proportional": normaliza las probabilidades implícitas.
    - "power": busca k tal que sum(p_i**k) = 1. Maneja mejor el sesgo favorito/underdog.
    """
    p = 1.0 / np.asarray(decimals, dtype=float)
    if method == "proportional":
        return p / p.sum()
    if method == "power":
        lo, hi = 1e-6, 50.0
        for _ in range(200):
            mid = (lo + hi) / 2
            if (p**mid).sum() > 1:
                lo = mid
            else:
                hi = mid
        q = p ** ((lo + hi) / 2)
        return q / q.sum()
    raise ValueError(f"método desconocido: {method}")


def expected_value(prob: float, decimal: float) -> float:
    """EV por unidad apostada: prob*(dec-1) - (1-prob)."""
    return prob * decimal - 1.0


def kelly_fraction(prob: float, decimal: float, fraction: float = 0.25) -> float:
    """Fracción de bankroll de Kelly (fraccionado). 0 si no hay valor."""
    b = decimal - 1.0
    f = (b * prob - (1 - prob)) / b
    return max(0.0, f) * fraction
