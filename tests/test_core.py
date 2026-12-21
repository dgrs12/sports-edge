import numpy as np
import pandas as pd

from sports_edge.backtest import brier, calibration_table, clv, log_loss, simulate_bets
from sports_edge.elo import Elo
from sports_edge.odds import (american_to_decimal, decimal_to_american, devig,
                              expected_value, kelly_fraction)
from sports_edge.parlay import parlay_ev, parlay_prob
from sports_edge.poisson import PoissonModel


def test_american_roundtrip():
    assert abs(american_to_decimal(150) - 2.5) < 1e-9
    assert abs(american_to_decimal(-200) - 1.5) < 1e-9
    assert abs(decimal_to_american(2.5) - 150) < 1e-9
    assert abs(decimal_to_american(1.5) + 200) < 1e-9


def test_devig_sums_to_one_and_removes_margin():
    odds = [1.90, 1.90]  # margen ~5.3%
    for m in ("proportional", "power"):
        q = devig(odds, m)
        assert abs(q.sum() - 1) < 1e-9
        assert np.allclose(q, 0.5)


def test_ev_and_kelly():
    assert abs(expected_value(0.55, 2.0) - 0.10) < 1e-9
    assert kelly_fraction(0.40, 2.0) == 0.0  # sin valor
    assert kelly_fraction(0.55, 2.0, fraction=1.0) > 0.0


def test_elo_moves_toward_winner():
    e = Elo()
    before = e.win_prob("A", "B")
    e.update("A", "B", 3, 0)
    assert e.win_prob("A", "B") > before


def test_parlay_independent_matches_product():
    p = parlay_prob([0.5, 0.6])
    assert abs(p - 0.30) < 1e-9


def test_parlay_positive_correlation_raises_prob():
    corr = np.array([[1, 0.6], [0.6, 1]])
    p = parlay_prob([0.5, 0.5], corr)
    assert p > 0.30  # más que independiente (0.25)
    r = parlay_ev([0.5, 0.5], [2.0, 2.0], corr)
    assert r["ev"] > r["ev_independent"]


def test_metrics():
    assert brier([1, 0], [1, 0]) == 0
    assert log_loss([0.5, 0.5], [1, 0]) > 0.69
    assert abs(clv(2.0, 1.8) - (2.0 / 1.8 - 1)) < 1e-12
    assert calibration_table([0.1, 0.9], [0, 1], bins=10)


def test_simulate_bets_runs():
    r = simulate_bets([0.6, 0.6, 0.3], [2.0, 2.0, 2.0], [1, 0, 0])
    assert r["bets"] == 2


def _synthetic_league(seed=1, n_rounds=40):
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(8)]
    att = dict(zip(teams, rng.normal(0, 0.3, 8)))
    dfn = dict(zip(teams, rng.normal(0, 0.3, 8)))
    rows, day = [], pd.Timestamp("2022-01-01")
    for _ in range(n_rounds):
        for h in teams:
            a = rng.choice([t for t in teams if t != h])
            lh = np.exp(0.2 + 0.25 + att[h] - dfn[a])
            la = np.exp(0.2 + att[a] - dfn[h])
            rows.append((day, h, a, rng.poisson(lh), rng.poisson(la)))
            day += pd.Timedelta(days=1)
    return pd.DataFrame(rows, columns=["date", "home", "away", "hg", "ag"]), att, dfn


def test_poisson_probabilities_valid_and_learns_strength():
    df, att, dfn = _synthetic_league()
    m = PoissonModel(half_life_days=10_000).fit(df)
    pr = m.predict("T0", "T1")
    assert abs(pr["home"] + pr["draw"] + pr["away"] - 1) < 1e-9
    best = max(att, key=att.get)
    worst = min(att, key=att.get)
    assert m.attack[best] > m.attack[worst]
