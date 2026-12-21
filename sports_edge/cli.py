"""CLI: sports-edge ev|devig|parlay|backtest"""
from __future__ import annotations

import argparse

import numpy as np

from .odds import devig, expected_value, kelly_fraction
from .parlay import parlay_ev


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="sports-edge")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ev", help="EV y Kelly de una apuesta")
    p.add_argument("--prob", type=float, required=True, help="tu probabilidad estimada (0-1)")
    p.add_argument("--odds", type=float, required=True, help="momio decimal")

    p = sub.add_parser("devig", help="quita el margen de un mercado")
    p.add_argument("odds", type=float, nargs="+", help="momios decimales de todas las opciones")

    p = sub.add_parser("parlay", help="EV de un parlay con correlación entre patas")
    p.add_argument("--probs", type=float, nargs="+", required=True)
    p.add_argument("--odds", type=float, nargs="+", required=True)
    p.add_argument("--rho", type=float, default=0.0, help="correlación entre todas las patas")

    p = sub.add_parser("backtest", help="ajusta Poisson a un CSV de football-data y reporta calidad")
    p.add_argument("csv")

    a = ap.parse_args(argv)
    if a.cmd == "ev":
        print(f"EV: {expected_value(a.prob, a.odds):+.2%} | Kelly 1/4: {kelly_fraction(a.prob, a.odds):.2%} del bankroll")
    elif a.cmd == "devig":
        for o, q in zip(a.odds, devig(a.odds)):
            print(f"momio {o:.2f} -> prob justa {q:.2%}")
    elif a.cmd == "parlay":
        n = len(a.probs)
        corr = np.full((n, n), a.rho)
        np.fill_diagonal(corr, 1.0)
        r = parlay_ev(a.probs, a.odds, corr)
        print(f"pago x{r['payout']:.2f} | prob real {r['prob']:.2%} (indep. {r['prob_independent']:.2%})")
        print(f"EV {r['ev']:+.2%} (si fueran independientes: {r['ev_independent']:+.2%})")
    elif a.cmd == "backtest":
        from .backtest import brier
        from .data import load_football_data
        from .poisson import PoissonModel

        df = load_football_data(a.csv)
        cut = int(len(df) * 0.8)
        train, test = df.iloc[:cut], df.iloc[cut:]
        model = PoissonModel().fit(train)
        known = set(model.teams)
        ps, ys = [], []
        for r in test.itertuples():
            if r.home in known and r.away in known:
                pr = model.predict(r.home, r.away)
                ps.append(pr["home"])
                ys.append(1.0 if r.hg > r.ag else 0.0)
        print(f"{len(ps)} partidos de prueba | Brier (gana local): {brier(ps, ys):.4f}")


if __name__ == "__main__":
    main()
