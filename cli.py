"""Population Stability Index CLI.

    python cli.py --demo
    python cli.py --expected base.csv --actual current.csv --column score --numeric --bins 10
    python cli.py --expected base.csv --actual current.csv --column region
"""
from __future__ import annotations

import argparse
import csv

from psi import psi_categorical, psi_numeric


def _col(path, column):
    out = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out.append(row[column])
    return out


def _print(res, title):
    print(f"=== {title} ===")
    print(f"  {'bin':28} {'expected%':>10} {'actual%':>9} {'contrib':>9}")
    for b in res.bins:
        print(f"  {b.label:28} {b.expected_pct:>9.1%} {b.actual_pct:>8.1%} {b.contribution:>9.4f}")
    print(f"\n  PSI: {res.psi:.4f}  ({res.strength})\n")


def _demo():
    base = list(range(2000))
    stable = list(range(2000))
    drifted = [int(x * 1.4) for x in range(2000)]
    _print(psi_numeric(base, stable, 10), "Score PSI -- no drift")
    _print(psi_numeric(base, drifted, 10), "Score PSI -- population shifted right")
    _print(psi_categorical(["A", "B", "C"] * 300, ["A"] * 400 + ["B"] * 300 + ["C"] * 200),
           "Feature CSI -- category mix changed")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Population Stability Index (PSI/CSI)")
    parser.add_argument("--expected", help="baseline CSV")
    parser.add_argument("--actual", help="current CSV")
    parser.add_argument("--column", help="column to compare")
    parser.add_argument("--numeric", action="store_true")
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args(argv)

    if args.demo:
        _demo()
        return
    if args.expected and args.actual and args.column:
        e = _col(args.expected, args.column)
        a = _col(args.actual, args.column)
        if args.numeric:
            res = psi_numeric([float(x) for x in e], [float(x) for x in a], args.bins)
        else:
            res = psi_categorical(e, a)
        _print(res, f"PSI for {args.column}")
        return
    parser.print_help()


if __name__ == "__main__":
    main()
