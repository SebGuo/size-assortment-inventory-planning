"""Optimise complete packs using training mix. Stress-test against the held-out mix."""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from render import render
from scipy.stats import binom

ROOT = Path(__file__).resolve().parent
STOCK = 2000


def expected_served(q, n, p):
    # For binomial X, E[min(X,q)] = E[X * 1(X <= q)] + q * P(X>q).
    return n * p * binom.cdf(q - 1, n - 1, p) + q * binom.sf(q, n, p)


def allocate(counts, n, pack, policy):
    total = STOCK // pack
    k = len(counts)
    if STOCK % pack or total < k:
        raise ValueError("Require at least one full pack for each band")
    if policy == "Equal":
        # Allocate the integer remainder to bands with the highest training frequency.
        lots = np.full(k, total // k, dtype=int)
        lots[np.argsort(-counts, kind="stable")[: total % k]] += 1
        return lots * pack
    p = counts / counts.sum()
    # Marginal expected fills diminish with stock. Each extra pack has the same size.
    # After one pack per band, allocate the largest remaining marginal gains.
    stocks = np.arange(total + 1)[:, None] * pack
    served = expected_served(stocks, n, p)
    gains = np.diff(served, axis=0)
    lots = np.ones(k, dtype=int)
    for _ in range(total - k):
        j = np.argmax(gains[lots, np.arange(k)])
        lots[j] += 1
    return lots * pack


def plans(frame):
    for k, g in frame.groupby("sizes"):
        g = g.sort_values("band")
        train = g.training.to_numpy()
        mix = g.validation.to_numpy() / g.validation.sum()
        for demand in [1600, 2000, 2400]:
            for pack in [25, 50, 100]:
                for policy in ["Service first", "Equal"]:
                    stock = allocate(train, demand, pack, policy)
                    fill = expected_served(stock, demand, mix)
                    for j, r in enumerate(g.itertuples()):
                        yield {
                            "sizes": k,
                            "band": r.band,
                            "requests": demand,
                            "pack": pack,
                            "policy": policy,
                            "stock": stock[j],
                            "expected": demand * mix[j],
                            "served": fill[j],
                            "shortage": max(0, demand * mix[j] - fill[j]),
                            "surplus": max(0, stock[j] - fill[j]),
                            "exception_rate": r.exceptions / r.validation,
                        }


def main():
    con = sqlite3.connect(":memory:")
    for name in ["bands", "assumptions", "stability"]:
        pd.read_csv(ROOT / f"data/{name}.csv").to_sql(name, con, index=False)
    allocation = pd.DataFrame(plans(pd.read_csv(ROOT / "data/bands.csv")))
    allocation.to_sql("allocation", con, index=False)
    allocation.to_csv(ROOT / "results/allocation.csv", index=False, float_format="%.8f")
    for name in ["fit", "costs"]:
        r = pd.read_sql((ROOT / f"sql/{name}.sql").read_text(), con)
        r.to_csv(ROOT / f"results/{name}.csv", index=False)
    render()


if __name__ == "__main__":
    main()
