import unittest
from itertools import product

import numpy as np
import pandas as pd
from build import ROOT, STOCK, allocate, expected_served
from scipy.stats import binom


class AssortmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = pd.read_csv(ROOT / "results/fit.csv")
        cls.costs = pd.read_csv(ROOT / "results/costs.csv")
        cls.plans = pd.read_csv(ROOT / "results/allocation.csv")

    def test_lab_and_splits(self):
        lab = pd.read_csv(ROOT / "data/lab.csv")
        self.assertEqual(lab.records.tolist(), [1034, 1081, 1168, 799, 676, 913, 752, 1127, 614])
        self.assertTrue(self.fit.training.eq(3265).all())
        self.assertTrue(self.fit.holdout.eq(817).all())
        self.assertTrue(self.fit.init_mean_ari.between(-1, 1).all())

    def test_fill_expectation(self):
        for p, q in product([0, 0.27, 0.68, 1], [0, 2, 7, 10, 14]):
            x = np.arange(11)
            exact = np.dot(np.minimum(q, x), binom.pmf(x, 10, p))
            self.assertAlmostEqual(expected_served(q, 10, p), exact)

    def test_optimal_integer_buy(self):
        counts = np.array([40, 25, 35])
        stock = allocate(counts, 2000, 100, "Service first")
        combos = np.array(
            [[100 * i, 100 * j, 100 * (20 - i - j)] for i in range(1, 19) for j in range(1, 20 - i)]
        )
        self.assertAlmostEqual(
            expected_served(stock, 2000, counts / 100).sum(),
            expected_served(combos, 2000, counts / 100).sum(axis=1).max(),
        )

    def test_inventory_balances(self):
        p = self.plans
        self.assertTrue((p.stock % p.pack == 0).all() and (p.stock >= p.pack).all())
        self.assertTrue(
            p.groupby(["requests", "sizes", "pack", "policy"]).stock.sum().eq(STOCK).all()
        )
        self.assertLess((p.stock - p.served - p.surplus).abs().max(), 1e-6)
        self.assertLess((p.expected - p.served - p.shortage).abs().max(), 1e-6)

    def test_cost_balance(self):
        c = self.costs
        self.assertEqual(len(c), 360)
        self.assertLess(
            (c.cost - c.setup_cost - c.imbalance_cost - c.review_cost).abs().max(), 0.021
        )
        self.assertTrue(c.fill_pct.between(0, 100).all())

    def test_scenario_reversal(self):
        best = self.costs.query(
            "requests==2000 and pack==50 and policy=='Service first' and cost_rank==1"
        ).set_index("scenario")
        self.assertEqual(best.loc["Base", "sizes"], 4)
        self.assertEqual(best.loc["Low setup cost", "sizes"], 7)
        self.assertAlmostEqual(best.loc["Base", "cost"], 16054.03)
