import unittest
import numpy as np
import pandas as pd

from pathlib import Path

from modules.smart_sip import smart_sip_allocate
from modules.transaction_costs import rebalance_after_cost
from modules.joint_optimizer import optimize_joint_portfolio
from modules.investor_profile import generate_portfolio_plan

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

ASSETS = [
    "NIFTYBEES.NS",
    "GOLDBEES.NS",
    "GILT5YBEES.NS"
]


class TestPortfolioSystem(unittest.TestCase):

    def test_price_data(self):

        prices = pd.read_csv(
            DATA_DIR / "portfolio_aligned.csv",
            index_col="Date",
            parse_dates=True
        )

        self.assertTrue(prices.index.is_unique)

        self.assertTrue(
            prices.index.is_monotonic_increasing
        )

        self.assertTrue(
            prices[ASSETS].notna().all().all()
        )

        self.assertTrue(
            (prices[ASSETS] > 0).all().all()
        )


    def test_portfolio_weights(self):

        weights = pd.read_csv(
            DATA_DIR / "portfolio_weights.csv",
            index_col="Asset"
        )

        self.assertTrue(
            np.allclose(
                weights.sum(axis=0),
                1
            )
        )

        self.assertTrue(
            (weights >= -1e-8).all().all()
        )


    def test_smart_sip(self):

        allocation = smart_sip_allocate(
            [7000, 3000],
            [0.6, 0.4],
            2000
        )

        self.assertTrue(
            np.allclose(allocation, [200, 1800])
        )

        self.assertAlmostEqual(
            allocation.sum(), 2000
        )


    def test_zero_sip(self):

        allocation = smart_sip_allocate(
            [7000, 3000],
            [0.6, 0.4],
            0
        )

        self.assertTrue(
            np.allclose(allocation, [0, 0])
        )


    def test_transaction_cost(self):

        final, buy, sell, fee = (
            rebalance_after_cost(
                [70000, 30000],
                [0.6, 0.4],
                0.001
            )
        )

        self.assertAlmostEqual(
            final.sum() + fee,
            100000,
            places=5
        )

        self.assertAlmostEqual(
            sell - buy,
            fee,
            places=5
        )

        self.assertTrue(
            np.allclose(
                final / final.sum(),
                [0.6, 0.4]
            )
        )


    def test_joint_optimizer(self):

        final, buy, sell, fee, loss = (
            optimize_joint_portfolio(
                [50000, 30000, 20000],
                [0.010, 0.008, 0.004],
                np.array([
                    [0.0025, 0.0002, 0.0001],
                    [0.0002, 0.0018, 0.0001],
                    [0.0001, 0.0001, 0.0003]
                ])
            )
        )

        self.assertAlmostEqual(
            final.sum() + fee,
            100000,
            places=5
        )

        self.assertTrue(
            np.isclose(
                (final / final.sum()).sum(),
                1
            )
        )


    def test_adaptive_weights(self):

        weights = pd.read_csv(
            DATA_DIR /
            "adaptive_portfolio_weights.csv",
            parse_dates=[
                "Execution Date",
                "Decision Date"
            ]
        )

        self.assertTrue(
            np.allclose(
                weights[ASSETS].sum(axis=1),
                1
            )
        )

        self.assertTrue(
            (
                weights["Decision Date"]
                < weights["Execution Date"]
            ).all()
        )

        self.assertFalse(
            weights.duplicated(
                ["Execution Date", "Strategy"]
            ).any()
        )


    def test_shap_additivity(self):

        values = pd.read_csv(
            DATA_DIR / "shap_values.csv"
        )

        shap_columns = [
            column
            for column in values.columns
            if column.startswith("SHAP ")
        ]

        self.assertTrue(len(shap_columns) > 0)

        reconstructed = (
            values["Base Volatility (%)"]
            + values[shap_columns].sum(axis=1)
        )

        self.assertTrue(
            np.allclose(
                reconstructed,
                values["Predicted Volatility (%)"],
                rtol=1e-6,
                atol=1e-5
            )
        )


    def test_walkforward_timing(self):

        trades = pd.read_csv(
            DATA_DIR /
            "joint_walkforward_trade_log.csv",
            parse_dates=[
                "Execution Date",
                "Decision Date",
                "Training End"
            ]
        )

        self.assertTrue(
            (
                trades["Training End"]
                <= trades["Decision Date"]
            ).all()
        )

        self.assertTrue(
            (
                trades["Decision Date"]
                < trades["Execution Date"]
            ).all()
        )


    def test_walkforward_accounting(self):

        trades = pd.read_csv(
            DATA_DIR /
            "joint_walkforward_trade_log.csv"
        )

        reconstructed = (
            trades["Post-Trade Wealth"]
            + trades["Transaction Fee"]
        )

        self.assertTrue(
            np.allclose(
                reconstructed,
                trades["Pre-Trade Wealth"],
                atol=1e-6,
                rtol=0
            )
        )


    def test_backtesting_results(self):

        results = pd.read_csv(
            DATA_DIR / "joint_walkforward_results.csv"
        )

        wealth = pd.read_csv(
            DATA_DIR / "joint_walkforward_wealth.csv",
            index_col=0
        )

        for _, row in results.iterrows():

            strategy = row["Strategy"]

            self.assertAlmostEqual(
                wealth[strategy].iloc[-1],
                row["Final Wealth"],
                places=5
            )

        self.assertTrue(
            np.allclose(
                wealth.iloc[0],
                100000
            )
        )


    def test_risk_metrics(self):

        risks = pd.read_csv(
            DATA_DIR / "advanced_risk_results.csv"
        )

        self.assertTrue(
            (
                risks["CVaR 95 (%)"]
                >= risks["VaR 95 (%)"] - 1e-8
            ).all()
        )

        self.assertTrue(
            (
                risks["CVaR 99 (%)"]
                >= risks["VaR 99 (%)"] - 1e-8
            ).all()
        )


    def test_stress_testing(self):

        stress = pd.read_csv(
            DATA_DIR /
            "hypothetical_stress_results.csv"
        )

        expected_wealth = (
            100000
            * (
                1 + stress["Stress Return (%)"] / 100
            )
        )

        self.assertTrue(
            np.allclose(
                expected_wealth,
                stress["Stressed Wealth"]
            )
        )


    def test_investor_profiles(self):

        for profile in [
            "Conservative",
            "Balanced",
            "Aggressive"
        ]:

            with self.subTest(profile=profile):

                allocation, summary = (
                    generate_portfolio_plan(
                        [45000, 35000, 20000],
                        2000,
                        profile
                    )
                )

                self.assertAlmostEqual(
                    summary["Joint Portfolio Wealth"]
                    + summary["Total Joint Fees"],
                    summary["Total Capital"],
                    places=5
                )

                self.assertAlmostEqual(
                    allocation[
                        "Joint Weight (%)"
                    ].sum(),
                    100,
                    places=5
                )


if __name__ == "__main__":

    unittest.main(verbosity=2)