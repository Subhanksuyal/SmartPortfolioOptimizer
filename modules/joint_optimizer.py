import numpy as np

from itertools import product
from scipy.optimize import minimize, linprog

from config import TRANSACTION_COST_RATE

from modules.transaction_costs import (
    rebalance_after_cost
)


RISK_AVERSION = 5.0

MIN_WEIGHT = 0.10

MAX_WEIGHT = 0.70


def optimize_joint_portfolio(
    current_holdings,
    expected_returns,
    covariance,
    cost_rate=TRANSACTION_COST_RATE,
    risk_aversion=RISK_AVERSION,
    min_weight=MIN_WEIGHT,
    max_weight=MAX_WEIGHT
):

    current_holdings = np.asarray(
        current_holdings, dtype=float
    )

    mu = np.asarray(
        expected_returns, dtype=float
    )

    covariance = np.asarray(
        covariance, dtype=float
    )

    covariance = (
        covariance + covariance.T
    ) / 2

    n = len(current_holdings)

    wealth = current_holdings.sum()

    assert wealth > 0

    assert np.all(current_holdings >= 0)

    assert mu.shape == (n,)

    assert covariance.shape == (n, n)

    assert np.linalg.eigvalsh(
        covariance
    ).min() >= -1e-10

    assert 0 <= cost_rate < 1

    assert risk_aversion > 0

    assert 0 <= min_weight <= max_weight <= 1

    assert n * min_weight <= 1

    assert n * max_weight >= 1

    current = current_holdings / wealth

    ones = np.ones(n)

    identity = np.eye(n)

    best_x = None

    best_objective = np.inf


    def objective(x):

        risk = (
            risk_aversion / 2
            * x @ covariance @ x
        )

        expected_return = mu @ x

        fee_fraction = (
            cost_rate
            * np.abs(x - current).sum()
        )

        return (
            risk - expected_return + fee_fraction
        )


    # Include the no-trade alternative

    if (
        np.all(current >= min_weight)
        and np.all(current <= max_weight)
    ):

        best_x = current.copy()

        best_objective = objective(current)


    # Enumerate buying and selling directions

    for direction in product(
        [-1.0, 1.0],
        repeat=n
    ):

        signs = np.asarray(direction)

        # All-buy or all-sell regions only allow
        # no trading in a self-financing portfolio.

        if np.all(signs == 1) or np.all(signs == -1):

            continue


        # Exact transaction-cost budget constraint

        A_eq = (
            ones + cost_rate * signs
        ).reshape(1, -1)

        b_eq = np.array([
            1 + cost_rate * signs @ current
        ])


        # Weight limits and trade directions

        A_ub = np.vstack([

            min_weight * ones - identity,

            identity - max_weight * ones,

            -np.diag(signs)

        ])

        b_ub = np.concatenate([

            np.zeros(2 * n),

            -signs * current

        ])


        feasible = linprog(
            c=np.zeros(n),
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=[(0, 1)] * n,
            method="highs"
        )

        if feasible.status == 2:

            continue

        if not feasible.success:

            raise RuntimeError(feasible.message)


        def region_objective(x):

            fee_fraction = (
                cost_rate
                * signs @ (x - current)
            )

            return (
                risk_aversion / 2
                * x @ covariance @ x
                - mu @ x
                + fee_fraction
            )


        def gradient(x):

            return (
                risk_aversion * covariance @ x
                - mu
                + cost_rate * signs
            )


        constraints = [

            {
                "type": "eq",

                "fun":
                    lambda x: A_eq @ x - b_eq,

                "jac":
                    lambda x: A_eq
            },

            {
                "type": "ineq",

                "fun":
                    lambda x: b_ub - A_ub @ x,

                "jac":
                    lambda x: -A_ub
            }

        ]


        result = minimize(
            region_objective,
            feasible.x,
            jac=gradient,
            method="SLSQP",
            bounds=[(0, 1)] * n,
            constraints=constraints,
            options={
                "ftol": 1e-12,
                "maxiter": 500
            }
        )

        if not result.success:

            raise RuntimeError(
                result.message
            )

        candidate = result.x

        assert np.allclose(
            A_eq @ candidate,
            b_eq,
            atol=1e-8
        )

        assert np.all(
            A_ub @ candidate <= b_ub + 1e-8
        )

        candidate_objective = objective(
            candidate
        )

        if candidate_objective < best_objective:

            best_x = candidate.copy()

            best_objective = candidate_objective


    if best_x is None:

        raise RuntimeError(
            "No feasible joint solution found"
        )


    target_weights = best_x / best_x.sum()

    final, buy, sell, fee = (
        rebalance_after_cost(
            current_holdings,
            target_weights,
            cost_rate
        )
    )

    final_weights = final / final.sum()

    assert np.allclose(
        final / wealth,
        best_x,
        atol=1e-7
    )

    assert np.isclose(
        final.sum() + fee,
        wealth,
        rtol=0,
        atol=1e-6
    )

    assert np.isclose(
        sell - buy,
        fee,
        atol=1e-6
    )

    assert np.all(
        final_weights >= min_weight - 1e-7
    )

    assert np.all(
        final_weights <= max_weight + 1e-7
    )

    assert np.isclose(
        final_weights.sum(),
        1
    )

    return (
        final,
        buy,
        sell,
        fee,
        best_objective
    )


if __name__ == "__main__":

    current = np.array([
        50000, 30000, 20000
    ], dtype=float)

    expected_returns = np.array([
        0.010,
        0.008,
        0.004
    ])

    covariance = np.array([

        [0.0025, 0.0002, 0.0001],

        [0.0002, 0.0018, 0.0001],

        [0.0001, 0.0001, 0.0003]

    ])

    final, buy, sell, fee, loss = (
        optimize_joint_portfolio(
            current,
            expected_returns,
            covariance
        )
    )

    print("\n--- Joint Portfolio Optimisation ---")

    print("Initial Wealth:", current.sum())

    print("Initial Weights (%):",
          (current / current.sum() * 100).round(2))

    print("Optimised Weights (%):",
          (final / final.sum() * 100).round(2))

    print("Final Holdings:", final.round(2))

    print("Buy Value:", round(buy, 2))

    print("Sell Value:", round(sell, 2))

    print("Transaction Fees:", round(fee, 2))

    print("Remaining Wealth:",
          round(final.sum(), 2))

    print("Objective Value:", round(loss, 8))


    zero_final, _, _, zero_fee, _ = (
        optimize_joint_portfolio(
            current,
            expected_returns,
            covariance,
            cost_rate=0
        )
    )


    # Conventional mean-variance reference

    reference = minimize(

        lambda w:
            RISK_AVERSION / 2
            * w @ covariance @ w
            - expected_returns @ w,

        np.ones(3) / 3,

        method="SLSQP",

        bounds=[
            (MIN_WEIGHT, MAX_WEIGHT)
        ] * 3,

        constraints=[{
            "type": "eq",
            "fun": lambda w: w.sum() - 1
        }],

        options={"ftol": 1e-12}

    )

    assert reference.success

    assert np.isclose(zero_fee, 0)

    assert np.isclose(
        zero_final.sum(),
        current.sum()
    )

    assert np.allclose(
        zero_final / zero_final.sum(),
        reference.x,
        atol=1e-4
    )

    print("\nZero-Cost Validation Passed!")

    no_trade_weights = current / current.sum()

    no_trade_objective = (
        RISK_AVERSION / 2
        * no_trade_weights
        @ covariance
        @ no_trade_weights
        - expected_returns @ no_trade_weights
    )

    assert loss <= no_trade_objective + 1e-9

    print("Objective Improvement Validation Passed!")

    print("Budget and Weight Validation Passed!")

    print("\nJoint Optimisation Validation Passed!")