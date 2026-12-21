import numpy as np
from config import TRANSACTION_COST_RATE
from scipy.optimize import minimize_scalar
from config import COST_PENALTY


def calculate_transaction_cost(
    current_holdings,
    desired_holdings,
    cost_rate=TRANSACTION_COST_RATE
):

    current_holdings = np.asarray(current_holdings)
    desired_holdings = np.asarray(desired_holdings)

    trades = desired_holdings - current_holdings

    buy_value = np.maximum(trades, 0).sum()

    sell_value = np.maximum(-trades, 0).sum()

    total_traded_value = buy_value + sell_value

    trading_cost = total_traded_value * cost_rate

    return buy_value, sell_value, trading_cost


def rebalance_after_cost(
    current_holdings,
    target_weights,
    cost_rate=TRANSACTION_COST_RATE
):

    current_holdings = np.asarray(
        current_holdings, dtype=float
    )

    target_weights = np.asarray(
        target_weights, dtype=float
    )

    assert np.all(current_holdings >= 0)
    assert np.all(target_weights >= 0)
    assert np.isclose(target_weights.sum(), 1)
    assert 0 <= cost_rate < 1

    gross_wealth = current_holdings.sum()

    low = 0.0
    high = gross_wealth

    for _ in range(60):

        mid = (low + high) / 2

        desired_holdings = mid * target_weights

        _, _, cost = calculate_transaction_cost(
            current_holdings,
            desired_holdings,
            cost_rate
        )

        if mid + cost > gross_wealth:
            high = mid
        else:
            low = mid

    net_wealth = (low + high) / 2

    final_holdings = net_wealth * target_weights

    buy, sell, cost = calculate_transaction_cost(
        current_holdings,
        final_holdings,
        cost_rate
    )

    assert np.isclose(
        final_holdings.sum() + cost,
        gross_wealth,
        rtol=0,
        atol=1e-6
    )

    return final_holdings, buy, sell, cost

def optimize_rebalancing_intensity(
    current_holdings,
    target_weights,
    cost_rate=TRANSACTION_COST_RATE,
    penalty=COST_PENALTY
):

    current_holdings = np.asarray(
        current_holdings, dtype=float
    )

    target_weights = np.asarray(
        target_weights, dtype=float
    )

    wealth = current_holdings.sum()

    assert wealth > 0
    assert penalty >= 0

    current_weights = current_holdings / wealth

    def evaluate(alpha):

        if alpha == 0:
            return current_holdings.copy(), 0.0, 0.0, 0.0

        adjusted_weights = (
            current_weights
            + alpha * (target_weights - current_weights)
        )

        return rebalance_after_cost(
            current_holdings,
            adjusted_weights,
            cost_rate
        )

    def objective(alpha):

        final, _, _, fee = evaluate(alpha)

        final_weights = final / final.sum()

        residual_drift = (
            np.abs(final_weights - target_weights).sum()
            / 2
        )

        return (
            residual_drift ** 2
            + penalty * fee / wealth
        )

    result = minimize_scalar(
        objective,
        bounds=(0, 1),
        method="bounded",
        options={"xatol": 1e-7}
    )

    if not result.success:
        raise RuntimeError(result.message)

    candidates = [0.0, result.x, 1.0]

    best_alpha = min(
        candidates,
        key=objective
    )

    final, buy, sell, fee = evaluate(best_alpha)

    return final, buy, sell, fee, best_alpha


if __name__ == "__main__":

    current = [70000, 30000]

    target = [0.6, 0.4]

    final, buy, sell, cost = rebalance_after_cost(
        current,
        target
    )

    print("Initial Wealth:", sum(current))

    print("Buy Value:", round(buy, 2))

    print("Sell Value:", round(sell, 2))

    print("Transaction Cost:", round(cost, 2))

    print("Final Holdings:", final.round(2))

    print("Remaining Wealth:", round(final.sum(), 2))

    print("Final Allocation (%):",
          (final / final.sum() * 100).round(2))

if __name__ == "__main__":

    final, buy, sell, fee, alpha = (
        optimize_rebalancing_intensity(
            [70000, 30000],
            [0.6, 0.4]
        )
    )

    print("\n--- Cost-Aware Rebalancing ---")

    print("Rebalancing Intensity (%):",
          round(alpha * 100, 2))

    print("Final Holdings:", final.round(2))

    print("Transaction Cost:", round(fee, 2))

    print("Final Weights (%):",
          (final / final.sum() * 100).round(2))