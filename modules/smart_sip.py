import numpy as np


def smart_sip_allocate(
    current_holdings,
    target_weights,
    sip_amount
):

    current_holdings = np.asarray(
        current_holdings, dtype=float
    )

    target_weights = np.asarray(
        target_weights, dtype=float
    )

    assert current_holdings.ndim == target_weights.ndim == 1
    assert len(current_holdings) == len(target_weights) > 0
    assert np.isfinite(current_holdings).all()
    assert np.isfinite(target_weights).all()
    assert np.isfinite(sip_amount)
    assert np.all(current_holdings >= 0)
    assert np.all(target_weights >= 0)
    assert np.isclose(target_weights.sum(), 1)
    assert sip_amount >= 0

    if sip_amount == 0:
        return np.zeros_like(current_holdings)

    new_wealth = current_holdings.sum() + sip_amount

    target_holdings = new_wealth * target_weights

    desired_allocation = target_holdings - current_holdings

    sorted_values = np.sort(desired_allocation)[::-1]

    cumulative = np.cumsum(sorted_values) - sip_amount

    positions = np.arange(1, len(sorted_values) + 1)

    valid = sorted_values - cumulative / positions > 0

    rho = np.where(valid)[0][-1]

    theta = cumulative[rho] / (rho + 1)

    allocation = np.maximum(
        desired_allocation - theta,
        0
    )

    assert np.all(allocation >= 0)
    assert np.isclose(allocation.sum(), sip_amount)

    return allocation


def run_tests():

    test_cases = [
        ("Exact Rebalancing", [7000, 3000], [0.6, 0.4], 2000),

        ("Insufficient SIP", [8000, 2000], [0.6, 0.4], 1000),

        ("Three Assets", [40000, 35000, 25000],
         [1/3, 1/3, 1/3], 20000),

        ("Zero SIP", [7000, 3000], [0.6, 0.4], 0)
    ]

    for name, holdings, target, sip in test_cases:

        current = np.array(holdings, dtype=float)

        target = np.array(target, dtype=float)

        normal_allocation = target * sip

        smart_allocation = smart_sip_allocate(
            current,
            target,
            sip
        )

        normal_final = current + normal_allocation

        smart_final = current + smart_allocation

        normal_weights = normal_final / normal_final.sum()

        smart_weights = smart_final / smart_final.sum()

        normal_drift = (
            np.abs(normal_weights - target).sum() / 2
        )

        smart_drift = (
            np.abs(smart_weights - target).sum() / 2
        )

        assert np.all(smart_allocation >= 0)

        assert np.isclose(smart_allocation.sum(), sip)

        assert (
            np.sum((smart_weights - target) ** 2)
            <= np.sum((normal_weights - target) ** 2) + 1e-10
        )

        print(f"\n--- {name} ---")

        print("Normal SIP:",
              normal_allocation.round(2))

        print("Smart SIP:",
              smart_allocation.round(2))

        print("Normal Drift (%):",
              round(normal_drift * 100, 2))

        print("Smart Drift (%):",
              round(smart_drift * 100, 2))

        print("Final Smart Weights (%):",
              (smart_weights * 100).round(2))

        print("Validation: Passed")

    print("\nAll 4 Smart SIP tests passed!")


if __name__ == "__main__":
    run_tests()