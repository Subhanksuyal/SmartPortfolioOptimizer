import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.covariance import LedoitWolf

from config import TRANSACTION_COST_RATE

from modules.smart_sip import smart_sip_allocate

from modules.joint_optimizer import (
    optimize_joint_portfolio
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

ASSETS = [
    "NIFTYBEES.NS",
    "GOLDBEES.NS",
    "GILT5YBEES.NS"
]

RISK_PROFILES = {

    "Conservative": 12.0,

    "Balanced": 5.0,

    "Aggressive": 2.0

}


def generate_portfolio_plan(
    current_holdings,
    monthly_sip,
    profile="Balanced",
    cost_rate=TRANSACTION_COST_RATE
):

    current = np.asarray(
        current_holdings,
        dtype=float
    )

    assert current.shape == (len(ASSETS),)

    assert np.all(np.isfinite(current))

    assert np.all(current >= 0)

    assert np.isfinite(monthly_sip)

    assert monthly_sip >= 0

    assert current.sum() + monthly_sip > 0

    assert 0 <= cost_rate < 1

    if profile not in RISK_PROFILES:

        raise ValueError("Invalid risk profile")


    risk_aversion = RISK_PROFILES[profile]


    returns = pd.read_csv(
        DATA_DIR / "all_daily_returns.csv",
        index_col="Date",
        parse_dates=True
    ).sort_index()

    train = returns[ASSETS].dropna().tail(252)

    assert len(train) == 252

    expected_returns = (
        train.mean().to_numpy() * 20
    )

    covariance = (
        LedoitWolf().fit(train).covariance_
        * 20
    )


    # Cost-free reference target portfolio

    reference_holdings = np.ones(
        len(ASSETS)
    )

    target_holdings, _, _, _, _ = (
        optimize_joint_portfolio(
            reference_holdings,
            expected_returns,
            covariance,
            cost_rate=0,
            risk_aversion=risk_aversion
        )
    )

    target_weights = (
        target_holdings / target_holdings.sum()
    )


    # Normal SIP

    investable_sip = (
        monthly_sip / (1 + cost_rate)
    )

    normal_allocation = (
        target_weights * investable_sip
    )

    normal_holdings = (
        current + normal_allocation
    )


    # Smart SIP

    smart_allocation = smart_sip_allocate(
        current,
        target_weights,
        investable_sip
    )

    smart_holdings = (
        current + smart_allocation
    )

    sip_fee = (
        smart_allocation.sum() * cost_rate
    )


    # Optional joint optimisation after Smart SIP

    joint_holdings, buy, sell, joint_fee, loss = (
        optimize_joint_portfolio(
            smart_holdings,
            expected_returns,
            covariance,
            cost_rate=cost_rate,
            risk_aversion=risk_aversion
        )
    )


    gross_wealth = (
        current.sum() + monthly_sip
    )

    normal_fee = (
        normal_allocation.sum() * cost_rate
    )

    assert np.isclose(
        normal_holdings.sum() + normal_fee,
        gross_wealth,
        rtol=0,
        atol=1e-6
    )

    assert np.isclose(
        smart_holdings.sum() + sip_fee,
        gross_wealth,
        rtol=0,
        atol=1e-6
    )

    assert np.isclose(
        joint_holdings.sum()
        + sip_fee + joint_fee,
        gross_wealth,
        rtol=0,
        atol=1e-6
    )


    normal_weights = (
        normal_holdings / normal_holdings.sum()
    )

    smart_weights = (
        smart_holdings / smart_holdings.sum()
    )

    joint_weights = (
        joint_holdings / joint_holdings.sum()
    )


    allocation_table = pd.DataFrame({

        "Asset": ASSETS,

        "Current Holdings": current,

        "Target Weight (%)":
            target_weights * 100,

        "Normal SIP":
            normal_allocation,

        "Smart SIP":
            smart_allocation,

        "Smart SIP Weight (%)":
            smart_weights * 100,

        "Joint Weight (%)":
            joint_weights * 100

    })

    summary = {

        "Profile": profile,

        "Estimation Date": train.index[-1],

        "Risk Aversion": risk_aversion,

        "Monthly SIP": monthly_sip,

        "Total Capital": gross_wealth,

        "Normal SIP Wealth":
            normal_holdings.sum(),

        "Smart SIP Wealth":
            smart_holdings.sum(),

        "Joint Portfolio Wealth":
            joint_holdings.sum(),

        "SIP Transaction Fee":
            sip_fee,

        "Additional Rebalancing Fee":
            joint_fee,

        "Total Joint Fees":
            sip_fee + joint_fee,

        "Additional Buy Value": buy,

        "Additional Sell Value": sell,

        "Normal Drift (%)":
            np.abs(
                normal_weights - target_weights
            ).sum() / 2 * 100,

        "Smart SIP Drift (%)":
            np.abs(
                smart_weights - target_weights
            ).sum() / 2 * 100,

        "Joint Portfolio Drift (%)":
            np.abs(
                joint_weights - target_weights
            ).sum() / 2 * 100

    }

    return allocation_table, summary


if __name__ == "__main__":

    current_holdings = [
        45000,
        35000,
        20000
    ]

    monthly_sip = 2000

    for profile in RISK_PROFILES:

        allocation, summary = (
            generate_portfolio_plan(
                current_holdings,
                monthly_sip,
                profile
            )
        )

        print(f"\n--- {profile} Profile ---")

        print(
            allocation.round(2).to_string(index=False)
        )

        print("\nPortfolio Summary:")

        for key, value in summary.items():

            if isinstance(
                value,
                (int, float, np.number)
            ):

                print(
                    f"{key}: {value:.2f}"
                )

            else:

                print(f"{key}: {value}")

        print("\nProfile Validation Passed!")

    print("\nAll Investor Profile Tests Passed!")