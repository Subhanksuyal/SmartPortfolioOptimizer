# Smart Portfolio Optimizer & Trend Visualizer

A Python-based academic portfolio research simulator that combines traditional asset allocation, transaction-cost-aware optimisation, systematic investment plans (SIPs), machine learning, explainable AI, and interactive market visualisation.

Developed as a B.Sc. Data Science final-year project at Swami Rama Himalayan University (SRHU).

## Project status

The core numerical modules and Streamlit dashboard have been implemented. In the latest recorded local regression run on 21 December 2026, all 14 automated system tests passed in 0.631 seconds, compilation succeeded and pip reported no broken requirements. Separate local tests of the new custom portfolio optimiser, goal simulator and market refresh module also passed. The application launch, overview and original interactive portfolio planner were demonstrated. Complete dashboard interaction testing (including the three new pages), fresh-environment installation and independent evaluation of the final research design remain pending.

This project is an educational research simulator, not a live trading system or a validated investor suitability assessment. It does not provide guaranteed future returns.

## What the system does

- Visualises historical ETF, stock and benchmark prices, moving averages and return correlations.
- Generates equal-weight, minimum-variance, maximum-Sharpe and risk-parity portfolios.
- Compares sample covariance with Ledoit-Wolf shrinkage covariance.
- Simulates buy-and-hold, full monthly rebalancing, threshold rebalancing and cost-aware partial rebalancing.
- Implements Smart SIP allocation, which uses new contributions to reduce target allocation drift without selling existing holdings.
- Detects market regimes using K-Means and forecasts volatility using Random Forest regression.
- Explains volatility model predictions using SHAP.
- Compares static, walk-forward, adaptive and joint transaction-cost-aware portfolio strategies.
- Measures total return, CAGR, volatility, Sharpe ratio, drawdown, XIRR, VaR, CVaR, Sortino ratio, beta, tracking error and information ratio where applicable.
- Evaluates historical and hypothetical stress scenarios.
- Provides a Streamlit dashboard, experimental risk-profile inputs and CSV exports.
- Supports custom portfolio optimisation across 11 selectable assets, with configurable concentration limits and an allocation/risk-contribution breakdown.
- Simulates a hypothetical investment goal using user-entered annual return assumptions and monthly end-of-period contributions.
- Refreshes a separate latest-market snapshot using recent daily prices without modifying the frozen research datasets or trained models.

## Asset universe and evaluation data

| Instrument | Ticker | Role |
|---|---|---|
| NIFTYBEES | NIFTYBEES.NS | Equity ETF |
| GOLDBEES | GOLDBEES.NS | Gold ETF |
| GILT5YBEES | GILT5YBEES.NS | Government bond ETF |
| NIFTY 50 | ^NSEI | Benchmark price index |

The original backtesting and machine learning optimisation universe contains three ETFs. Eight additional stocks (RELIANCE.NS, TCS.NS, ICICIBANK.NS, SUNPHARMA.NS, MARUTI.NS, HINDUNILVR.NS, LT.NS and BHARTIARTL.NS) are available for exploratory analysis, trend visualisation and the separate custom portfolio optimiser. The custom optimiser supports any valid selection of at least two of the 11 investable assets. The benchmark is excluded. The original three-ETF backtests and ML models do not automatically extend to the stock universe.

The recorded backtest uses an initial hypothetical investment of INR 100,000 and a testing window from 1 January 2024 through 17 December 2026. There are 730 aligned testing price records, 36 monthly allocation dates and a 252-observation rolling lookback for the walk-forward optimisers. Models use the configured training split before 2024. The volatility prediction target is the annualised realised volatility of the next 20 observed returns.

The benchmark is the NIFTY 50 price index, not its total return index. Results therefore require caution when comparing benchmark price returns with ETF price series that may have different adjustment conventions. Verify the downloaded data, missing observations, date alignment and price adjustment settings before reproducing the study.

## Technology stack

| Component | Technology |
|---|---|
| Language | Python 3.13 (recorded local environment) |
| Data acquisition | yfinance |
| Data processing | pandas, NumPy |
| Mathematical optimisation | SciPy |
| Machine learning | scikit-learn |
| Explainability | SHAP |
| Model persistence | joblib |
| Visualisation | Plotly, Matplotlib |
| User interface | Streamlit |
| Automated tests | Python unittest |

The installed direct dependencies are pinned in `requirements.txt`. The recorded environment passed `python -m pip check` after yfinance was installed. A clean installation using these pins still needs to be tested; the versions should not be assumed to work on all Python versions or operating systems.

## Installation

Open PowerShell in the project root. Python 3.13 is recommended for reproducing the recorded environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

If the activation script is unavailable or restricted by PowerShell policy, use the virtual environment's Python executable directly, without changing system security settings:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

The subsequent commands assume the virtual environment is active. Otherwise replace `python` with `.\.venv\Scripts\python.exe`.

## Project structure

```text
SmartPortfolioOptimizer/
|-- app.py
|-- config.py
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- .streamlit/
|   `-- config.toml
|-- data/                         # Local datasets, results and trained models
`-- modules/
    |-- data_collection.py
    |-- data_preprocessing.py
    |-- eda.py
    |-- portfolio_optimizer.py
    |-- transaction_costs.py
    |-- backtesting.py
    |-- cost_sensitivity.py
    |-- smart_sip.py
    |-- sip_backtesting.py
    |-- sip_sensitivity.py
    |-- robust_covariance.py
    |-- walk_forward.py
    |-- walkforward_cost_aware.py
    |-- market_regime.py
    |-- volatility_prediction.py
    |-- shap_explainability.py
    |-- adaptive_portfolio.py
    |-- adaptive_backtesting.py
    |-- risk_analysis.py
    |-- stress_testing.py
    |-- joint_optimizer.py
    |-- joint_walkforward.py
    |-- investor_profile.py
    |-- custom_portfolio.py
    |-- custom_portfolio_ui.py
    |-- goal_simulator.py
    |-- market_refresh.py
    `-- system_validation.py
```

This lists the 24 original Python modules reported by the developer and four subsequently implemented Python modules. Caches and an additional nested directory whose contents have not been inspected are excluded.

## Running the dashboard

If the required processed data, backtest results and trusted trained model files already exist in `data/`, run:

```powershell
python -m modules.system_validation
python -m streamlit run app.py
```

Open `http://localhost:8501`.

The intended dashboard navigation contains ten sections: Overview, Market Trends, Latest Market Snapshot, Portfolio Planner, Custom Portfolio Builder, Goal Simulator, Backtesting, Rebalancing & SIP, Machine Learning & SHAP, and Risk & Stress Analysis. The three newer pages have integration instructions; their final UI interactions have not been independently verified.

### Reproducing the research pipeline

The following is the intended execution order based on the observed module names and output dependencies. Before regenerating outputs, back up the original dataset and results. Data collection may use a network connection and the configured dates; changing the input snapshot can change the reported figures and fixed-baseline validation results. Some modules display charts that must be closed before execution completes. The complete clean-room sequence has not yet been independently tested.

```powershell
# Data acquisition, preparation and exploratory analysis
python -m modules.data_collection
python -m modules.data_preprocessing
python -m modules.eda

# Conventional optimisation and initial rebalancing
python -m modules.portfolio_optimizer
python -m modules.transaction_costs
python -m modules.backtesting
python -m modules.cost_sensitivity

# SIP strategies
python -m modules.smart_sip
python -m modules.sip_backtesting
python -m modules.sip_sensitivity

# Covariance and walk-forward optimisation
python -m modules.robust_covariance
python -m modules.walk_forward
python -m modules.walkforward_cost_aware

# Machine learning and explanations
python -m modules.market_regime
python -m modules.volatility_prediction
python -m modules.shap_explainability

# Adaptive portfolios and risk analysis
python -m modules.adaptive_portfolio
python -m modules.adaptive_backtesting
python -m modules.risk_analysis
python -m modules.stress_testing

# Joint optimisation and investor input simulator
python -m modules.joint_optimizer
python -m modules.joint_walkforward
python -m modules.investor_profile

# Additional simulation modules (market refresh is optional and needs network access)
python -m modules.custom_portfolio
python -m modules.goal_simulator
python -m modules.market_refresh

# System validation and dashboard
python -m compileall -q modules app.py config.py
python -m modules.system_validation
python -m streamlit run app.py
```

The local `data/` directory is excluded by the proposed `.gitignore`. A fresh clone cannot launch the full dashboard until the required CSV outputs and generated model files have been recreated or lawfully supplied. Review market data redistribution permissions before uploading data to a public repository. Only load joblib files generated by the trusted local pipeline.

## Methodology

### 1. Portfolio and risk estimation

The system implements conventional long-only allocation methods and compares the sample covariance matrix against Ledoit-Wolf shrinkage. Portfolio weights sum to one; strategy-specific constraints and risk parameters are defined in the relevant modules and configuration.

### 2. Transaction costs and allocation drift

Transaction costs are proportional to total traded buy and sell value. A self-financing rebalance settles fees from the portfolio itself. Cost-aware partial rebalancing chooses an intensity between no trade and full rebalancing to balance residual target drift with trading fees.

Allocation drift is measured as half the sum of absolute differences between actual and target weights.

### 3. Smart SIP

The Smart SIP algorithm projects the desired cash allocation onto the non-negative simplex, ensuring that invested cash plus applicable transaction fees equals the contribution. It targets squared allocation error. Reported absolute allocation drift is a separate evaluation metric.

The normal-SIP, Smart-SIP and full-rebalancing-with-SIP simulations use the same contribution schedule and evaluate money-weighted returns using XIRR. The interactive planner applies SIP allocation and optional joint rebalancing as separate steps, rather than simultaneously optimising the entire cash contribution.

### 4. Machine learning and SHAP

| Model | Learning type | Purpose |
|---|---|---|
| K-Means (3 clusters) | Unsupervised | Identify low-, medium- and high-momentum market regimes |
| Random Forest Regressor | Supervised | Forecast 20-observation realised volatility for each ETF |
| TreeSHAP | Explainability method | Attribute fitted volatility predictions to their input features |

K-Means uses 20- and 60-observation momentum and 20-observation volatility. The Random Forest uses lagged returns, momentum and volatility features over multiple lookback windows. Training and evaluation are chronologically separated; future target observations crossing the training boundary are excluded from training.

The adaptive allocation experiment uses inverse-volatility scores blended with equal weights, with a fixed experimental equity-score adjustment by market regime. The separate joint-optimisation experiment combines Random Forest predicted volatility with historical Ledoit-Wolf correlations. It does not forecast expected asset returns with Random Forest.

SHAP provides model attribution, not causal evidence or proof of forecast accuracy.

### 5. Joint transaction-cost-aware optimisation

Unlike the two-stage partial-rebalancing method, the joint solver includes expected return, covariance risk and trading costs in a single objective.

Let x be final holdings expressed as fractions of pre-trade wealth, w be current weights, mu be expected asset returns, Sigma be the covariance matrix, gamma be risk aversion and c be the proportional transaction-cost rate.

```text
Minimise:
    (gamma / 2) * x.T @ Sigma @ x - mu.T @ x
    + c * sum(abs(x - w))

Subject to:
    sum(x) + c * sum(abs(x - w)) = 1
    0.10 <= x[i] / sum(x) <= 0.70
    x[i] >= 0
```

The solver enumerates buy/sell direction regions, finds feasible solutions with linear programming and uses constrained SLSQP minimisation. The exact transaction settlement is checked against the self-financing budget. The reference experiment uses a risk-aversion parameter of 5 and monthly decisions based on 252 prior return observations with a 20-observation risk horizon. The enumerative approach is suitable for the small experimental three-asset universe, but scales exponentially with the number of assets.

All of these allocation and rebalancing rules are experimental design choices, not a claim of a new universally superior algorithm.

### 6. Custom allocation, goal simulator and market snapshot

The custom allocator estimates annual returns using historical arithmetic means and estimates annual covariance with Ledoit-Wolf shrinkage over a user-selected lookback. It supports Equal Weight, Minimum Variance, Maximum Sharpe and Risk Parity with long-only weights, full investment and a configurable maximum per-asset weight. Multi-start SLSQP is used for the constrained objectives. Maximum-Sharpe and risk-parity solutions are numerical solutions, not globally certified optima. The module does not perform a new out-of-sample backtest or train stock-specific volatility models.

The goal simulator uses user-defined constant annual effective return assumptions, converted to equivalent monthly rates. Contributions occur at the end of each month. It reports projected wealth, total contributions, goal progress and the hypothetical monthly contribution that would achieve the specified target under that assumption. It does not forecast returns or account for fees, taxes, inflation or stochastic volatility.

The market snapshot downloads recent daily data for the 11 investable assets and NIFTY 50, and stores a separate `data/market_snapshot.csv`. Successful downloads include a fetch timestamp and observation dates. The snapshot is not a real-time execution feed. Its refresh does not update the frozen research backtests, the historical estimation inputs or the trained models.

## Recorded research results

The figures below are transcribed from the developer's recorded terminal outputs. They are historical simulations on the examined data snapshot, not independently reproduced performance estimates or investment recommendations.

### Joint walk-forward comparison

Initial capital: INR 100,000. Testing dates: 1 January 2024 to 17 December 2026. Proportional transaction fee: 0.10% of total traded value.

| Strategy | Final wealth (INR) | CAGR (%) | Volatility (%) | Sharpe ratio | Max drawdown (%) | Fees (INR) |
|---|---:|---:|---:|---:|---:|---:|
| Equal Weight | 144,731.25 | 13.306 | 9.631 | 0.773 | 12.475 | 122.06 |
| Historical MVO | 164,436.22 | 18.299 | 16.272 | 0.798 | 19.913 | 568.13 |
| Historical Joint | 165,446.94 | 18.544 | 16.237 | 0.812 | 19.913 | 435.45 |
| ML MVO | 158,984.32 | 16.959 | 16.541 | 0.717 | 23.467 | 383.98 |
| ML Joint | 160,202.02 | 17.261 | 16.566 | 0.732 | 23.467 | 289.39 |

The joint method reduced recorded fees by approximately 23.35% relative to Historical MVO and 24.63% relative to ML MVO. Both joint variants increased final wealth relative to their matched MVO baselines in this sample. Historical Joint had the highest recorded wealth and Sharpe ratio in this particular table. Equal Weight had a substantially lower maximum drawdown, and ML Joint did not outperform Historical Joint.

### Smart SIP backtesting

Recorded contributions: INR 100,000 initial capital plus 36 monthly contributions of INR 2,000, for total contributions of INR 172,000.

| Strategy | Final wealth (INR) | XIRR (%) | Avg. drift (%) | Fees (INR) | Holdings sold (INR) |
|---|---:|---:|---:|---:|---:|
| Normal SIP | 228,473.65 | 12.57 | 7.23 | 71.93 | 0.00 |
| Smart SIP | 228,125.09 | 12.50 | 3.17 | 71.93 | 0.00 |
| Full rebalancing with SIP | 228,230.59 | 12.52 | 0.80 | 187.41 | 57,800.74 |

Smart SIP reduced average drift by approximately 56% relative to Normal SIP without an increase in transaction fees or sales of existing holdings. Full rebalancing controlled drift more closely, but incurred higher fees. Normal SIP finished with slightly higher wealth in this period.

### Volatility prediction

| Asset | Historical baseline RMSE | Random Forest RMSE | Random Forest R2 |
|---|---:|---:|---:|
| NIFTYBEES.NS | 5.1541 | 4.7410 | -0.2180 |
| GOLDBEES.NS | 14.4202 | 14.9251 | -0.3721 |
| GILT5YBEES.NS | 1.6429 | 1.8111 | -0.9039 |

Errors are measured in annualised volatility percentage points. Random Forest improved RMSE for the equity ETF, but not for gold or the bond ETF. All three R2 values were negative. The recorded K-Means training silhouette score was 0.3311; this is a clustering separation metric, not a prediction accuracy score.

The adaptive cost-aware ML-volatility strategy improved wealth and Sharpe relative to its matched historical-volatility strategy in the observed backtest, but remained below Equal Weight on final wealth and Sharpe. The tested fixed market-regime adjustment did not improve matched strategy performance. These findings should be reported rather than hidden.

### Additional module validation

The custom portfolio optimiser passed allocation checks for each of the four strategies in a five-asset example and allocated exactly INR 100,000 across the complete 11-asset universe. In that particular five-asset estimation, the Maximum Sharpe strategy had an estimated annual return of 2.423% and estimated Sharpe ratio of -0.253. These are historical moment estimates, not forward performance claims.

The goal simulator's separate zero-return and compound-growth checks passed. For a hypothetical INR 100,000 initial contribution, INR 2,000 monthly contribution, ten-year period and INR 1,000,000 target, the recorded projections are:

| Constant assumed return | Projected final wealth (INR) | Target progress (%) |
|---|---:|---:|
| 4% | 441,416.28 | 44.14 |
| 8% | 576,141.05 | 57.61 |
| 12% | 754,444.90 | 75.44 |

Total contributions equal INR 340,000 in each scenario. These projections are mathematical illustrations.

The separate market refresh validation passed on the recorded run, with 12 instruments, 741 daily price observations and a maximum available observation date of 21 December 2026. The frozen research dataset still ends on 17 December 2026. A current-day observation may be incomplete or delayed.

## Automated system testing

```powershell
python -m compileall -q modules app.py config.py
python -m pip check
python -m modules.system_validation
```

The recorded system validation run reported:

```text
Ran 14 tests in 0.631s

OK
```

| Test area | Recorded status |
|---|---|
| Aligned price data and portfolio weights | Passed |
| Smart SIP and zero contribution | Passed |
| Transaction costs and joint optimiser accounting | Passed |
| Adaptive weights and monthly decision timing | Passed |
| SHAP prediction additivity | Passed |
| Walk-forward accounting and timing | Passed |
| Backtest result consistency | Passed |
| VaR/CVaR ordering and stress arithmetic | Passed |
| Investor-profile simulation accounting | Passed |

The 14-test regression suite was not expanded to count the new modules. Custom portfolio, goal simulation and network refresh checks were separate local module executions. A passing numerical test suite does not establish the validity of a financial forecast or the absence of all forms of leakage. Check all dashboard navigation, interactive inputs, error states, exports and a fresh installation before declaring the application complete.

## Limitations and future work

- The optimisation universe has only three ETFs, limiting generalisability.
- The examined 2024–2026 evaluation period has already been used to inspect results and design later experiments. Treat comparisons as exploratory, not an untouched final holdout.
- Initial purchase and terminal liquidation costs were excluded in the recorded comparisons. The proportional fee model does not account for all taxes, bid-ask spreads, slippage or minimum trade sizes.
- The simulation assumes idealised execution using observed prices and historical information available before each monthly execution date. Actual market execution may differ.
- The NIFTY 50 price-index benchmark may not capture distributions in an ETF total-return comparison.
- Random Forest forecasting remains weak for some assets and negative R2 values must be acknowledged.
- Risk-profile presets are fixed experimental risk-aversion values, not a validated suitability questionnaire. Different presets may produce similar allocations when constraints are binding.
- Hypothetical stress tests use specified shocks on target weights rather than guaranteed loss estimates or actual cost-aware holdings.
- The dashboard displays saved research outputs, local simulations and a separately refreshable recent daily market snapshot; it is not a real-time market-data or trading service.
- Data provenance, paper-by-paper literature alignment, clean installation, complete UI testing and evaluation on untouched future data remain to be verified.

## Academic use and reproducibility

Preserve the exact data snapshot, configuration, package versions and generated CSV outputs used for each reported experiment. Re-run the tests after code or parameter changes. Keep exploratory findings distinct from independent evaluation. Review the university's academic-integrity and project-report requirements before submitting or presenting this work. All team members should understand and independently verify the methods and results they report.
