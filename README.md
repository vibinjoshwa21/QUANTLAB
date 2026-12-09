# QuantLab — Quantitative Backtesting Platform

**QuantLab** is an institutional-grade, modular, and vectorized quantitative trading backtesting application developed in Python. It allows quantitative researchers, portfolio managers, and algorithmic traders to load historical financial market data, configure quantitative strategies, simulate execution under realistic frictions (commissions and slippage), calculate risk and performance metrics, and compare returns against a buy-and-hold benchmark.

QuantLab enforces strict financial engineering principles:
- **Zero Look-Ahead Bias:** Signals generated from close($t$) pricing data determine positions executed for the holding return period from close($t$) to close($t+1$).
- **No Hardcoded/Fake Results:** Every displayed metric, table, and visualization is generated directly from underlying mathematical calculations.
- **Vectorized Performance:** Core execution routines leverage vectorized NumPy and pandas operations rather than unoptimized price-bar loops.
- **Data Immutability:** Historical market price data is never mutated in-place or filled silently with arbitrary estimates.

---

## 1. Architecture

QuantLab follows a strict modular separation of concerns. The core mathematical and simulation engine operates completely independently of the Streamlit user interface:

```
quantlab/
├── app.py                     # Streamlit application entry point & router
├── requirements.txt           # Core Python dependencies
├── pyproject.toml             # Project packaging & test configurations
├── .gitignore                 # Version control exclusions
│
├── config/
│   ├── settings.py            # Dataclass configuration loader
│   └── default_config.yaml    # Default backtest, strategy, and analytics parameters
│
├── data/
│   ├── sample/                # Deterministic sample datasets (SPY, AAPL, multi-ticker)
│   └── processed/             # Cached / processed data storage
│
├── src/
│   ├── data/
│   │   ├── loader.py          # CSV reading, date parsing, datetime indexing
│   │   ├── validator.py       # OHLCV schema, anomaly & integrity verification
│   │   ├── processor.py       # Ticker selection, date slicing, immutability
│   │   └── providers.py       # Abstract DataProvider interface & CSVProvider
│   │
│   ├── strategies/
│   │   ├── base.py            # Strategy ABC & StrategySignal dataclass
│   │   ├── moving_average.py  # Moving Average Crossover model
│   │   └── mean_reversion.py  # Rolling Z-Score Mean Reversion model
│   │
│   ├── engine/
│   │   ├── costs.py           # Commission & slippage turnover friction model
│   │   ├── execution.py       # Anti-lookahead 1-day timing shift & trade logging
│   │   ├── portfolio.py       # Vectorized portfolio compounding & equity curve
│   │   └── backtester.py      # Main orchestrator linking data, strategy, and engine
│   │
│   ├── analytics/
│   │   ├── returns.py         # Daily, cumulative, total returns & CAGR
│   │   ├── risk.py            # Volatility, Sharpe, Sortino, Max Drawdown, Calmar
│   │   ├── metrics.py         # Trade extraction, win rate, profit factor, trade stats
│   │   └── benchmark.py       # Buy-and-hold benchmark & side-by-side comparison
│   │
│   ├── visualization/
│   │   ├── equity_curve.py    # Plotly equity growth & cumulative returns curves
│   │   ├── drawdown.py        # Underwater drawdown chart & monthly returns heatmap
│   │   └── trade_plots.py     # Signal price markers, trade distribution, rolling Sharpe
│   │
│   └── utils/
│       ├── logging.py         # Centralized Python logging configuration
│       └── helpers.py         # Type validation, currency, percentage, and safe division
│
├── ui/
│   ├── dashboard.py           # Executive Overview & system status
│   ├── market_data.py         # CSV upload, dataset inspection & validation report
│   ├── strategy_config.py     # Strategy selection, parameters, and friction inputs
│   ├── backtest_page.py       # Simulation execution, equity curve, trade log, CSV export
│   └── analytics_page.py      # Performance metrics, benchmark comparison & risk charts
│
└── tests/
    ├── test_data.py           # Loader, validator, processor & provider unit tests
    ├── test_strategies.py     # Moving Average & Mean Reversion signal unit tests
    ├── test_execution.py      # Execution timing & lookahead prevention unit tests
    ├── test_costs.py          # Transaction cost & slippage turnover unit tests
    ├── test_metrics.py        # Risk, returns, trade attribution & edge-case unit tests
    └── test_backtester.py     # End-to-end simulation & benchmark comparison tests
```

---

## 2. Technology Stack & Dependencies

- **Python:** 3.12+
- **Numerical & Data Processing:** `numpy>=1.26.0`, `pandas>=2.1.0`
- **Dashboard & Interactive Charts:** `streamlit>=1.28.0`, `plotly>=5.18.0`
- **Configuration:** `pyyaml>=6.0`
- **Testing:** `pytest>=7.4.0`

---

## 3. Installation & Application Startup

### 1. Clone or Navigate to the Repository
```bash
cd quantlab
```

### 2. Create and Activate Virtual Environment
```bash
python -m venv .venv

# On Linux / macOS:
source .venv/bin/activate

# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application
```bash
streamlit run app.py
```
The application will launch in your browser at `http://localhost:8501`.

---

## 4. Dataset Format

QuantLab expects standard daily or intraday OHLCV market data formatted as a CSV with the following required columns:

| Column | Type | Description |
|---|---|---|
| `Date` | Date/DateTime | Timestamp for the bar (`YYYY-MM-DD` or standard datetime). Auto-detected and parsed. |
| `Open` | Float | Opening price of the bar. |
| `High` | Float | Highest price reached during the bar. |
| `Low` | Float | Lowest price reached during the bar. |
| `Close` | Float | Closing price of the bar. |
| `Volume` | Float / Int | Traded volume during the bar. |
| `Adj Close` *(Optional)* | Float | Dividend/split-adjusted closing price. Can optionally replace `Close` for total-return calculations. |
| `Ticker` *(Optional)* | String | Ticker symbol when multiple equities are included in a single CSV file. |

### Validation Guarantees
The `src/data/validator.py` module automatically checks:
- Required column presence.
- Unique, monotonically sorted Datetime index (detects duplicate dates).
- Positive prices (no negative or zero close prices).
- Strict price logic: $\text{High} \ge \max(\text{Open}, \text{Close}, \text{Low})$.
- Complete records: no silent filling of missing bars with synthetic data.

---

## 5. Quantitative Strategy Models

QuantLab provides two fully configurable quantitative strategies implementing the common `Strategy` base interface:

### Strategy A: Moving Average Crossover (`MovingAverageCrossover`)
- **Parameters:**
  - `short_window` (default 20): Lookback window for the fast simple moving average.
  - `long_window` (default 50): Lookback window for the slow simple moving average ($\text{long\_window} > \text{short\_window}$).
- **Logic:**
  $$\text{Signal}_t = \begin{cases} 1 & \text{if } \text{SMA}_{\text{short}}(t) > \text{SMA}_{\text{long}}(t) \\ 0 & \text{otherwise} \end{cases}$$
- **Lookback Boundary:** For bars $t < \text{long\_window}$, moving averages are `NaN`, and positions are set strictly to `0.0`.

### Strategy B: Mean Reversion (`MeanReversion`)
- **Parameters:**
  - `lookback_period` (default 20): Rolling lookback window for sample mean $\mu_t$ and sample standard deviation $\sigma_t$.
  - `entry_threshold` (default -2.0): Z-Score threshold to enter a long position.
  - `exit_threshold` (default 0.0): Z-Score threshold to exit the position.
- **Logic:**
  $$Z_t = \frac{P_t - \mu_t}{\sigma_t}$$
  - **Entry:** If not currently in position and $Z_t < \text{entry\_threshold}$, trigger long position ($+1$).
  - **Exit:** If currently in position and $Z_t \ge \text{exit\_threshold}$, exit to cash ($0$).
  - **State Maintenance:** Position is maintained across intermediate bars (prevents churn/duplicate entries).
  - **Zero Standard Deviation:** If $\sigma_t = 0$ (e.g., constant price sequences), $Z_t$ is safely assigned $0.0$.

---

## 6. Backtesting & Execution Methodology

### Anti-Look-Ahead Bias Enforcement
A classic flaw in quantitative backtesters is using close($t$) to calculate signals while assuming execution at that exact same close($t$) price. QuantLab eliminates look-ahead bias by enforcing:
$$\text{Position held during } [t, t+1] = \text{Signal generated at close}(t-1)$$
Implemented via:
```python
executed_positions = signal_positions.shift(1).fillna(0.0)
```
Day 0 always has position 0.0.

### Compounding & Return Calculations
1. **Asset Return:**
   $$R^{\text{asset}}_t = \frac{P_t}{P_{t-1}} - 1$$
2. **Gross Strategy Return:**
   $$R^{\text{gross}}_t = R^{\text{asset}}_t \cdot \text{Position}_t$$
3. **Turnover & Transaction Costs:**
   $$\Delta \text{Position}_t = |\text{Position}_t - \text{Position}_{t-1}|$$
   $$\text{Cost Rate} = \frac{\text{commission\_bps} + \text{slippage\_bps}}{10,000}$$
   $$\text{Cost}_t = \Delta \text{Position}_t \cdot \text{Cost Rate}$$
4. **Net Strategy Return:**
   $$R^{\text{net}}_t = R^{\text{gross}}_t - \text{Cost}_t$$
5. **Equity Compounding:**
   $$\text{Equity}_t = \text{Initial Capital} \times \prod_{i=1}^t (1 + R^{\text{net}}_i)$$
6. **Final Liquidation:**
   If a position remains open on the final day of the backtest, a liquidation cost corresponding to $|\text{Position}_{\text{end}}| \cdot \text{Cost Rate}$ is deducted to ensure all open risk is closed out.

---

## 7. Performance & Risk Analytics Definitions

All metrics follow standard quantitative finance definitions using an annualized convention of 252 trading days ($N = 252$):

- **Total Return:**
  $$\frac{\text{Final Capital} - \text{Initial Capital}}{\text{Initial Capital}}$$
- **Compound Annual Growth Rate (CAGR):**
  $$(1 + \text{Total Return})^{1 / \text{Years}} - 1 \quad \text{where } \text{Years} = \frac{\text{Calendar Days}}{365.25}$$
- **Annualized Volatility:**
  $$\sigma_{\text{ann}} = \text{std}(R^{\text{net}}) \times \sqrt{252}$$
- **Sharpe Ratio (Annualized):**
  $$\text{Sharpe} = \frac{(\text{mean}(R^{\text{net}}) - R_f / 252) \times 252}{\sigma_{\text{ann}}}$$
- **Sortino Ratio (Annualized):**
  $$\text{Sortino} = \frac{(\text{mean}(R^{\text{net}}) - R_f / 252) \times 252}{\text{std}(R^{\text{net}} \mid R^{\text{net}} < R_f / 252) \times \sqrt{252}}$$
- **Running Drawdown & Maximum Drawdown:**
  $$\text{Peak}_t = \max_{0 \le i \le t}(\text{Equity}_i)$$
  $$\text{Drawdown}_t = \frac{\text{Peak}_t - \text{Equity}_t}{\text{Peak}_t}$$
  $$\text{Max Drawdown} = \max_t(\text{Drawdown}_t)$$
- **Calmar Ratio:**
  $$\text{Calmar} = \frac{\text{CAGR}}{\text{Max Drawdown}}$$
- **Win Rate:**
  $$\frac{\text{Number of Profitable Completed Trades}}{\text{Total Completed Trades}}$$
- **Profit Factor:**
  $$\frac{\sum \text{Gains of Winning Trades}}{\sum |\text{Losses of Losing Trades}|}$$

---

## 8. Benchmark Comparison

QuantLab uses a **Buy-and-Hold** strategy over the exact same historical time window as the primary benchmark.

- **Friction Accounting:** By default, the benchmark accounts for initial position acquisition friction (commission + slippage) on day 1 and final position exit friction on the last day.
- **Excess Return & Tracking Error:**
  $$\text{Excess Return} = \text{Strategy Total Return} - \text{Benchmark Total Return}$$
  $$\text{Tracking Error} = \text{std}(R^{\text{strategy}} - R^{\text{benchmark}}) \times \sqrt{252}$$

---

## 9. Running Tests

QuantLab includes a comprehensive test suite covering data ingestion, signal calculations, anti-look-ahead bias, transaction cost turnover, and risk metrics.

Run all tests via `python -m pytest`:

```bash
python -m pytest -v
```

Expected output:
```
============================= 49 passed in 0.52s ==============================
```

### Test Coverage Highlights:
- `tests/test_data.py`: CSV loading, date sorting, duplicate detection, invalid price handling, multi-ticker filtering, OHLCV immutability.
- `tests/test_strategies.py`: Moving average crossovers, lookback NaN handling, mean reversion Z-scores, stateful trade holding, zero standard deviation safety.
- `tests/test_execution.py`: Anti-lookahead 1-day position shift, turnover change tracking, trade action classification (`ENTRY`, `EXIT`, `HOLD`).
- `tests/test_costs.py`: Turnover cost scaling, basis points conversion, zero-cost vs. positive cost impact.
- `tests/test_metrics.py`: Return compounding, manual CAGR verification, Sharpe/Sortino ratios, drawdown peak-to-trough series, trade extraction.
- `tests/test_backtester.py`: End-to-end integration, deterministic price trajectory math verification, buy-and-hold benchmark alignment.

---

## 10. Known Limitations & Extensibility

- **Long-Only Execution:** Current strategy implementations are long-only (position $0$ or $+1$). Short-selling ($ -1 $) and leverage ($> 1$) can be added by implementing new strategies conforming to the `Strategy` base class.
- **Daily Frequency:** Designed primarily for daily bars. Higher-frequency intraday data requires updating the annualization factor from 252 to the relevant bars-per-year.
- **Single-Asset Backtesting:** Current execution engine simulates single-asset portfolios. Extending to multi-asset portfolios can be achieved by fanning out across individual backtest runs or using a portfolio weight matrix.
