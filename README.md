# Regime-Shift: Macro-Aware Tactical Asset Allocation Engine

A system that detects the hidden "mood" of the market (Bull / Bear / Crisis)
using a Hidden Markov Model, and reshuffles a Stocks–Bonds–Gold portfolio to
match the detected regime using convex portfolio optimization — validated
with a leakage-safe walk-forward backtest.

## What this does

1. **Data**: pulls daily prices for an equity ETF, a bond/liquid ETF, a gold
   ETF, and India VIX via `yfinance`.
2. **Features**: rolling momentum (21d, 63d) and rolling volatility (21d, 63d)
   on the equity leg, plus the VIX level.
3. **Regime detection**: a `hmmlearn` Gaussian HMM with 3 hidden states,
   re-fit **inside every walk-forward training window** (never on the full
   dataset) — states are labeled Bull/Bear/Crisis by ranking their fitted
   mean volatility.
4. **Portfolio optimization**: for each regime, a `cvxpy` mean-variance QP
   (`maximize mu'w - gamma * w'Σw`, long-only, fully invested) with a
   regime-specific risk-aversion `gamma` (low in Bull, very high in Crisis).
   `mu`/`Σ` are estimated only from that fold's **training** data, split by
   the in-sample regime label.
5. **Backtest**: the fitted regime-to-weights mapping from each fold is
   applied only to that fold's **held-out** test period (genuinely
   out-of-sample), with a 7.5 bps transaction cost applied to turnover on
   every rebalance.
6. **Benchmarks**: compared against a static 60/40 (stocks/bonds) and an
   equal-weight (1/3 each) portfolio, both periodically rebalanced with the
   same transaction cost, over the identical out-of-sample window.
7. **Metrics**: annualized return/vol, Sharpe, Sortino, max drawdown, Calmar,
   and average daily turnover.

## Key decisions

- **3 regimes (Bull/Bear/Crisis)**, not more — matches the project's stated
  goal and keeps each hidden state economically interpretable.
- **Volatility as the primary state-labeling signal** — crisis periods are
  more reliably identified by a volatility spike than by direction, so
  states are ranked and named by their fitted mean `vol_21d`.
- **Walk-forward, not a single train/test split** — the HMM and the
  regime-conditional `mu`/`Σ` used for optimization are re-estimated inside
  every fold using only that fold's training data. This directly avoids the
  lookahead-bias trap.
- **Mean-variance QP instead of directly maximizing Sharpe per regime** —
  Sharpe maximization isn't naturally convex; `mu'w - gamma*w'Σw` is a
  standard convex proxy that still lets each regime express a different
  risk appetite via `gamma`.
- **Transaction costs (7.5 bps)** are charged on **turnover**, so a regime
  that persists costs nothing.
- **Synthetic-data fallback**: if `yfinance`/network access is unavailable
  at runtime, the script automatically generates a synthetic dataset with
  an embedded 3-state Markov regime-switching process, so the pipeline is
  guaranteed to run end-to-end. With real internet access it uses live
  Yahoo Finance data automatically.

## How to run

```bash
git clone <your-repo-url>
cd regime_portfolio
pip install -r requirements.txt
python main.py
```

Outputs are written to `./outputs/`:
- `regime_overlay.png` — price chart with inferred out-of-sample regimes shaded
- `equity_curves.png` — dynamic strategy vs. both static benchmarks
- `transition_matrix.csv` — HMM transition probability matrix (last fold)
- `performance_summary.csv` — Sharpe / Sortino / Max Drawdown / Calmar / turnover table

## How to reproduce results

All randomness is seeded (`np.random.seed(42)`, `random_state=42` on the
HMM), and walk-forward split points are deterministic given the data, so
re-running `python main.py` reproduces the same regime labels, weights, and
metrics.

To change the universe or dates, edit `TICKERS`, `VIX_TICKER`,
`START_DATE`, `END_DATE` at the top of `main.py`. To change the
walk-forward cadence, edit `MIN_TRAIN_SIZE` / `TEST_SIZE`.

## Tech stack

Python 3.9+, `numpy`, `pandas`, `matplotlib`, `scipy`, `yfinance`,
`hmmlearn`, `cvxpy`.

## Known limitations / next steps

- Regime-conditional `mu`/`Σ` estimation can be noisy in folds with very few
  Crisis-labeled training days; falls back to full training sample stats
  when a regime has fewer than 15 observations in that fold.
- The equity leg alone drives the HMM features; adding bond/gold volatility
  or cross-asset correlation is a natural extension.
- Transaction costs are modeled as a flat bps-on-turnover charge.
