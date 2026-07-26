"""
Regime-Shift: Macro-Aware Tactical Asset Allocation Engine
============================================================
Full pipeline: data -> features -> HMM regime detection (walk-forward,
leakage-safe) -> regime-conditional portfolio optimization (cvxpy) ->
backtest with transaction costs -> comparison against static benchmarks.

Run:
    python main.py

Outputs (written to ./outputs/):
    regime_overlay.png       - price chart with inferred regimes shaded
    equity_curves.png        - strategy vs benchmarks
    transition_matrix.csv    - last-fold HMM transition matrix
    performance_summary.csv  - Sharpe / Sortino / MaxDD / Calmar / turnover
"""

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless-safe backend for CI / servers
import matplotlib.pyplot as plt

import cvxpy as cp
from hmmlearn import hmm

warnings.filterwarnings("ignore")
np.random.seed(42)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
TICKERS = {
    "stocks": "NIFTYBEES.NS",   # Nifty 50 ETF -> equity proxy
    "bonds": "LIQUIDBEES.NS",   # liquid/low-duration ETF -> bond/cash proxy
    "gold": "GOLDBEES.NS",      # gold ETF
}
VIX_TICKER = "^INDIAVIX"

START_DATE = "2015-01-01"
END_DATE = "2024-12-31"

N_REGIMES = 3
REGIME_NAMES_BY_VOL_RANK = ["Bull", "Bear", "Crisis"]  # low vol -> high vol

MIN_TRAIN_SIZE = 500     # ~2 trading years before the first fold is fit
TEST_SIZE = 63           # ~1 trading quarter per fold (HMM is re-fit each fold)

TX_COST_BPS = 7.5        # transaction cost per unit turnover, in basis points
REBALANCE_FREQ_DAYS = 21 # benchmarks rebalance monthly; strategy rebalances on regime change

# Risk-aversion (gamma) used in the regime-conditional mean-variance objective.
# Bull -> willing to take risk for return. Crisis -> heavily penalize variance.
GAMMA_BY_REGIME = {"Bull": 2.0, "Bear": 8.0, "Crisis": 25.0}

ANNUALIZATION = 252


# ---------------------------------------------------------------------------
# 1. DATA
# ---------------------------------------------------------------------------
def download_data():
    """Pull daily prices for stocks/bonds/gold + India VIX via yfinance.

    Falls back to a synthetic-but-realistic regime-switching dataset if the
    network / data vendor is unavailable, so the pipeline never crashes.
    """
    try:
        import yfinance as yf

        tickers = list(TICKERS.values()) + [VIX_TICKER]
        raw = yf.download(tickers, start=START_DATE, end=END_DATE,
                           auto_adjust=True, progress=False)
        if raw.empty:
            raise ValueError("Empty download")

        close = raw["Close"].copy()
        close = close.rename(columns={v: k for k, v in TICKERS.items()})
        close = close.rename(columns={VIX_TICKER: "vix"})

        close = close.dropna(how="all")
        # forward-fill small gaps (holidays mismatched across exchanges), then drop remaining NaNs
        close = close.ffill().dropna()

        if len(close) < MIN_TRAIN_SIZE + TEST_SIZE * 2 or close.shape[1] < 4:
            raise ValueError("Insufficient real data rows/columns")

        print(f"Downloaded real market data: {close.shape[0]} rows, columns={list(close.columns)}")
        return close, True

    except Exception as e:
        print(f"[data] yfinance download failed or unusable ({e}). "
              f"Falling back to synthetic regime-switching data so the pipeline still runs.")
        return _synthetic_data(), False


def _synthetic_data():
    """Generate a synthetic multi-asset dataset with embedded Bull/Bear/Crisis
    regimes, purely so the full pipeline is runnable end-to-end without
    internet access. Replace with real data by ensuring network access to
    Yahoo Finance when you run this for submission.
    """
    n = 2500
    dates = pd.bdate_range(start=START_DATE, periods=n)

    rng = np.random.default_rng(42)
    regime_path = np.zeros(n, dtype=int)
    state = 0
    # simple Markov chain to create sticky, realistic regime switches
    trans = np.array([[0.985, 0.012, 0.003],
                       [0.02, 0.95, 0.03],
                       [0.05, 0.15, 0.80]])
    for t in range(1, n):
        state = rng.choice(3, p=trans[state])
        regime_path[t] = state

    # regime -> (stock_mu, stock_sigma, bond_mu, bond_sigma, gold_mu, gold_sigma, vix_level)
    params = {
        0: (0.0007, 0.008, 0.00015, 0.001, 0.0002, 0.007, 13),   # Bull
        1: (-0.0005, 0.015, 0.0002, 0.0015, 0.0004, 0.010, 22),  # Bear
        2: (-0.002, 0.035, 0.0001, 0.003, 0.001, 0.020, 40),     # Crisis
    }

    stock_ret = np.zeros(n)
    bond_ret = np.zeros(n)
    gold_ret = np.zeros(n)
    vix = np.zeros(n)
    for t in range(n):
        smu, ssig, bmu, bsig, gmu, gsig, vlevel = params[regime_path[t]]
        stock_ret[t] = rng.normal(smu, ssig)
        bond_ret[t] = rng.normal(bmu, bsig)
        gold_ret[t] = rng.normal(gmu, gsig)
        vix[t] = max(9, vlevel + rng.normal(0, 3))

    stocks = 100 * np.exp(np.cumsum(stock_ret))
    bonds = 100 * np.exp(np.cumsum(bond_ret))
    gold = 100 * np.exp(np.cumsum(gold_ret))

    df = pd.DataFrame({"stocks": stocks, "bonds": bonds, "gold": gold, "vix": vix}, index=dates)
    print(f"Generated synthetic dataset: {df.shape[0]} rows (regimes embedded for testing)")
    return df


# ---------------------------------------------------------------------------
# 2. FEATURE ENGINEERING
# ---------------------------------------------------------------------------
def build_features(close):
    asset_cols = ["stocks", "bonds", "gold"]
    log_prices = np.log(close[asset_cols])
    asset_returns = log_prices.diff().dropna()

    # Use the equity leg as the primary regime-detection signal (momentum/vol),
    # since equities are typically the highest-signal driver of regime shifts.
    px = close["stocks"]
    feat = pd.DataFrame(index=close.index)
    feat["log_ret"] = np.log(px).diff()

    for w in [5, 21, 63, 126]:
        feat[f"mom_{w}d"] = px.pct_change(w)
    for w in [5, 21, 63]:
        feat[f"vol_{w}d"] = feat["log_ret"].rolling(w).std() * np.sqrt(ANNUALIZATION)

    feat["vix"] = close["vix"]
    feat["vix_chg_5d"] = close["vix"].pct_change(5)

    feature_cols = ["mom_21d", "mom_63d", "vol_21d", "vol_63d", "vix"]
    feat = feat.dropna()

    return feat, feature_cols, asset_returns.reindex(feat.index).dropna()


# ---------------------------------------------------------------------------
# 3 & 4. WALK-FORWARD HMM REGIME DETECTION (leakage-safe)
# ---------------------------------------------------------------------------
def expanding_walk_forward_splits(n_obs, min_train_size, test_size):
    splits = []
    start_test = min_train_size
    while start_test < n_obs:
        train_idx = np.arange(0, start_test)
        test_idx = np.arange(start_test, min(start_test + test_size, n_obs))
        if len(test_idx) == 0:
            break
        splits.append((train_idx, test_idx))
        start_test += test_size
    return splits


def label_states_by_vol(model, vol_col_idx):
    """Rank hidden states by their fitted mean volatility -> Bull/Bear/Crisis."""
    means = model.means_[:, vol_col_idx]
    order = np.argsort(means)  # ascending vol
    return {state: REGIME_NAMES_BY_VOL_RANK[rank] for rank, state in enumerate(order)}


def run_walk_forward_hmm(feat, feature_cols, asset_returns):
    X_full = feat[feature_cols].values
    vol_col_idx = feature_cols.index("vol_21d")

    splits = expanding_walk_forward_splits(len(feat), MIN_TRAIN_SIZE, TEST_SIZE)
    if not splits:
        raise RuntimeError("Not enough data for even one walk-forward fold. "
                            "Reduce MIN_TRAIN_SIZE/TEST_SIZE or extend the date range.")

    oos_regime = pd.Series(index=feat.index, dtype=object)
    fold_weights = {}  # date -> {"Bull": w, "Bear": w, "Crisis": w} weight vectors for that fold
    last_transmat = None

    for fold_i, (train_idx, test_idx) in enumerate(splits):
        X_train = X_full[train_idx]
        X_test = X_full[test_idx]

        # --- leakage-safe scaling: fit only on train ---
        mu, sigma = X_train.mean(axis=0), X_train.std(axis=0)
        sigma[sigma == 0] = 1e-8
        X_train_s = (X_train - mu) / sigma
        X_test_s = (X_test - mu) / sigma

        # --- fit HMM only on train ---
        model = hmm.GaussianHMM(n_components=N_REGIMES, covariance_type="diag",
                                 n_iter=200, random_state=42)
        try:
            model.fit(X_train_s)
        except Exception:
            # occasional numerical non-convergence on short/degenerate folds; skip fold gracefully
            continue

        label_map = label_states_by_vol(model, vol_col_idx)

        # in-sample states on training data -> used to build regime-conditional mu/Sigma
        train_states = model.predict(X_train_s)
        train_labels = pd.Series([label_map[s] for s in train_states],
                                  index=feat.index[train_idx])

        # out-of-sample states on the test fold (this fold's genuinely "future" data)
        test_states = model.predict(X_test_s)
        test_labels = pd.Series([label_map[s] for s in test_states],
                                 index=feat.index[test_idx])
        oos_regime.loc[test_labels.index] = test_labels.values

        # --- regime-conditional portfolio weights, computed from TRAIN data only ---
        train_asset_rets = asset_returns.reindex(train_labels.index).dropna()
        weights_this_fold = solve_regime_weights(train_asset_rets, train_labels)
        for d in test_labels.index:
            fold_weights[d] = weights_this_fold[test_labels.loc[d]]

        last_transmat = model.transmat_

    oos_regime = oos_regime.dropna()
    return oos_regime, fold_weights, last_transmat


# ---------------------------------------------------------------------------
# 5. REGIME-CONDITIONAL PORTFOLIO OPTIMIZATION (cvxpy)
# ---------------------------------------------------------------------------
def solve_regime_weights(asset_rets, regime_labels):
    """For each regime present in `regime_labels`, solve a mean-variance QP:
        maximize   mu^T w - gamma * w^T Sigma w
        subject to sum(w) = 1, w >= 0   (long-only, fully invested)
    using that regime's conditional mean/covariance if enough observations
    exist, otherwise falling back to the full training sample's stats.
    """
    assets = asset_rets.columns.tolist()
    n = len(assets)

    full_mu = asset_rets.mean().values
    full_cov = asset_rets.cov().values

    weights = {}
    for regime_name in ["Bull", "Bear", "Crisis"]:
        mask = regime_labels == regime_name
        sub = asset_rets.loc[regime_labels.index[mask.values]] if mask.any() else pd.DataFrame()

        if len(sub) >= 15:
            mu = sub.mean().values
            cov = sub.cov().values
        else:
            mu = full_mu
            cov = full_cov

        # guard against a non-PSD / degenerate covariance estimate
        cov = cov + np.eye(n) * 1e-6

        w = cp.Variable(n)
        gamma = GAMMA_BY_REGIME[regime_name]
        objective = cp.Maximize(mu @ w - gamma * cp.quad_form(w, cov))
        constraints = [cp.sum(w) == 1, w >= 0]
        problem = cp.Problem(objective, constraints)
        try:
            problem.solve(solver=cp.OSQP)
            if w.value is None:
                raise ValueError("solver returned None")
            w_clean = np.clip(w.value, 0, None)
            w_clean = w_clean / w_clean.sum()
        except Exception:
            # robust fallback: equal weight if the QP fails for any reason
            w_clean = np.ones(n) / n

        weights[regime_name] = pd.Series(w_clean, index=assets)

    return weights


# ---------------------------------------------------------------------------
# 6. BACKTEST (with transaction costs)
# ---------------------------------------------------------------------------
def backtest_dynamic_strategy(asset_returns, oos_regime, fold_weights):
    dates = oos_regime.index
    assets = asset_returns.columns.tolist()

    target_weights = pd.DataFrame(
        [fold_weights[d] for d in dates], index=dates, columns=assets
    )

    rets = asset_returns.reindex(dates)

    daily_gross = (target_weights.shift(1).fillna(target_weights.iloc[0]) * rets).sum(axis=1)
    turnover = target_weights.diff().abs().sum(axis=1).fillna(0)
    cost = turnover * (TX_COST_BPS / 10000.0)
    daily_net = daily_gross - cost

    return daily_gross, daily_net, turnover, target_weights


def backtest_static_benchmark(asset_returns, weights_vec, rebalance_every=REBALANCE_FREQ_DAYS):
    """Buy-and-hold with periodic rebalancing back to fixed target weights."""
    assets = asset_returns.columns.tolist()
    w_target = pd.Series(weights_vec, index=assets)

    dates = asset_returns.index
    w_prev = w_target.copy()
    daily_net = pd.Series(index=dates, dtype=float)
    turnovers = pd.Series(index=dates, dtype=float)

    for i, d in enumerate(dates):
        r = asset_returns.loc[d]
        gross = (w_prev * r).sum()

        # drift weights with returns, then rebalance on schedule
        w_drifted = w_prev * (1 + r)
        w_drifted = w_drifted / w_drifted.sum()

        if i % rebalance_every == 0:
            to = (w_target - w_drifted).abs().sum()
            cost = to * (TX_COST_BPS / 10000.0)
            w_next = w_target.copy()
        else:
            to = 0.0
            cost = 0.0
            w_next = w_drifted

        daily_net.loc[d] = gross - cost
        turnovers.loc[d] = to
        w_prev = w_next

    return daily_net, turnovers


# ---------------------------------------------------------------------------
# 7. METRICS
# ---------------------------------------------------------------------------
def performance_metrics(daily_returns, turnover=None):
    r = daily_returns.dropna()
    ann_ret = r.mean() * ANNUALIZATION
    ann_vol = r.std() * np.sqrt(ANNUALIZATION)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan

    downside = r[r < 0]
    downside_vol = downside.std() * np.sqrt(ANNUALIZATION) if len(downside) > 0 else np.nan
    sortino = ann_ret / downside_vol if downside_vol and downside_vol > 0 else np.nan

    equity = (1 + r).cumprod()
    running_max = equity.cummax()
    drawdown = equity / running_max - 1
    max_dd = drawdown.min()

    calmar = ann_ret / abs(max_dd) if max_dd < 0 else np.nan

    avg_turnover = turnover.mean() if turnover is not None else np.nan

    return {
        "Annual Return": ann_ret,
        "Annual Vol": ann_vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max Drawdown": max_dd,
        "Calmar": calmar,
        "Avg Daily Turnover": avg_turnover,
    }, equity


# ---------------------------------------------------------------------------
# 8. PLOTS
# ---------------------------------------------------------------------------
def plot_regime_overlay(close, oos_regime):
    colors = {"Bull": "#2ecc71", "Bear": "#e67e22", "Crisis": "#e74c3c"}
    px = close["stocks"].reindex(oos_regime.index)

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(px.index, px.values, color="black", lw=1, zorder=3)

    vals = oos_regime.values
    idx = oos_regime.index
    start = 0
    for i in range(1, len(vals) + 1):
        if i == len(vals) or vals[i] != vals[start]:
            ax.axvspan(idx[start], idx[min(i, len(vals) - 1)],
                       color=colors[vals[start]], alpha=0.25, lw=0)
            start = i

    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.5) for c in colors.values()]
    ax.legend(handles, colors.keys(), loc="upper left")
    ax.set_title("Out-of-Sample HMM Regimes Overlaid on Equity Price")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "regime_overlay.png"), dpi=140)
    plt.close(fig)


def plot_equity_curves(curves: dict):
    fig, ax = plt.subplots(figsize=(12, 5))
    for label, eq in curves.items():
        ax.plot(eq.index, eq.values, label=label, lw=1.4)
    ax.set_title("Equity Curves: Dynamic Regime Strategy vs. Static Benchmarks")
    ax.set_ylabel("Growth of ₹1")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "equity_curves.png"), dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    close, is_real = download_data()
    feat, feature_cols, asset_returns = build_features(close)

    print(f"\nFeature matrix: {feat.shape[0]} rows, features={feature_cols}")
    print("Running walk-forward HMM regime detection (leakage-safe)...")

    oos_regime, fold_weights, last_transmat = run_walk_forward_hmm(feat, feature_cols, asset_returns)
    print(f"Out-of-sample regime labels produced for {len(oos_regime)} days.")
    print("Regime distribution (out-of-sample):")
    print(oos_regime.value_counts())

    if last_transmat is not None:
        pd.DataFrame(last_transmat,
                     index=REGIME_NAMES_BY_VOL_RANK,
                     columns=REGIME_NAMES_BY_VOL_RANK).to_csv(
            os.path.join(OUT_DIR, "transition_matrix.csv"))

    # ---- Backtest dynamic strategy ----
    common_dates = oos_regime.index.intersection(asset_returns.index)
    oos_regime = oos_regime.loc[common_dates]
    strat_rets = asset_returns.loc[common_dates]

    gross, net, turnover, target_w = backtest_dynamic_strategy(strat_rets, oos_regime, fold_weights)

    # ---- Benchmarks over the SAME out-of-sample window, for a fair comparison ----
    bench_returns = asset_returns.loc[common_dates]
    static_6040, static_turn = backtest_static_benchmark(
        bench_returns, {"stocks": 0.6, "bonds": 0.4, "gold": 0.0})
    equalw, eq_turn = backtest_static_benchmark(
        bench_returns, {"stocks": 1 / 3, "bonds": 1 / 3, "gold": 1 / 3})

    metrics_dynamic, eq_dynamic = performance_metrics(net, turnover)
    metrics_dynamic_gross, _ = performance_metrics(gross, turnover)
    metrics_6040, eq_6040 = performance_metrics(static_6040, static_turn)
    metrics_eqw, eq_eqw = performance_metrics(equalw, eq_turn)

    summary = pd.DataFrame({
        "Dynamic Regime Strategy (net of costs)": metrics_dynamic,
        "Dynamic Regime Strategy (gross)": metrics_dynamic_gross,
        "Static 60/40": metrics_6040,
        "Equal Weight (1/3 each)": metrics_eqw,
    }).T

    print("\n" + "=" * 70)
    print("PERFORMANCE SUMMARY")
    print("=" * 70)
    print(summary.round(4).to_string())

    summary.to_csv(os.path.join(OUT_DIR, "performance_summary.csv"))

    # ---- Plots ----
    plot_regime_overlay(close, oos_regime)
    plot_equity_curves({
        "Dynamic Regime Strategy": eq_dynamic,
        "Static 60/40": eq_6040,
        "Equal Weight": eq_eqw,
    })

    print(f"\nAll outputs written to: {OUT_DIR}")
    print("  - regime_overlay.png")
    print("  - equity_curves.png")
    print("  - transition_matrix.csv")
    print("  - performance_summary.csv")
    print(f"\nData source used: {'real yfinance data' if is_real else 'synthetic fallback data (no network access at runtime)'}")


if __name__ == "__main__":
    main()
