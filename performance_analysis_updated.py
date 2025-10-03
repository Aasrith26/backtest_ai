# performance_analysis_comprehensive_with_validation.py
# COMPREHENSIVE VERSION WITH VALIDATION METRICS (FINAL, FIXED)
# - Accuracy (sMAPE-based), Directional accuracy, Sharpe, Sortino, Volatility, Max Drawdown, Win rates, Info Ratio
# - Monthly, Bi-monthly, Quarterly, Half-yearly windows
# - Robust math with epsilon protection and sensible caps

import pandas as pd
import numpy as np
import json
from pathlib import Path
from datetime import datetime
import csv
import yfinance as yf

EPS = 1e-8

def get_real_monthly_returns_2023_fixed():
    """
    FIXED VERSION: Get REAL monthly returns for 2023 using actual market data
    """
    print("📊 Fetching REAL 2023 monthly returns from market data...")

    tickers = {
        'Bitcoin': 'BTC-USD',
        'Equities': '^NSEI',  # Nifty 50
        'Gold': 'GLD',        # Gold ETF
        'REITs': 'VNQ'        # REIT ETF
    }

    monthly_returns = {}

    for asset_name, ticker in tickers.items():
        try:
            data = yf.download(
                ticker,
                start='2023-01-01',
                end='2024-01-01',
                progress=False,
                auto_adjust=False
            )

            if data is None or data.empty:
                print(f"⚠️ No data for {asset_name} ({ticker})")
                continue

            # Flatten MultiIndex if present
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = [col[0] if isinstance(col, tuple) else col for col in data.columns]

            # Choose best price column
            price_series = None
            for col_name in ['Adj Close', 'Close', 'close', 'adj close']:
                if col_name in data.columns:
                    price_series = data[col_name]
                    break

            if price_series is None:
                print(f"⚠️ No price column found for {asset_name}")
                continue

            price_series = price_series.dropna()
            if len(price_series) < 10:
                print(f"⚠️ Insufficient data for {asset_name}: {len(price_series)} points")
                continue

            # Month-end resample (use 'ME' not deprecated 'M')
            monthly_prices = price_series.resample('ME').last()
            monthly_rets = monthly_prices.pct_change().dropna()

            # Convert to list
            if isinstance(monthly_rets, pd.Series):
                monthly_returns_list = monthly_rets.values.tolist()
            else:
                monthly_returns_list = list(monthly_rets)

            # Ensure 12 months if possible; otherwise allow available months
            monthly_returns[asset_name] = monthly_returns_list
            print(f"✅ {asset_name}: {len(monthly_returns_list)} months of REAL data")

        except Exception as e:
            print(f"❌ Failed to get data for {asset_name}: {e}")
            # Fallback: compound split of annual returns
            annual = {
                'Bitcoin': 1.5542, 'Equities': 0.2030, 'Gold': 0.0801, 'REITs': 0.1215
            }
            if asset_name in annual:
                mret = (1 + annual[asset_name]) ** (1/12) - 1
                monthly_returns[asset_name] = [mret] * 12
                print(f"⚠️ {asset_name}: Using corrected compound fallback")

    return monthly_returns

def calculate_expected_return_with_real_data(allocation, real_monthly_returns, month_index):
    """
    Calculate expected return using REAL monthly returns for specific month
    """
    expected = 0.0
    for asset in ['Bitcoin', 'Equities', 'Gold', 'REITs']:
        weight = allocation.get(asset, 0.0)
        if asset in real_monthly_returns and month_index < len(real_monthly_returns[asset]):
            asset_return = real_monthly_returns[asset][month_index]
            expected += (weight / 100.0) * asset_return
    return expected

def _periods_per_year_from_n(n_periods: int) -> int:
    if n_periods == 12:
        return 12      # Monthly
    if n_periods == 6:
        return 6       # Bi-monthly
    if n_periods == 4:
        return 4       # Quarterly
    if n_periods == 2:
        return 2       # Half-yearly
    return max(1, n_periods)

def _safe_mean(arr):
    return float(np.mean(arr)) if len(arr) > 0 else 0.0

def _safe_std(arr, ddof=1):
    if len(arr) <= ddof:
        return 0.0
    return float(np.std(arr, ddof=ddof))

def _max_drawdown(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    cum = np.cumprod(1 + returns)
    run_max = np.maximum.accumulate(cum)
    dd = (cum - run_max) / (run_max + EPS)
    return float(np.min(dd))

def calculate_validation_metrics(returns_data, expected_returns_data):
    """
    FINAL FIXED VERSION: Robust, bounded validation metrics
    - Accuracy: sMAPE-based in [0,100]
    - Directional accuracy: percent sign match
    - Sharpe/Sortino: stable, bounded for small samples
    - Info ratio: mean active return annualized / tracking error
    """
    if not returns_data or not expected_returns_data:
        return {}

    actual = np.array([r for r in returns_data if r is not None], dtype=float)
    expected = np.array([r for r in expected_returns_data if r is not None], dtype=float)
    if len(actual) != len(expected) or len(actual) == 0:
        return {}

    gaps = actual - expected
    n = len(actual)
    ppy = _periods_per_year_from_n(n)

    # Accuracy via sMAPE (bounded)
    smape = np.mean(2.0 * np.abs(gaps) / (np.abs(actual) + np.abs(expected) + EPS))
    accuracy_percentage = max(0.0, min(100.0, (1.0 - smape/2.0) * 100.0))

    # Directional accuracy (sign agreement)
    same_sign = np.sum(np.sign(actual) == np.sign(expected))
    directional_accuracy = (same_sign / n) * 100.0

    # MAPE (bounded, safe)
    mape = np.mean(np.abs(gaps) / (np.abs(expected) + EPS)) * 100.0
    mape = min(mape, 999.99)

    # RMSE (in percent points)
    rmse = np.sqrt(np.mean(gaps ** 2)) * 100.0

    # Performance metrics
    total_actual_return = np.prod(1 + actual) - 1.0
    total_expected_return = np.prod(1 + expected) - 1.0

    mean_ret = _safe_mean(actual)
    std_ret = _safe_std(actual, ddof=1)
    # Annualization
    annualized_return = (1 + mean_ret) ** ppy - 1.0 if mean_ret > -0.99 else mean_ret * ppy
    annualized_vol = std_ret * np.sqrt(ppy)

    # Sharpe (bounded)
    sharpe = (annualized_return / (annualized_vol + EPS))
    sharpe = max(-5.0, min(5.0, sharpe))

    # Sortino (downside vs 0% threshold)
    downside = actual[actual < 0.0]
    dd = _safe_std(downside, ddof=1) * np.sqrt(ppy) if len(downside) > 0 else 0.0
    sortino = (annualized_return / (dd + EPS)) if dd > 0 else sharpe
    sortino = max(-5.0, min(5.0, sortino))

    # Max drawdown
    max_dd = _max_drawdown(actual)

    # Win/loss and outperformance rates
    win_rate = (np.sum(actual > 0.0) / n) * 100.0
    outperformance_rate = (np.sum(gaps > 0.0) / n) * 100.0

    # Consistency score: 1 - (gap volatility / expected magnitude)
    expected_abs_mean = np.mean(np.abs(expected))
    gap_vol = _safe_std(gaps, ddof=1)
    if expected_abs_mean > EPS:
        consistency = max(0.0, min(100.0, (1.0 - gap_vol / (expected_abs_mean + EPS)) * 100.0))
    else:
        consistency = 0.0

    # Tracking error and information ratio
    te = gap_vol * np.sqrt(ppy)
    active_return = _safe_mean(gaps) * ppy  # annualized active
    info_ratio = (active_return / (te + EPS)) if te > 0 else 0.0
    info_ratio = max(-5.0, min(5.0, info_ratio))

    # Extra caps for tiny samples (e.g., 2 periods)
    if n <= 2:
        sharpe = max(-3.0, min(3.0, sharpe))
        sortino = max(-3.0, min(3.0, sortino))
        info_ratio = max(-3.0, min(3.0, info_ratio))
        annualized_vol = min(annualized_vol, 2.0)  # cap at 200%

    return {
        # Accuracy metrics
        'accuracy_percentage': round(accuracy_percentage, 2),
        'directional_accuracy': round(directional_accuracy, 1),
        'mape': round(mape, 2),
        'rmse': round(rmse, 4),

        # Performance metrics
        'total_actual_return': round(total_actual_return * 100.0, 2),
        'total_expected_return': round(total_expected_return * 100.0, 2),
        'annualized_return': round(annualized_return * 100.0, 2),
        'volatility': round(annualized_vol * 100.0, 2),

        # Risk-adjusted
        'sharpe_ratio': round(sharpe, 3),
        'sortino_ratio': round(sortino, 3),
        'max_drawdown': round(max_dd * 100.0, 2),

        # Hit rates
        'win_rate': round(win_rate, 1),
        'outperformance_rate': round(outperformance_rate, 1),
        'positive_periods': int(np.sum(actual > 0.0)),
        'total_periods': int(n),

        # Advanced
        'consistency_score': round(consistency, 1),
        'tracking_error': round(te * 100.0, 2),
        'information_ratio': round(info_ratio, 3)
    }

def load_backtest_results():
    """Load strategy backtest results from files"""
    results = {}
    results_dir = Path("./backtest_results_final")
    if not results_dir.exists():
        print(" Results directory not found. Run the backtest first.")
        return {}
    json_files = list(results_dir.glob("backtest_results_*.json"))
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            risk_profile = data.get('risk_profile', 'Unknown')
            results[risk_profile] = data
        except Exception as e:
            print(f" Failed to load {json_file}: {e}")
    return results

def _aggregate_periods(monthly_records, real_monthly_returns, periods):
    """
    Aggregate monthly records into the specified periods and compute period returns.
    Returns:
      performance_rows: list of dict rows
      actual_period_returns: list of floats
      expected_period_returns: list of floats
    """
    performance_rows = []
    actual_period_returns = []
    expected_period_returns = []
    cumulative_actual = 1.0
    cumulative_expected = 1.0

    for period in periods:
        name = period['name']
        idxs = period['months']

        if len(monthly_records) <= max(idxs):
            continue

        p_actual = 1.0
        p_expected = 1.0
        allocs = {'Bitcoin': [], 'Equities': [], 'Gold': [], 'REITs': []}

        for m in idxs:
            rec = monthly_records[m]
            a_ret = float(rec['total_return'])
            exp_ret = calculate_expected_return_with_real_data(rec['allocation'], real_monthly_returns, m)

            p_actual *= (1 + a_ret)
            p_expected *= (1 + exp_ret)

            for asset in allocs.keys():
                allocs[asset].append(rec['allocation'].get(asset, 0.0))

        pr_actual = p_actual - 1.0
        pr_expected = p_expected - 1.0
        gap = pr_actual - pr_expected

        actual_period_returns.append(pr_actual)
        expected_period_returns.append(pr_expected)

        cumulative_actual *= p_actual
        cumulative_expected *= p_expected

        performance_rows.append({
            'period': name,
            'actual_return': round(pr_actual * 100.0, 2),
            'expected_return': round(pr_expected * 100.0, 2),
            'gap': round(gap * 100.0, 2),
            'bitcoin_alloc': round(_safe_mean(allocs['Bitcoin']), 1),
            'equity_alloc': round(_safe_mean(allocs['Equities']), 1),
            'gold_alloc': round(_safe_mean(allocs['Gold']), 1),
            'reit_alloc': round(_safe_mean(allocs['REITs']), 1),
            'cumulative_actual': round((cumulative_actual - 1.0) * 100.0, 2),
            'cumulative_expected': round((cumulative_expected - 1.0) * 100.0, 2),
        })

    return performance_rows, actual_period_returns, expected_period_returns

def generate_comprehensive_analysis_with_validation(results, real_monthly_returns):
    """Generate comprehensive analysis with validation for all time windows"""
    time_windows = {
        'monthly': [{'name': f'2023-{i+1:02d}', 'months': [i]} for i in range(12)],
        'bi_monthly': [
            {'name': 'Jan-Feb 2023', 'months': [0, 1]},
            {'name': 'Mar-Apr 2023', 'months': [2, 3]},
            {'name': 'May-Jun 2023', 'months': [4, 5]},
            {'name': 'Jul-Aug 2023', 'months': [6, 7]},
            {'name': 'Sep-Oct 2023', 'months': [8, 9]},
            {'name': 'Nov-Dec 2023', 'months': [10, 11]},
        ],
        'quarterly': [
            {'name': 'Q1 2023', 'months': [0, 1, 2]},
            {'name': 'Q2 2023', 'months': [3, 4, 5]},
            {'name': 'Q3 2023', 'months': [6, 7, 8]},
            {'name': 'Q4 2023', 'months': [9, 10, 11]},
        ],
        'half_yearly': [
            {'name': 'H1 2023', 'months': [0, 1, 2, 3, 4, 5]},
            {'name': 'H2 2023', 'months': [6, 7, 8, 9, 10, 11]},
        ],
    }

    comprehensive = {}

    for strategy_name, strategy_data in results.items():
        if not strategy_data:
            continue

        monthly_records = strategy_data['strategy_results']['monthly_records']
        strat_block = {}

        for window_name, periods in time_windows.items():
            perf_rows, actual_pr, expected_pr = _aggregate_periods(monthly_records, real_monthly_returns, periods)
            metrics = calculate_validation_metrics(actual_pr, expected_pr)
            strat_block[window_name] = {
                'performance_data': perf_rows,
                'validation_metrics': metrics
            }

        comprehensive[strategy_name] = strat_block

    return comprehensive

def _save_csv(filepath: Path, fieldnames, rows):
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def save_comprehensive_analysis_with_validation(analysis_data):
    """Save comprehensive analysis with validation metrics to files"""
    results_dir = Path("./performance_analysis_with_validation_final")
    results_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"\n📁 SAVING COMPREHENSIVE RESULTS WITH VALIDATION TO: {results_dir}")
    print("-" * 80)

    for strategy_name, strategy_analysis in analysis_data.items():
        base = results_dir / strategy_name.lower()
        base.mkdir(exist_ok=True)

        for window_name, window_data in strategy_analysis.items():
            perf_rows = window_data['performance_data']
            metrics = window_data['validation_metrics']

            perf_fn = base / f"{window_name}_performance_{strategy_name.lower()}_{ts}.csv"
            perf_fields = ['period', 'actual_return', 'expected_return', 'gap',
                           'bitcoin_alloc', 'equity_alloc', 'gold_alloc', 'reit_alloc',
                           'cumulative_actual', 'cumulative_expected']
            _save_csv(perf_fn, perf_fields, perf_rows)

            val_fn = base / f"{window_name}_validation_{strategy_name.lower()}_{ts}.csv"
            if metrics:
                _save_csv(val_fn, list(metrics.keys()), [metrics])

            print(f"📊 Saved {window_name:12} analysis: {perf_fn.name}")
            print(f"📊 Saved {window_name:12} validation: {val_fn.name}")

    # Summary file
    summary = results_dir / f"comprehensive_validation_summary_{ts}.txt"
    create_comprehensive_summary(analysis_data, summary)
    print(f"📄 Saved comprehensive summary: {summary}")

def create_comprehensive_summary(analysis_data, filepath: Path):
    """Create comprehensive summary with validation metrics"""
    lines = []
    lines.append("COMPREHENSIVE PERFORMANCE ANALYSIS WITH VALIDATION")
    lines.append("=" * 70)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("Time Windows: Monthly, Bi-monthly, Quarterly, Half-yearly")
    lines.append("Validation Metrics: Accuracy (sMAPE), Directional Accuracy, Sharpe, Volatility, Drawdown, Win Rate, Information Ratio\n")

    for strategy_name, strategy_analysis in analysis_data.items():
        lines.append(f"{strategy_name.upper()} STRATEGY COMPREHENSIVE SUMMARY:")
        lines.append("=" * 60)

        for window_name, window_data in strategy_analysis.items():
            m = window_data['validation_metrics'] or {}
            lines.append(f"\n{window_name.upper().replace('_', '-')} ANALYSIS:")
            lines.append("-" * 40)
            lines.append(f"Accuracy:              {m.get('accuracy_percentage', 0):6.1f}%")
            lines.append(f"Directional Accuracy:  {m.get('directional_accuracy', 0):6.1f}%")
            lines.append(f"Total Return:          {m.get('total_actual_return', 0):6.2f}%")
            lines.append(f"Sharpe Ratio:          {m.get('sharpe_ratio', 0):6.3f}")
            lines.append(f"Volatility:            {m.get('volatility', 0):6.2f}%")
            lines.append(f"Max Drawdown:          {m.get('max_drawdown', 0):6.2f}%")
            lines.append(f"Win Rate:              {m.get('win_rate', 0):6.1f}%")
            lines.append(f"Outperformance:        {m.get('outperformance_rate', 0):6.1f}%")
            lines.append(f"Information Ratio:     {m.get('information_ratio', 0):6.3f}")
    filepath.write_text("\n".join(lines), encoding='utf-8')

def display_comprehensive_analysis_with_validation(analysis_data):
    """Display comprehensive analysis with validation metrics"""
    for strategy_name, strategy_analysis in analysis_data.items():
        print(f"\n{'=' * 80}")
        print(f"🎯 {strategy_name.upper()} STRATEGY - COMPREHENSIVE ANALYSIS WITH VALIDATION")
        print(f"{'=' * 80}")

        for window_name, window_data in strategy_analysis.items():
            perf = window_data['performance_data']
            m = window_data['validation_metrics'] or {}

            print(f"\n📊 {window_name.upper().replace('_', '-')} ANALYSIS:")
            print("-" * 130)
            print(f"{'Period':<15} {'Actual %':<10} {'Expected %':<12} {'Gap %':<10} {'Bitcoin %':<10} {'Equity %':<10} {'Gold %':<10} {'REIT %':<10}")
            print("-" * 130)
            for r in perf:
                print(f"{r['period']:<15} {r['actual_return']:>8.2f}% {r['expected_return']:>10.2f}% {r['gap']:>8.2f}% {r['bitcoin_alloc']:>8.1f}% {r['equity_alloc']:>8.1f}% {r['gold_alloc']:>7.1f}% {r['reit_alloc']:>8.1f}%")

            print(f"\n🏆 VALIDATION METRICS:")
            print("-" * 60)
            print(f"Accuracy:              {m.get('accuracy_percentage', 0):6.1f}% | Directional:       {m.get('directional_accuracy', 0):6.1f}%")
            print(f"Sharpe Ratio:          {m.get('sharpe_ratio', 0):6.3f} | Volatility:         {m.get('volatility', 0):6.2f}%")
            print(f"Max Drawdown:          {m.get('max_drawdown', 0):6.2f}% | Win Rate:           {m.get('win_rate', 0):6.1f}%")
            print(f"Information Ratio:     {m.get('information_ratio', 0):6.3f} | Tracking Error:     {m.get('tracking_error', 0):6.2f}%")

def main():
    """Main execution function with comprehensive validation"""
    print("🎯 COMPREHENSIVE PERFORMANCE ANALYSIS WITH VALIDATION METRICS")
    print("=" * 80)
    print("Time Windows: Monthly, Bi-monthly, Quarterly, Half-yearly")
    print("Validation: Accuracy (sMAPE), Directional Accuracy, Sharpe, Sortino, Volatility, Drawdown, Win Rate, Info Ratio")
    print("=" * 80)

    results = load_backtest_results()
    if not results:
        return

    real_monthly_returns = get_real_monthly_returns_2023_fixed()
    if not real_monthly_returns:
        print("❌ Could not fetch market data. Aborting.")
        return

    print("\n📊 REAL MONTHLY RETURNS SAMPLE (First 3 months):")
    print("-" * 70)
    print(f"{'Asset':<12} {'Jan 2023':<12} {'Feb 2023':<12} {'Mar 2023':<12}")
    print("-" * 70)
    for asset, rets in real_monthly_returns.items():
        if len(rets) >= 3:
            print(f"{asset:<12} {rets[0]*100:>10.2f}% {rets[1]*100:>10.2f}% {rets[2]*100:>10.2f}%")

    analysis_data = generate_comprehensive_analysis_with_validation(results, real_monthly_returns)
    display_comprehensive_analysis_with_validation(analysis_data)
    save_comprehensive_analysis_with_validation(analysis_data)

    print("\n✅ COMPREHENSIVE ANALYSIS WITH VALIDATION COMPLETED")
    print("📁 Files saved in: ./performance_analysis_with_validation_final/")
    print("📊 Includes: Performance data + Validation metrics for all time windows")
    print(f"🏆 Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main()
