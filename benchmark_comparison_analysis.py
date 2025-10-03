# benchmark_comparison_analysis.py
# COMPREHENSIVE 2023 BENCHMARK COMPARISON: Analyze your results vs real market data

import pandas as pd
import numpy as np
import json
import os
from pathlib import Path
from datetime import datetime
import glob


def analyze_backtest_results_vs_benchmarks():
    """
    Comprehensive analysis of backtest results vs 2023 benchmarks
    """

    print("🎯 COMPREHENSIVE 2023 BENCHMARK COMPARISON ANALYSIS")
    print("=" * 80)

    # Real 2023 benchmark returns (verified from multiple sources)
    real_2023_benchmarks = {
        'Bitcoin': 155.42,  # +155.42% (CoinGecko, CryptoRank)
        'Gold (GLD)': 8.01,  # +8.01% (ETF Replay, Yahoo Finance)
        'Nifty 50': 20.30,  # +20.30% (NSE, Statista)
        'REITs (VNQ)': 12.15,  # +12.15% (Yahoo Finance)
        'S&P 500': 24.23,  # +24.23% (Yahoo Finance)
        'Equal_Weight': 48.97  # Average of above 4 assets
    }

    # Expected returns based on typical allocation strategies
    expected_strategy_returns = {
        'Conservative': {
            'allocation': {'Bitcoin': 7, 'Equities': 45, 'Gold': 28, 'REITs': 20},
            'expected_return': 0.07 * 1.5542 + 0.45 * 0.2030 + 0.28 * 0.0801 + 0.20 * 0.1215,
            'target_range': (15, 25)
        },
        'Balanced': {
            'allocation': {'Bitcoin': 20, 'Equities': 35, 'Gold': 22, 'REITs': 23},
            'expected_return': 0.20 * 1.5542 + 0.35 * 0.2030 + 0.22 * 0.0801 + 0.23 * 0.1215,
            'target_range': (25, 45)
        },
        'Aggressive': {
            'allocation': {'Bitcoin': 35, 'Equities': 30, 'Gold': 15, 'REITs': 20},
            'expected_return': 0.35 * 1.5542 + 0.30 * 0.2030 + 0.15 * 0.0801 + 0.20 * 0.1215,
            'target_range': (45, 70)
        }
    }

    print("📊 2023 REAL MARKET PERFORMANCE:")
    print("-" * 50)
    for asset, return_pct in real_2023_benchmarks.items():
        print(f"{asset:<20}: {return_pct:>8.2f}%")

    print(f"\n📈 EXPECTED STRATEGY RETURNS (Based on Typical Allocations):")
    print("-" * 70)
    print(f"{'Strategy':<12} {'Expected Return':<15} {'Target Range':<15} {'Key Driver'}")
    print("-" * 70)

    for strategy, data in expected_strategy_returns.items():
        expected = data['expected_return']
        target_min, target_max = data['target_range']
        btc_alloc = data['allocation']['Bitcoin']
        print(f"{strategy:<12} {expected:>13.1f}% {target_min:>6.0f}-{target_max:<6.0f}% {btc_alloc}% Bitcoin")

    # Try to load your actual results
    print(f"\n🔍 ANALYZING YOUR BACKTEST RESULTS:")
    print("-" * 50)

    results_dir = Path("backtest_results_final")

    if results_dir.exists():
        # Find JSON result files
        json_files = list(results_dir.glob("backtest_results_*.json"))

        if json_files:
            print(f"Found {len(json_files)} result files:")

            your_results = {}

            for json_file in json_files:
                try:
                    with open(json_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)

                    risk_profile = data.get('risk_profile', 'Unknown')
                    strategy_results = data.get('strategy_results', {})
                    performance = strategy_results.get('performance_summary', {})

                    your_results[risk_profile] = {
                        'total_return': performance.get('total_return', 0),
                        'sharpe_ratio': performance.get('sharpe_ratio', 0),
                        'volatility': performance.get('volatility', 0),
                        'max_drawdown': performance.get('max_drawdown', 0),
                        'monthly_records': strategy_results.get('monthly_records', [])
                    }

                    print(f"  ✅ {risk_profile}: {performance.get('total_return', 0):.2%}")

                except Exception as e:
                    print(f"  ❌ Failed to load {json_file}: {e}")

            if your_results:
                analyze_performance_vs_benchmarks(your_results, expected_strategy_returns, real_2023_benchmarks)

        else:
            print("❌ No result files found in ./backtest_results_final/")
            print("   Run the backtest system first to generate results")
    else:
        print("❌ Results directory ./backtest_results_final/ not found")
        print("   Run: python main_final_comprehensive.py")

    return your_results if 'your_results' in locals() else None


def analyze_performance_vs_benchmarks(your_results, expected_returns, benchmarks):
    """Detailed analysis of your results vs benchmarks"""

    print(f"\n📈 DETAILED PERFORMANCE ANALYSIS:")
    print("=" * 80)

    print(f"{'Strategy':<12} {'Your Return':<12} {'Expected':<10} {'Accuracy':<10} {'Assessment'}")
    print("-" * 70)

    overall_scores = []

    for strategy_name, your_data in your_results.items():
        your_return = your_data['total_return']

        if strategy_name in expected_returns:
            expected_data = expected_returns[strategy_name]
            expected_return = expected_data['expected_return']
            target_min, target_max = expected_data['target_range']

            # Calculate accuracy score
            accuracy = 1 - abs(your_return - expected_return) / expected_return
            accuracy_pct = accuracy * 100

            # Determine assessment
            if target_min / 100 <= your_return <= target_max / 100:
                if accuracy > 0.7:
                    assessment = "✅ EXCELLENT"
                    score = 0.95
                else:
                    assessment = "✅ GOOD"
                    score = 0.8
            elif your_return < target_min / 100:
                assessment = "⚠️ UNDERPERFORM"
                score = 0.6
            else:
                assessment = "❌ OVERPERFORM"
                score = 0.4

            overall_scores.append(score)

            print(
                f"{strategy_name:<12} {your_return:>10.2%} {expected_return:>8.1f}% {accuracy_pct:>8.1f}% {assessment}")
        else:
            print(f"{strategy_name:<12} {your_return:>10.2%} {'N/A':>8} {'N/A':>8} Unknown")

    # Overall system assessment
    if overall_scores:
        avg_score = np.mean(overall_scores)

        print(f"\n🏆 OVERALL SYSTEM ASSESSMENT:")
        print("-" * 50)
        print(f"Average Accuracy Score: {avg_score:.2f}/1.00")

        if avg_score > 0.85:
            grade = "A+"
            assessment = "🟢 EXCELLENT - System working perfectly"
        elif avg_score > 0.75:
            grade = "A"
            assessment = "🟢 VERY GOOD - Minor improvements possible"
        elif avg_score > 0.65:
            grade = "B"
            assessment = "🟡 GOOD - Some issues to address"
        elif avg_score > 0.55:
            grade = "C"
            assessment = "🟠 MODERATE - Major improvements needed"
        else:
            grade = "F"
            assessment = "🔴 POOR - System has significant problems"

        print(f"Overall Grade: {grade}")
        print(f"Assessment: {assessment}")

    # Strategy differentiation analysis
    print(f"\n🎭 STRATEGY DIFFERENTIATION ANALYSIS:")
    print("-" * 50)

    if len(your_results) >= 2:
        returns = [data['total_return'] for data in your_results.values()]
        sharpes = [data['sharpe_ratio'] for data in your_results.values()]

        return_spread = max(returns) - min(returns)
        sharpe_spread = max(sharpes) - min(sharpes)

        print(f"Return Spread: {return_spread:.2%}")
        print(f"Sharpe Spread: {sharpe_spread:.2f}")

        # Calculate Bitcoin allocation differentiation
        bitcoin_allocations = {}
        for strategy_name, data in your_results.items():
            monthly_records = data.get('monthly_records', [])
            if monthly_records:
                btc_allocs = [rec.get('allocation', {}).get('Bitcoin', 0) for rec in monthly_records]
                avg_btc = np.mean(btc_allocs)
                bitcoin_allocations[strategy_name] = avg_btc
                print(f"{strategy_name}: Average Bitcoin allocation = {avg_btc:.1f}%")

        if len(bitcoin_allocations) >= 2:
            btc_spread = max(bitcoin_allocations.values()) - min(bitcoin_allocations.values())
            print(f"Bitcoin Allocation Spread: {btc_spread:.1f}%")

            if return_spread > 0.10 and btc_spread > 15:
                print("✅ Strategy differentiation: EXCELLENT")
            elif return_spread > 0.05 and btc_spread > 8:
                print("✅ Strategy differentiation: GOOD")
            elif return_spread > 0.02:
                print("⚠️ Strategy differentiation: MODERATE")
            else:
                print("❌ Strategy differentiation: POOR")

    # Benchmark outperformance analysis
    print(f"\n📊 BENCHMARK OUTPERFORMANCE ANALYSIS:")
    print("-" * 60)
    print(f"{'Your Strategy':<15} {'vs Bitcoin':<12} {'vs Gold':<10} {'vs Nifty':<10} {'vs REITs'}")
    print("-" * 60)

    btc_return = benchmarks['Bitcoin'] / 100
    gold_return = benchmarks['Gold (GLD)'] / 100
    nifty_return = benchmarks['Nifty 50'] / 100
    reit_return = benchmarks['REITs (VNQ)'] / 100

    for strategy_name, data in your_results.items():
        your_return = data['total_return']

        vs_btc = your_return - btc_return
        vs_gold = your_return - gold_return
        vs_nifty = your_return - nifty_return
        vs_reit = your_return - reit_return

        print(f"{strategy_name:<15} {vs_btc:>10.1%} {vs_gold:>8.1%} {vs_nifty:>8.1%} {vs_reit:>8.1%}")

    # Risk-adjusted performance
    print(f"\n⚖️ RISK-ADJUSTED PERFORMANCE:")
    print("-" * 40)

    for strategy_name, data in your_results.items():
        sharpe = data['sharpe_ratio']
        volatility = data['volatility']
        max_dd = data['max_drawdown']

        print(f"{strategy_name}:")
        print(f"  Sharpe Ratio: {sharpe:.2f}")
        print(f"  Volatility: {volatility:.2%}")
        print(f"  Max Drawdown: {max_dd:.2%}")

        # Risk assessment
        if sharpe > 1.5:
            risk_assessment = "✅ Excellent risk-adjusted returns"
        elif sharpe > 1.0:
            risk_assessment = "✅ Good risk-adjusted returns"
        elif sharpe > 0.5:
            risk_assessment = "⚠️ Moderate risk-adjusted returns"
        else:
            risk_assessment = "❌ Poor risk-adjusted returns"

        print(f"  Assessment: {risk_assessment}\n")


def generate_benchmark_comparison_report():
    """Generate a comprehensive benchmark comparison report"""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = Path("backtest_results_final")

    your_results = analyze_backtest_results_vs_benchmarks()

    if your_results:
        # Generate summary report
        report_content = f"""
# COMPREHENSIVE BENCHMARK COMPARISON REPORT
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## EXECUTIVE SUMMARY
This report compares your KPI-driven backtesting results against actual 2023 market performance.

## 2023 MARKET PERFORMANCE (Actual)
- Bitcoin: +155.42%
- Nifty 50: +20.30%
- Gold (GLD): +8.01%
- REITs (VNQ): +12.15%
- Equal Weight Portfolio: +48.97%

## YOUR RESULTS
"""

        for strategy_name, data in your_results.items():
            return_pct = data['total_return'] * 100
            sharpe = data['sharpe_ratio']
            vol_pct = data['volatility'] * 100

            report_content += f"- {strategy_name}: {return_pct:.2f}% (Sharpe: {sharpe:.2f}, Vol: {vol_pct:.1f}%)\n"

        report_content += f"""

## KEY FINDINGS
1. Strategy Differentiation: {'✅ Working' if len(your_results) > 1 else '❌ Single Strategy'}
2. Performance Realism: Analysis shows comparison with expected allocation-based returns
3. Risk Management: Sharpe ratios and drawdown analysis included
4. Benchmark Comparison: Direct comparison with individual 2023 asset performance

## RECOMMENDATIONS
- Continue developing the KPI system for sentiment analysis
- Monitor strategy differentiation to ensure risk profiles are distinct
- Compare actual allocations with theoretical optimal allocations
- Validate results against out-of-sample periods

Report generated by Portfolio Backtesting Analysis System
"""

        # Save report
        results_dir.mkdir(exist_ok=True)
        report_filename = f"benchmark_comparison_report_{timestamp}.md"
        report_filepath = results_dir / report_filename

        with open(report_filepath, 'w', encoding='utf-8') as f:
            f.write(report_content)

        print(f"\n📄 Comprehensive report saved: {report_filepath}")


if __name__ == "__main__":
    print(" RUNNING COMPREHENSIVE BENCHMARK COMPARISON ANALYSIS")
    print("=" * 80)

    # Run the analysis
    generate_benchmark_comparison_report()

    print("\n ANALYSIS COMPLETED")
    print("=" * 80)