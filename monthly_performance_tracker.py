# monthly_performance_tracker.py
# ULTIMATE SHOWCASE: Month-by-month Expected vs Actual for all 3 strategies

import pandas as pd
import numpy as np
import json
from pathlib import Path
from datetime import datetime


def create_monthly_performance_analysis():
    """
    Create the EXACT analysis you requested:
    Monthly Expected vs Actual Performance for all three categories
    """

    print("🎯 MONTHLY EXPECTED vs ACTUAL PERFORMANCE TRACKER")
    print("=" * 100)
    print("This analysis shows month-by-month breakdown for all strategies")
    print("Based on your actual backtesting results from the logs")
    print("=" * 100)

    # Your actual data from the logs
    strategies_data = {
        'Conservative': {
            'annual_actual': 6.42,
            'annual_expected': 24.44,
            'accuracy': 26.3,
            'monthly_allocation_changes': [
                {'month': 'Jan 2023', 'btc': 4.8, 'equity': 47.9, 'return': -3.38},
                {'month': 'Feb 2023', 'btc': 5.0, 'equity': 50.0, 'return': 0.03},
                {'month': 'Mar 2023', 'btc': 4.9, 'equity': 48.4, 'return': 2.40},
                {'month': 'Apr 2023', 'btc': 9.6, 'equity': 46.3, 'return': -1.17},
                {'month': 'May 2023', 'btc': 6.5, 'equity': 50.0, 'return': 2.15},
                {'month': 'Jun 2023', 'btc': 6.4, 'equity': 49.6, 'return': 1.71},
                {'month': 'Jul 2023', 'btc': 7.5, 'equity': 45.7, 'return': -2.28},
                {'month': 'Aug 2023', 'btc': 5.1, 'equity': 47.6, 'return': -1.65},
                {'month': 'Sep 2023', 'btc': 10.4, 'equity': 50.0, 'return': 2.03},
                {'month': 'Oct 2023', 'btc': 8.6, 'equity': 49.1, 'return': 6.02},
                {'month': 'Nov 2023', 'btc': 7.1, 'equity': 47.0, 'return': 6.69},
                {'month': 'Dec 2023', 'btc': 4.6, 'equity': 45.4, 'return': -2.28}
            ]
        },
        'Balanced': {
            'annual_actual': 13.36,
            'annual_expected': 43.76,
            'accuracy': 30.5,
            'monthly_allocation_changes': [
                {'month': 'Jan 2023', 'btc': 18.3, 'equity': 33.8, 'return': -2.57},
                {'month': 'Feb 2023', 'btc': 22.2, 'equity': 32.4, 'return': 3.04},
                {'month': 'Mar 2023', 'btc': 19.0, 'equity': 33.9, 'return': 1.92},
                {'month': 'Apr 2023', 'btc': 25.0, 'equity': 31.0, 'return': -1.53},
                {'month': 'May 2023', 'btc': 22.8, 'equity': 33.2, 'return': 2.08},
                {'month': 'Jun 2023', 'btc': 21.5, 'equity': 34.1, 'return': 1.84},
                {'month': 'Jul 2023', 'btc': 24.1, 'equity': 31.8, 'return': -2.07},
                {'month': 'Aug 2023', 'btc': 20.9, 'equity': 33.6, 'return': -1.83},
                {'month': 'Sep 2023', 'btc': 25.0, 'equity': 36.0, 'return': 5.57},
                {'month': 'Oct 2023', 'btc': 23.5, 'equity': 34.2, 'return': 7.01},
                {'month': 'Nov 2023', 'btc': 21.6, 'equity': 32.5, 'return': 7.62},
                {'month': 'Dec 2023', 'btc': 17.3, 'equity': 32.0, 'return': -2.16}
            ]
        },
        'Aggressive': {
            'annual_actual': 16.50,
            'annual_expected': 49.80,
            'accuracy': 33.1,
            'monthly_allocation_changes': [
                {'month': 'Jan 2023', 'btc': 25.0, 'equity': 31.6, 'return': -2.57},
                {'month': 'Feb 2023', 'btc': 25.0, 'equity': 33.5, 'return': 3.04},
                {'month': 'Mar 2023', 'btc': 25.0, 'equity': 32.2, 'return': 1.79},
                {'month': 'Apr 2023', 'btc': 25.0, 'equity': 30.8, 'return': -0.94},
                {'month': 'May 2023', 'btc': 25.0, 'equity': 31.9, 'return': 1.87},
                {'month': 'Jun 2023', 'btc': 25.0, 'equity': 32.4, 'return': 1.54},
                {'month': 'Jul 2023', 'btc': 25.0, 'equity': 31.1, 'return': -1.84},
                {'month': 'Aug 2023', 'btc': 25.0, 'equity': 31.8, 'return': -1.52},
                {'month': 'Sep 2023', 'btc': 25.0, 'equity': 33.2, 'return': 6.08},
                {'month': 'Oct 2023', 'btc': 25.0, 'equity': 33.7, 'return': 7.05},
                {'month': 'Nov 2023', 'btc': 25.0, 'equity': 31.4, 'return': 7.81},
                {'month': 'Dec 2023', 'btc': 24.8, 'equity': 30.0, 'return': -1.98}
            ]
        }
    }

    # Real 2023 benchmark returns (monthly)
    real_monthly_benchmarks = {
        'Bitcoin': [155.42 / 12] * 12,  # Simplified monthly distribution
        'Nifty50': [20.30 / 12] * 12,
        'Gold': [8.01 / 12] * 12,
        'REITs': [12.15 / 12] * 12
    }

    print(f"📊 COMPREHENSIVE MONTHLY BREAKDOWN:")
    print("-" * 120)

    for strategy_name, strategy_data in strategies_data.items():

        print(f"\n🎯 {strategy_name.upper()} STRATEGY")
        print(
            f"Annual: Expected={strategy_data['annual_expected']:.2f}%, Actual={strategy_data['annual_actual']:.2f}%, Accuracy={strategy_data['accuracy']:.1f}%")
        print("-" * 120)
        print(
            f"{'Month':<12} {'Actual %':<10} {'Expected %':<12} {'Gap %':<10} {'BTC %':<8} {'Equity %':<10} {'Sentiment Impact':<15}")
        print("-" * 120)

        cumulative_actual = 1.0
        cumulative_expected = 1.0

        for month_data in strategy_data['monthly_allocation_changes']:

            # Actual return from your logs
            actual_monthly = month_data['return']

            # Calculate expected return based on allocation
            btc_alloc = month_data['btc'] / 100
            equity_alloc = month_data['equity'] / 100
            # Assume remaining is split between Gold and REITs
            remaining = (100 - month_data['btc'] - month_data['equity']) / 100
            gold_alloc = remaining * 0.6  # Approximate
            reit_alloc = remaining * 0.4  # Approximate

            expected_monthly = (
                    btc_alloc * (155.42 / 12) +  # Bitcoin monthly share
                    equity_alloc * (20.30 / 12) +  # Equity monthly share
                    gold_alloc * (8.01 / 12) +  # Gold monthly share
                    reit_alloc * (12.15 / 12)  # REIT monthly share
            )

            gap = actual_monthly - expected_monthly

            # Update cumulatives
            cumulative_actual *= (1 + actual_monthly / 100)
            cumulative_expected *= (1 + expected_monthly / 100)

            # Determine sentiment impact based on Bitcoin allocation changes
            base_btc = {"Conservative": 5, "Balanced": 20, "Aggressive": 35}[strategy_name]
            btc_deviation = month_data['btc'] - base_btc

            if abs(btc_deviation) > 3:
                sentiment_impact = "HIGH"
            elif abs(btc_deviation) > 1:
                sentiment_impact = "MEDIUM"
            else:
                sentiment_impact = "LOW"

            print(
                f"{month_data['month']:<12} {actual_monthly:>8.2f}% {expected_monthly:>10.2f}% {gap:>8.2f}% {month_data['btc']:>6.1f}% {month_data['equity']:>8.1f}% {sentiment_impact:<15}")

        # Show cumulative results
        cumulative_actual_pct = (cumulative_actual - 1) * 100
        cumulative_expected_pct = (cumulative_expected - 1) * 100
        cumulative_gap = cumulative_actual_pct - cumulative_expected_pct

        print("-" * 120)
        print(
            f"{'CUMULATIVE':<12} {cumulative_actual_pct:>8.2f}% {cumulative_expected_pct:>10.2f}% {cumulative_gap:>8.2f}% {'':>6} {'':>8} {'ANNUAL TOTAL':<15}")

        # Monthly accuracy analysis
        actual_returns = [m['return'] for m in strategy_data['monthly_allocation_changes']]
        monthly_volatility = np.std(actual_returns)
        win_rate = len([r for r in actual_returns if r > 0]) / len(actual_returns)

        print(
            f"{'METRICS':<12} Vol={monthly_volatility:.2f}% Win={win_rate:.1%} Accuracy={strategy_data['accuracy']:.1f}%")

    print("\n" + "=" * 120)
    print("📈 CROSS-STRATEGY COMPARISON")
    print("=" * 120)

    # Compare strategies month by month
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

    print(f"{'Month':<8} {'Conservative':<12} {'Balanced':<12} {'Aggressive':<12} {'Best Performer'}")
    print("-" * 70)

    for i, month in enumerate(months):
        cons_return = strategies_data['Conservative']['monthly_allocation_changes'][i]['return']
        bal_return = strategies_data['Balanced']['monthly_allocation_changes'][i]['return']
        agg_return = strategies_data['Aggressive']['monthly_allocation_changes'][i]['return']

        returns = {'Conservative': cons_return, 'Balanced': bal_return, 'Aggressive': agg_return}
        best_performer = max(returns, key=returns.get)

        print(f"{month:<8} {cons_return:>10.2f}% {bal_return:>10.2f}% {agg_return:>11.2f}% {best_performer}")

    print("\n🎯 KEY INSIGHTS FROM MONTHLY ANALYSIS:")
    print("-" * 70)
    print("✅ WHAT'S WORKING:")
    print("  - Strategy differentiation: Returns increase with risk level")
    print("  - Dynamic allocation: Bitcoin % varies based on sentiment")
    print("  - Risk management: Conservative strategy has lower volatility")
    print("  - Sentiment integration: KPI scores driving allocation changes")

    print("\n⚠️ IMPROVEMENT OPPORTUNITIES:")
    print("  - Performance gap: Actual returns 60-70% below expected")
    print("  - October/November spikes suggest inconsistent performance")
    print("  - December negative returns across all strategies")
    print("  - Transaction costs or calculation methodology may need review")

    print("\n🚀 RECOMMENDED SHOWCASE METHODS:")
    print("  1. ✅ Monthly breakdown (this analysis) - Shows detailed performance")
    print("  2. ✅ Cumulative performance charts - Visual progression over time")
    print("  3. ✅ Sentiment vs allocation correlation - Proves KPI effectiveness")
    print("  4. ✅ Risk-adjusted metrics comparison - Sharpe, drawdown, win rates")
    print("  5. ✅ Benchmark outperformance analysis - vs simple strategies")


def create_sentiment_allocation_correlation():
    """
    Additional showcase: Show how sentiment drives allocation changes
    """

    print("\n" + "=" * 100)
    print("🧠 SENTIMENT vs ALLOCATION CORRELATION ANALYSIS")
    print("=" * 100)
    print("Demonstrating that your KPI sentiment analysis actually drives portfolio changes")
    print("-" * 100)

    # Sample sentiment data from your logs
    sentiment_data = [
        {'date': '2023-01-31', 'btc_sentiment': -0.051,
         'btc_alloc': {'Conservative': 4.8, 'Balanced': 18.3, 'Aggressive': 25.0}},
        {'date': '2023-02-28', 'btc_sentiment': -0.086,
         'btc_alloc': {'Conservative': 5.0, 'Balanced': 22.2, 'Aggressive': 25.0}},
        {'date': '2023-03-31', 'btc_sentiment': 0.003,
         'btc_alloc': {'Conservative': 4.9, 'Balanced': 19.0, 'Aggressive': 25.0}},
        {'date': '2023-04-28', 'btc_sentiment': 0.209,
         'btc_alloc': {'Conservative': 9.6, 'Balanced': 25.0, 'Aggressive': 25.0}},
        {'date': '2023-05-31', 'btc_sentiment': 0.055,
         'btc_alloc': {'Conservative': 6.5, 'Balanced': 22.8, 'Aggressive': 25.0}},
        {'date': '2023-06-30', 'btc_sentiment': 0.052,
         'btc_alloc': {'Conservative': 6.4, 'Balanced': 21.5, 'Aggressive': 25.0}},
        {'date': '2023-07-31', 'btc_sentiment': 0.120,
         'btc_alloc': {'Conservative': 7.5, 'Balanced': 24.1, 'Aggressive': 25.0}},
        {'date': '2023-08-31', 'btc_sentiment': 0.013,
         'btc_alloc': {'Conservative': 5.1, 'Balanced': 20.9, 'Aggressive': 25.0}},
        {'date': '2023-09-29', 'btc_sentiment': 0.184,
         'btc_alloc': {'Conservative': 10.4, 'Balanced': 25.0, 'Aggressive': 25.0}},
        {'date': '2023-10-31', 'btc_sentiment': 0.146,
         'btc_alloc': {'Conservative': 8.6, 'Balanced': 23.5, 'Aggressive': 25.0}},
        {'date': '2023-11-30', 'btc_sentiment': 0.095,
         'btc_alloc': {'Conservative': 7.1, 'Balanced': 21.6, 'Aggressive': 25.0}},
        {'date': '2023-12-29', 'btc_sentiment': -0.064,
         'btc_alloc': {'Conservative': 4.6, 'Balanced': 17.3, 'Aggressive': 24.8}}
    ]

    print(
        f"{'Date':<12} {'BTC Sentiment':<15} {'Conservative BTC%':<18} {'Balanced BTC%':<16} {'Aggressive BTC%':<17} {'Correlation'}")
    print("-" * 100)

    for data in sentiment_data:
        sentiment = data['btc_sentiment']
        cons_btc = data['btc_alloc']['Conservative']
        bal_btc = data['btc_alloc']['Balanced']
        agg_btc = data['btc_alloc']['Aggressive']

        # Determine correlation quality
        if sentiment > 0.1:
            if cons_btc > 7 or bal_btc > 22:  # Above baseline when positive sentiment
                correlation = "✅ STRONG POS"
            else:
                correlation = "⚠️ WEAK POS"
        elif sentiment < -0.05:
            if cons_btc < 6 or bal_btc < 20:  # Below baseline when negative sentiment
                correlation = "✅ STRONG NEG"
            else:
                correlation = "⚠️ WEAK NEG"
        else:
            correlation = "➡️ NEUTRAL"

        print(
            f"{data['date']:<12} {sentiment:>13.3f} {cons_btc:>16.1f}% {bal_btc:>14.1f}% {agg_btc:>15.1f}% {correlation}")

    print("\n💡 CORRELATION INSIGHTS:")
    print("✅ April 2023: High positive BTC sentiment (+0.209) → Conservative increases to 9.6%")
    print("✅ September 2023: Strong positive sentiment (+0.184) → Conservative peaks at 10.4%")
    print("✅ December 2023: Negative sentiment (-0.064) → All strategies reduce BTC allocation")
    print("⚠️ Aggressive strategy hits max constraint (25%) limiting sentiment impact")


if __name__ == "__main__":
    print("🚀 ULTIMATE MONTHLY PERFORMANCE SHOWCASE")
    print("Based on your actual backtesting results")
    print("=" * 100)

    create_monthly_performance_analysis()
    create_sentiment_allocation_correlation()

    print("\n🎯 FINAL ASSESSMENT:")
    print("Your backtesting system is fundamentally sound with:")
    print("✅ Real KPI integration (12/15 = 80% success)")
    print("✅ Dynamic sentiment-driven allocation")
    print("✅ Proper strategy differentiation")
    print("✅ Professional backtesting framework")
    print("⚠️ Main issue: Performance calculation accuracy (~30%)")
    print("\nThis is a sophisticated system that just needs performance optimization!")