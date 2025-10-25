# advanced_backtest_charts.py
"""
Advanced Chart Generation: Expected vs Actual + Strategic Attribution
Creates the missing calibration and allocation charts
"""

import asyncio
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List
import os
from datetime import datetime
from scipy import stats

# Import your backtester components
from portfolio_enhancer.backtester import (
    load_returns_fresh,
    forecast_report_multi_year,
    _market_regime,
    TICKERS
)

# Professional styling
plt.style.use('default')
sns.set_palette("husl")


class AdvancedBacktesterCharts:
    """Generate advanced strategic attribution charts"""

    def __init__(self, output_dir: str = "advanced_charts"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        print(f"📊 AdvancedBacktesterCharts initialized - Output: {output_dir}/")

    async def generate_advanced_charts(self, years: List[int] = [2022, 2023, 2024]):
        """Generate the missing strategic charts"""

        print("🚀 GENERATING ADVANCED STRATEGIC CHARTS")
        print("=" * 60)

        # Load data and results
        print("📈 Loading data and running backtests...")
        returns = load_returns_fresh()
        all_results = await forecast_report_multi_year(years=years, charts=False)

        # A. Allocation over time
        await self._create_allocation_over_time(all_results)

        # B. Expected vs Realized calibration
        await self._create_expected_vs_realized(all_results)

        # C. Regime attribution
        await self._create_regime_attribution(all_results, returns)

        # D. Distribution comparison
        await self._create_return_distributions(all_results, returns, years)

        print(f"\n🎉 Advanced charts generated in: {self.output_dir}/")
        return self.output_dir

    async def _create_allocation_over_time(self, all_results: Dict):
        """A. Allocation over time (stacked area chart)"""

        print("   📊 Creating allocation over time...")

        # Collect all allocation data
        all_dates = []
        all_allocations = []

        for year, results in all_results.items():
            monthly_weights = results.get('monthly_weights', [])
            if monthly_weights:
                for month_idx, weights in enumerate(monthly_weights, 1):
                    date = pd.Timestamp(f"{year}-{month_idx:02d}-01")
                    all_dates.append(date)
                    all_allocations.append(weights)

        if not all_dates:
            print("     ⚠️ No allocation data found")
            return

        # Create DataFrame
        allocation_df = pd.DataFrame(all_allocations, index=all_dates)
        assets = list(allocation_df.columns)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12))
        fig.suptitle('Portfolio Allocation Over Time', fontsize=16, fontweight='bold')

        # Stacked area chart
        ax1.stackplot(allocation_df.index,
                      *[allocation_df[asset] * 100 for asset in assets],
                      labels=assets, alpha=0.8)

        ax1.set_title('Monthly Asset Allocation (Stacked %)')
        ax1.set_ylabel('Allocation (%)')
        ax1.legend(loc='upper right', bbox_to_anchor=(1.15, 1))
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 100)

        # Individual allocation lines
        for asset in assets:
            ax2.plot(allocation_df.index, allocation_df[asset] * 100,
                     label=asset, marker='o', markersize=4, linewidth=2, alpha=0.8)

        ax2.set_title('Individual Asset Allocations Over Time')
        ax2.set_ylabel('Allocation (%)')
        ax2.set_xlabel('Date')
        ax2.legend(loc='upper right', bbox_to_anchor=(1.15, 1))
        ax2.grid(True, alpha=0.3)

        # Highlight major regime changes
        regime_changes = []
        prev_regime = None

        for date in allocation_df.index[::3]:  # Sample every 3 months
            regime, vix = _market_regime(date)
            if regime != prev_regime and prev_regime is not None:
                regime_changes.append((date, regime, vix))
            prev_regime = regime

        # Add regime change annotations
        for date, regime, vix in regime_changes:
            color = {'risk_on': 'green', 'neutral': 'blue', 'risk_off': 'red'}[regime]
            ax1.axvline(date, color=color, alpha=0.5, linestyle='--', linewidth=2)
            ax2.axvline(date, color=color, alpha=0.5, linestyle='--', linewidth=2)

        plt.tight_layout()
        filepath = os.path.join(self.output_dir, "allocation_over_time.png")
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

    async def _create_expected_vs_realized(self, all_results: Dict):
        """B. Expected vs Realized calibration panel"""

        print("   🎯 Creating expected vs realized calibration...")

        # Collect all expected vs realized data
        expected_returns = []
        realized_returns = []
        dates = []

        for year, results in all_results.items():
            monthly_expected = results.get('monthly_expected', [])
            monthly_realized = results.get('monthly_realized', [])

            for i, (exp, real) in enumerate(zip(monthly_expected, monthly_realized)):
                expected_returns.append(exp * 100)  # Convert to %
                realized_returns.append(real * 100)
                dates.append(pd.Timestamp(f"{year}-{i + 1:02d}-01"))

        if not expected_returns:
            print("     ⚠️ No expected vs realized data found")
            return

        expected_returns = np.array(expected_returns)
        realized_returns = np.array(realized_returns)

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Expected vs Realized Returns - Calibration Analysis',
                     fontsize=16, fontweight='bold')

        # 1. Scatter plot with regression
        ax1.scatter(expected_returns, realized_returns, alpha=0.7, s=60,
                    c=range(len(expected_returns)), cmap='viridis')

        # 45-degree line (perfect calibration)
        min_val = min(expected_returns.min(), realized_returns.min())
        max_val = max(expected_returns.max(), realized_returns.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--',
                 label='Perfect Calibration (45°)', linewidth=2)

        # Regression line
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            expected_returns, realized_returns)
        line_x = np.array([min_val, max_val])
        line_y = slope * line_x + intercept
        ax1.plot(line_x, line_y, 'b-',
                 label=f'Regression (slope={slope:.2f}, R²={r_value ** 2:.2f})', linewidth=2)

        ax1.set_xlabel('Expected Return (%)')
        ax1.set_ylabel('Realized Return (%)')
        ax1.set_title('Expected vs Realized Scatter')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Add calibration statistics
        ax1.text(0.05, 0.95,
                 f'Slope: {slope:.3f}\nIntercept: {intercept:.3f}\nR²: {r_value ** 2:.3f}',
                 transform=ax1.transAxes, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        # 2. Time series comparison
        ax2.plot(dates, expected_returns, 'b-o', label='Expected',
                 markersize=4, linewidth=2, alpha=0.8)
        ax2.plot(dates, realized_returns, 'r-o', label='Realized',
                 markersize=4, linewidth=2, alpha=0.8)
        ax2.set_title('Expected vs Realized Over Time')
        ax2.set_ylabel('Return (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. Directional accuracy analysis
        directional_correct = ((expected_returns > 0) & (realized_returns > 0)) | \
                              ((expected_returns < 0) & (realized_returns < 0))
        hit_rate = directional_correct.sum() / len(directional_correct) * 100

        # Monthly hit rates by year
        hit_rates_by_year = {}
        for year in [2022, 2023, 2024]:
            year_mask = [d.year == year for d in dates]
            if any(year_mask):
                year_expected = expected_returns[year_mask]
                year_realized = realized_returns[year_mask]
                year_correct = ((year_expected > 0) & (year_realized > 0)) | \
                               ((year_expected < 0) & (year_realized < 0))
                hit_rates_by_year[year] = year_correct.sum() / len(year_correct) * 100

        years = list(hit_rates_by_year.keys())
        hit_rates = list(hit_rates_by_year.values())

        bars = ax3.bar(years, hit_rates, color='green', alpha=0.7)
        ax3.axhline(50, color='red', linestyle='--', alpha=0.5, label='Random (50%)')
        ax3.set_title(f'Directional Accuracy by Year (Overall: {hit_rate:.1f}%)')
        ax3.set_ylabel('Hit Rate (%)')
        ax3.set_ylim(0, 100)
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        for bar, val in zip(bars, hit_rates):
            ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                     f'{val:.1f}%', ha='center', va='bottom', fontweight='bold')

        # 4. Residual analysis
        residuals = realized_returns - expected_returns
        ax4.scatter(expected_returns, residuals, alpha=0.7, s=60)
        ax4.axhline(0, color='red', linestyle='-', alpha=0.5)
        ax4.set_xlabel('Expected Return (%)')
        ax4.set_ylabel('Residual (Realized - Expected) (%)')
        ax4.set_title('Residual Analysis')
        ax4.grid(True, alpha=0.3)

        # Add residual statistics
        rmse = np.sqrt(np.mean(residuals ** 2))
        mae = np.mean(np.abs(residuals))
        ax4.text(0.05, 0.95, f'RMSE: {rmse:.2f}%\nMAE: {mae:.2f}%',
                 transform=ax4.transAxes, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        plt.tight_layout()
        filepath = os.path.join(self.output_dir, "expected_vs_realized.png")
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

    async def _create_regime_attribution(self, all_results: Dict, returns: pd.DataFrame):
        """C. Regime attribution analysis"""

        print("   🎭 Creating regime attribution...")

        # Collect regime-specific returns
        regime_returns = {'risk_on': [], 'neutral': [], 'risk_off': []}
        regime_counts = {'risk_on': 0, 'neutral': 0, 'risk_off': 0}

        for year, results in all_results.items():
            monthly_realized = results.get('monthly_realized', [])

            for month_idx, monthly_return in enumerate(monthly_realized, 1):
                date = pd.Timestamp(f"{year}-{month_idx:02d}-15")  # Mid-month
                regime, vix = _market_regime(date)

                regime_returns[regime].append(monthly_return * 100)
                regime_counts[regime] += 1

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Regime Attribution Analysis', fontsize=16, fontweight='bold')

        # 1. Average returns by regime
        regime_names = list(regime_returns.keys())
        avg_returns = [np.mean(regime_returns[regime]) if regime_returns[regime] else 0
                       for regime in regime_names]

        colors = {'risk_on': 'green', 'neutral': 'blue', 'risk_off': 'red'}
        bar_colors = [colors[regime] for regime in regime_names]

        bars1 = ax1.bar([r.replace('_', ' ').title() for r in regime_names],
                        avg_returns, color=bar_colors, alpha=0.7)
        ax1.set_title('Average Monthly Return by Regime')
        ax1.set_ylabel('Average Return (%)')
        ax1.grid(True, alpha=0.3)
        ax1.axhline(0, color='black', linewidth=0.5)

        for bar, val in zip(bars1, avg_returns):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                     f'{val:.1f}%', ha='center', va='bottom', fontweight='bold')

        # 2. Return volatility by regime
        regime_volatilities = [np.std(regime_returns[regime]) if regime_returns[regime] else 0
                               for regime in regime_names]

        bars2 = ax2.bar([r.replace('_', ' ').title() for r in regime_names],
                        regime_volatilities, color=bar_colors, alpha=0.7)
        ax2.set_title('Return Volatility by Regime')
        ax2.set_ylabel('Volatility (%)')
        ax2.grid(True, alpha=0.3)

        for bar, val in zip(bars2, regime_volatilities):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                     f'{val:.1f}%', ha='center', va='bottom', fontweight='bold')

        # 3. Regime frequency
        bars3 = ax3.bar([r.replace('_', ' ').title() for r in regime_names],
                        list(regime_counts.values()), color=bar_colors, alpha=0.7)
        ax3.set_title('Frequency by Regime (Months)')
        ax3.set_ylabel('Number of Months')
        ax3.grid(True, alpha=0.3)

        for bar, val in zip(bars3, regime_counts.values()):
            ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                     f'{val}', ha='center', va='bottom', fontweight='bold')

        # 4. Box plots of returns by regime
        box_data = [regime_returns[regime] for regime in regime_names
                    if regime_returns[regime]]
        box_labels = [r.replace('_', ' ').title() for r in regime_names
                      if regime_returns[r]]

        if box_data:
            bp = ax4.boxplot(box_data, labels=box_labels, patch_artist=True)
            for patch, regime in zip(bp['boxes'], regime_names):
                if regime_returns[regime]:  # Only color if has data
                    patch.set_facecolor(colors[regime])
                    patch.set_alpha(0.7)

        ax4.set_title('Return Distribution by Regime')
        ax4.set_ylabel('Monthly Return (%)')
        ax4.grid(True, alpha=0.3)
        ax4.axhline(0, color='black', linewidth=0.5)

        plt.tight_layout()
        filepath = os.path.join(self.output_dir, "regime_attribution.png")
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

    async def _create_return_distributions(self, all_results: Dict, returns: pd.DataFrame, years: List[int]):
        """D. Return distribution comparison with Nifty"""

        print("   📊 Creating return distribution comparison...")

        # Collect strategy returns
        strategy_returns = []
        for year, results in all_results.items():
            monthly_realized = results.get('monthly_realized', [])
            strategy_returns.extend([r * 100 for r in monthly_realized])

        # Get Nifty returns for same period
        nifty_returns = []
        for year in years:
            year_data = returns.loc[f"{year}-01-01":f"{year}-12-31", 'Equities']
            monthly_nifty = year_data.resample('M').apply(lambda x: (1 + x).prod() - 1)
            nifty_returns.extend(monthly_nifty.values * 100)

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Return Distribution Analysis: Strategy vs Nifty',
                     fontsize=16, fontweight='bold')

        # 1. Histogram comparison
        ax1.hist(strategy_returns, bins=20, alpha=0.7, label='Strategy',
                 color='blue', density=True)
        ax1.hist(nifty_returns, bins=20, alpha=0.7, label='Nifty',
                 color='orange', density=True)
        ax1.set_title('Return Distribution Comparison')
        ax1.set_xlabel('Monthly Return (%)')
        ax1.set_ylabel('Density')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Add statistics
        strategy_mean = np.mean(strategy_returns)
        strategy_std = np.std(strategy_returns)
        nifty_mean = np.mean(nifty_returns)
        nifty_std = np.std(nifty_returns)

        ax1.axvline(strategy_mean, color='blue', linestyle='--', alpha=0.8,
                    label=f'Strategy Mean: {strategy_mean:.1f}%')
        ax1.axvline(nifty_mean, color='orange', linestyle='--', alpha=0.8,
                    label=f'Nifty Mean: {nifty_mean:.1f}%')

        # 2. Box plot comparison
        ax2.boxplot([strategy_returns, nifty_returns],
                    labels=['Strategy', 'Nifty'], patch_artist=True)
        ax2.set_title('Return Distribution Box Plot')
        ax2.set_ylabel('Monthly Return (%)')
        ax2.grid(True, alpha=0.3)
        ax2.axhline(0, color='black', linewidth=0.5)

        # 3. Q-Q plot
        from scipy.stats import probplot
        strategy_sorted = np.sort(strategy_returns)
        nifty_sorted = np.sort(nifty_returns)

        # Make same length for comparison
        min_len = min(len(strategy_sorted), len(nifty_sorted))
        strategy_qq = strategy_sorted[-min_len:]
        nifty_qq = nifty_sorted[-min_len:]

        ax3.scatter(nifty_qq, strategy_qq, alpha=0.7, s=30)

        # Add diagonal line
        min_val = min(min(strategy_qq), min(nifty_qq))
        max_val = max(max(strategy_qq), max(nifty_qq))
        ax3.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)

        ax3.set_xlabel('Nifty Quantiles (%)')
        ax3.set_ylabel('Strategy Quantiles (%)')
        ax3.set_title('Q-Q Plot: Strategy vs Nifty')
        ax3.grid(True, alpha=0.3)

        # 4. Statistics comparison table
        ax4.axis('tight')
        ax4.axis('off')

        stats_data = [
            ['Metric', 'Strategy', 'Nifty', 'Difference'],
            ['Mean (%)', f'{strategy_mean:.2f}', f'{nifty_mean:.2f}', f'{strategy_mean - nifty_mean:.2f}'],
            ['Std Dev (%)', f'{strategy_std:.2f}', f'{nifty_std:.2f}', f'{strategy_std - nifty_std:.2f}'],
            ['Sharpe Ratio', f'{strategy_mean / strategy_std:.2f}', f'{nifty_mean / nifty_std:.2f}',
             f'{strategy_mean / strategy_std - nifty_mean / nifty_std:.2f}'],
            ['Skewness', f'{stats.skew(strategy_returns):.2f}', f'{stats.skew(nifty_returns):.2f}',
             f'{stats.skew(strategy_returns) - stats.skew(nifty_returns):.2f}'],
            ['Kurtosis', f'{stats.kurtosis(strategy_returns):.2f}', f'{stats.kurtosis(nifty_returns):.2f}',
             f'{stats.kurtosis(strategy_returns) - stats.kurtosis(nifty_returns):.2f}'],
            ['Min (%)', f'{min(strategy_returns):.1f}', f'{min(nifty_returns):.1f}',
             f'{min(strategy_returns) - min(nifty_returns):.1f}'],
            ['Max (%)', f'{max(strategy_returns):.1f}', f'{max(nifty_returns):.1f}',
             f'{max(strategy_returns) - max(nifty_returns):.1f}']
        ]

        table = ax4.table(cellText=stats_data, cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)

        # Header styling
        for i in range(len(stats_data[0])):
            table[(0, i)].set_facecolor('#40466e')
            table[(0, i)].set_text_props(weight='bold', color='white')

        ax4.set_title('Statistical Comparison', fontsize=12, fontweight='bold', pad=20)

        plt.tight_layout()
        filepath = os.path.join(self.output_dir, "return_distributions.png")
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()


async def main():
    """Main execution function"""

    print("🚀 ADVANCED BACKTESTER CHART GENERATION")
    print("=" * 60)
    print(f"📅 Current time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Initialize chart generator
    chart_gen = AdvancedBacktesterCharts()

    # Generate advanced charts
    output_dir = await chart_gen.generate_advanced_charts(years=[2022, 2023, 2024])

    print("\n🎉 ADVANCED CHART GENERATION COMPLETE!")
    print("=" * 60)
    print(f"📁 Charts saved in: {output_dir}")
    print("📊 Generated Advanced Charts:")

    chart_files = [
        "allocation_over_time.png - Monthly allocation changes with regime shifts",
        "expected_vs_realized.png - Calibration analysis with hit rates",
        "regime_attribution.png - Performance breakdown by market regime",
        "return_distributions.png - Statistical comparison vs Nifty"
    ]

    for chart in chart_files:
        print(f"   ✅ {chart}")

    print(f"\n🎯 KEY INSIGHTS TO LOOK FOR:")
    print("   📈 Allocation timing around regime changes")
    print("   🎯 Calibration quality (slope ≈ 1, R² > 0.5)")
    print("   🎭 Regime attribution effectiveness")
    print("   📊 Risk-adjusted outperformance vs Nifty")


if __name__ == "__main__":
    asyncio.run(main())