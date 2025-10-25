# multi_horizon_expected_vs_realized.py
"""
Multi-Horizon Expected vs Realized Charts
Creates comprehensive Expected vs Realized analysis for Monthly, Quarterly, Half-Yearly, and Yearly horizons
Uses your exact 2024 backtester data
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
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# Import your backtester components
from portfolio_enhancer.backtester import (
    load_returns_fresh,
    forecast_report_multi_year,
    _market_regime
)

# Professional styling
plt.style.use('default')
sns.set_style("whitegrid")


class MultiHorizonExpectedVsRealizedCharts:
    """Create Expected vs Realized charts for all time horizons"""

    def __init__(self, output_dir: str = "multi_horizon_charts"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        print(f"📊 MultiHorizonExpectedVsRealizedCharts initialized - Output: {output_dir}/")

        # Professional color palette
        self.colors = {
            'monthly': '#2E86AB',  # Blue
            'quarterly': '#A23B72',  # Purple
            'half_yearly': '#F18F01',  # Orange
            'yearly': '#43AA8B',  # Green
            'perfect': '#E63946',  # Red
            'background': '#F8F9FA'
        }

    async def create_all_horizon_charts(self):
        """Create Expected vs Realized charts for all time horizons"""

        print("🚀 CREATING MULTI-HORIZON EXPECTED VS REALIZED CHARTS")
        print("=" * 70)

        # Your actual 2024 data from console output
        data_2024 = {
            'monthly': [
                {'period': 'Jan', 'expected': 2.14, 'realized': 1.56},
                {'period': 'Feb', 'expected': 3.47, 'realized': 9.44},
                {'period': 'Mar', 'expected': 4.60, 'realized': 12.21},
                {'period': 'Apr', 'expected': 1.11, 'realized': -2.32},
                {'period': 'May', 'expected': 3.20, 'realized': 4.24},
                {'period': 'Jun', 'expected': 3.14, 'realized': -0.07},
                {'period': 'Jul', 'expected': 3.78, 'realized': 8.10},
                {'period': 'Aug', 'expected': 3.85, 'realized': 5.02},
                {'period': 'Sep', 'expected': 2.27, 'realized': 4.82},
                {'period': 'Oct', 'expected': 2.45, 'realized': -0.12},
                {'period': 'Nov', 'expected': 2.62, 'realized': 8.18},
                {'period': 'Dec', 'expected': 2.39, 'realized': -4.01}
            ],
            'quarterly': [
                {'period': 'Q2', 'expected': 5.87, 'realized': 2.39},
                {'period': 'Q3', 'expected': 12.56, 'realized': 20.44},
                {'period': 'Q4', 'expected': 9.11, 'realized': 4.14}
            ],
            'half_yearly': [
                {'period': 'H1', 'expected': 11.43, 'realized': 24.39},
                {'period': 'H2', 'expected': 20.43, 'realized': 22.96}
            ],
            'yearly': [
                {'period': '2024', 'expected': 29.40, 'realized': 53.71}
            ]
        }

        # Create individual charts for each horizon
        await self._create_individual_horizon_charts(data_2024)

        # Create comprehensive comparison chart
        await self._create_comprehensive_comparison(data_2024)

        print(f"\n🎉 MULTI-HORIZON CHARTS COMPLETE!")

    async def _create_individual_horizon_charts(self, data_2024: Dict):
        """Create individual charts for each time horizon"""

        horizons = ['monthly', 'quarterly', 'half_yearly', 'yearly']

        for horizon in horizons:
            print(f"   📊 Creating {horizon} chart...")

            horizon_data = data_2024[horizon]
            periods = [d['period'] for d in horizon_data]
            expected = [d['expected'] for d in horizon_data]
            realized = [d['realized'] for d in horizon_data]

            # Create figure
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
            fig.patch.set_facecolor(self.colors['background'])
            fig.suptitle(f'2024 {horizon.replace("_", " ").title()} Expected vs Realized Analysis',
                         fontsize=18, fontweight='bold', color='#2F3349')

            # 1. Scatter plot
            self._create_scatter_plot(ax1, expected, realized, periods, horizon)

            # 2. Time series
            self._create_time_series(ax2, periods, expected, realized, horizon)

            # 3. Bar comparison
            self._create_bar_comparison(ax3, periods, expected, realized, horizon)

            # 4. Statistics
            self._create_statistics_table(ax4, expected, realized, horizon)

            plt.tight_layout()
            filename = f"expected_vs_realized_{horizon}_2024.png"
            filepath = os.path.join(self.output_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight',
                        facecolor=self.colors['background'], pad_inches=0.2)
            plt.close()

    async def _create_comprehensive_comparison(self, data_2024: Dict):
        """Create comprehensive comparison across all horizons"""

        print("   🎯 Creating comprehensive multi-horizon comparison...")

        # Create large figure
        fig = plt.figure(figsize=(24, 16))
        fig.patch.set_facecolor(self.colors['background'])

        # Create complex grid
        gs = GridSpec(4, 6, figure=fig, hspace=0.4, wspace=0.3,
                      height_ratios=[1.2, 1, 0.8, 0.6])

        # Main title
        fig.suptitle('2024 Multi-Horizon Expected vs Realized Performance Analysis',
                     fontsize=24, fontweight='bold', color='#2F3349', y=0.95)

        # 1. Combined scatter plot (Top Left - Large)
        ax_combined = fig.add_subplot(gs[0, 0:3])
        self._create_combined_scatter(ax_combined, data_2024)

        # 2. Horizon comparison bars (Top Right)
        ax_horizon = fig.add_subplot(gs[0, 3:6])
        self._create_horizon_comparison(ax_horizon, data_2024)

        # 3. Individual horizon scatter plots (Middle Row)
        axes_individual = []
        horizons = ['monthly', 'quarterly', 'half_yearly', 'yearly']
        horizon_titles = ['Monthly (12 periods)', 'Quarterly (3 periods)',
                          'Half-Yearly (2 periods)', 'Yearly (1 period)']

        for i, (horizon, title) in enumerate(zip(horizons, horizon_titles)):
            ax = fig.add_subplot(gs[1, i:i + 1])
            axes_individual.append(ax)

            horizon_data = data_2024[horizon]
            expected = [d['expected'] for d in horizon_data]
            realized = [d['realized'] for d in horizon_data]
            periods = [d['period'] for d in horizon_data]

            self._create_mini_scatter(ax, expected, realized, periods, horizon, title)

        # 4. Calibration quality by horizon (Bottom Left)
        ax_calibration = fig.add_subplot(gs[2, 0:3])
        self._create_calibration_by_horizon(ax_calibration, data_2024)

        # 5. Performance attribution (Bottom Right)
        ax_attribution = fig.add_subplot(gs[2, 3:6])
        self._create_performance_attribution(ax_attribution, data_2024)

        # 6. Summary statistics table (Bottom Full)
        ax_summary = fig.add_subplot(gs[3, 0:6])
        self._create_comprehensive_summary(ax_summary, data_2024)

        # Save comprehensive chart
        filename = "expected_vs_realized_comprehensive_all_horizons_2024.png"
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight',
                    facecolor=self.colors['background'], pad_inches=0.3)
        plt.close()

    def _create_scatter_plot(self, ax, expected, realized, periods, horizon):
        """Create scatter plot for specific horizon"""

        color = self.colors[horizon]

        # Scatter plot
        scatter = ax.scatter(expected, realized, s=200, c=color, alpha=0.8,
                             edgecolors='white', linewidth=2)

        # Add period labels
        for i, (exp, real, period) in enumerate(zip(expected, realized, periods)):
            ax.annotate(period, (exp, real), xytext=(0, 0),
                        textcoords='offset points',
                        fontsize=10, fontweight='bold', color='white',
                        ha='center', va='center')

        # Perfect calibration line
        min_val = min(min(expected), min(realized)) - 2
        max_val = max(max(expected), max(realized)) + 2
        ax.plot([min_val, max_val], [min_val, max_val],
                color=self.colors['perfect'], linestyle='--', linewidth=2,
                label='Perfect Calibration')

        # Regression line
        if len(expected) > 1:
            slope, intercept, r_value, _, _ = stats.linregress(expected, realized)
            line_x = np.array([min_val, max_val])
            line_y = slope * line_x + intercept
            ax.plot(line_x, line_y, color='black', linewidth=2,
                    label=f'Regression (R²={r_value ** 2:.3f})')

        ax.set_xlabel('Expected Return (%)', fontweight='bold')
        ax.set_ylabel('Realized Return (%)', fontweight='bold')
        ax.set_title(f'{horizon.replace("_", " ").title()} Expected vs Realized', fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Add zero lines
        ax.axhline(0, color='black', linestyle='-', alpha=0.3)
        ax.axvline(0, color='black', linestyle='-', alpha=0.3)

    def _create_time_series(self, ax, periods, expected, realized, horizon):
        """Create time series for specific horizon"""

        x_pos = range(len(periods))

        ax.plot(x_pos, expected, 'o-', color=self.colors['monthly'],
                linewidth=3, markersize=8, label='Expected', markerfacecolor='white')
        ax.plot(x_pos, realized, 's-', color=self.colors[horizon],
                linewidth=3, markersize=8, label='Realized', markerfacecolor='white')

        # Fill between
        ax.fill_between(x_pos, expected, realized, alpha=0.2, color='gray')

        ax.set_xticks(x_pos)
        ax.set_xticklabels(periods)
        ax.set_ylabel('Return (%)', fontweight='bold')
        ax.set_title(f'{horizon.replace("_", " ").title()} Timeline', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color='black', alpha=0.3)

    def _create_bar_comparison(self, ax, periods, expected, realized, horizon):
        """Create bar comparison for specific horizon"""

        x_pos = np.arange(len(periods))
        width = 0.35

        bars1 = ax.bar(x_pos - width / 2, expected, width,
                       label='Expected', color=self.colors['monthly'], alpha=0.7)
        bars2 = ax.bar(x_pos + width / 2, realized, width,
                       label='Realized', color=self.colors[horizon], alpha=0.8)

        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2.,
                        height + (0.5 if height >= 0 else -1.5),
                        f'{height:.1f}%', ha='center',
                        va='bottom' if height >= 0 else 'top',
                        fontweight='bold', fontsize=10)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(periods)
        ax.set_ylabel('Return (%)', fontweight='bold')
        ax.set_title(f'{horizon.replace("_", " ").title()} Comparison', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        ax.axhline(0, color='black', linewidth=1)

    def _create_statistics_table(self, ax, expected, realized, horizon):
        """Create statistics table for specific horizon"""

        ax.axis('off')

        # Calculate statistics
        if len(expected) > 1:
            correlation = np.corrcoef(expected, realized)[0, 1]
            slope, intercept, r_value, _, _ = stats.linregress(expected, realized)
        else:
            correlation = 1.0 if expected[0] * realized[0] > 0 else -1.0
            slope, intercept, r_value = 1.0, 0.0, 1.0

        mae = np.mean([abs(r - e) for r, e in zip(realized, expected)])
        bias = np.mean([r - e for r, e in zip(realized, expected)])
        hit_rate = sum([(e > 0) == (r > 0) for e, r in zip(expected, realized)]) / len(expected) * 100

        # Expected vs Realized totals
        total_expected = sum(expected)
        total_realized = sum(realized)
        outperformance = total_realized - total_expected

        stats_data = [
            ['Metric', 'Value'],
            ['Periods', f'{len(expected)}'],
            ['Correlation', f'{correlation:.3f}'],
            ['R-Squared', f'{r_value ** 2:.3f}'],
            ['Hit Rate', f'{hit_rate:.1f}%'],
            ['MAE', f'{mae:.2f}%'],
            ['Bias', f'{bias:.2f}%'],
            ['Expected Total', f'{total_expected:.1f}%'],
            ['Realized Total', f'{total_realized:.1f}%'],
            ['Outperformance', f'{outperformance:+.1f}%']
        ]

        table = ax.table(cellText=stats_data, cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(0.8, 1.8)

        # Style header
        for i in range(len(stats_data[0])):
            table[(0, i)].set_facecolor(self.colors[horizon])
            table[(0, i)].set_text_props(weight='bold', color='white')

        ax.set_title(f'{horizon.replace("_", " ").title()} Statistics',
                     fontweight='bold', pad=20)

    def _create_combined_scatter(self, ax, data_2024):
        """Create combined scatter plot for all horizons"""

        horizons = ['monthly', 'quarterly', 'half_yearly', 'yearly']
        horizon_labels = ['Monthly', 'Quarterly', 'Half-Yearly', 'Yearly']

        # Plot all horizons on same scatter
        for horizon, label in zip(horizons, horizon_labels):
            horizon_data = data_2024[horizon]
            expected = [d['expected'] for d in horizon_data]
            realized = [d['realized'] for d in horizon_data]

            ax.scatter(expected, realized, s=150, c=self.colors[horizon],
                       alpha=0.7, label=f'{label} ({len(expected)})',
                       edgecolors='white', linewidth=1)

        # Perfect calibration line
        all_exp = [d['expected'] for horizon in horizons for d in data_2024[horizon]]
        all_real = [d['realized'] for horizon in horizons for d in data_2024[horizon]]

        min_val = min(min(all_exp), min(all_real)) - 2
        max_val = max(max(all_exp), max(all_real)) + 2

        ax.plot([min_val, max_val], [min_val, max_val],
                color=self.colors['perfect'], linestyle='--', linewidth=3,
                label='Perfect Calibration', alpha=0.8)

        ax.set_xlabel('Expected Return (%)', fontsize=14, fontweight='bold')
        ax.set_ylabel('Realized Return (%)', fontsize=14, fontweight='bold')
        ax.set_title('All Horizons Combined - Expected vs Realized',
                     fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left')

        # Add zero lines
        ax.axhline(0, color='black', linestyle='-', alpha=0.3)
        ax.axvline(0, color='black', linestyle='-', alpha=0.3)

    def _create_horizon_comparison(self, ax, data_2024):
        """Create horizon comparison bars"""

        horizons = ['monthly', 'quarterly', 'half_yearly', 'yearly']
        horizon_labels = ['Monthly\n(12 periods)', 'Quarterly\n(3 periods)',
                          'Half-Yearly\n(2 periods)', 'Yearly\n(1 period)']

        # Calculate average performance by horizon
        avg_expected = []
        avg_realized = []
        total_expected = []
        total_realized = []

        for horizon in horizons:
            horizon_data = data_2024[horizon]
            expected = [d['expected'] for d in horizon_data]
            realized = [d['realized'] for d in horizon_data]

            avg_expected.append(np.mean(expected))
            avg_realized.append(np.mean(realized))
            total_expected.append(sum(expected))
            total_realized.append(sum(realized))

        x_pos = np.arange(len(horizons))
        width = 0.35

        # Total performance bars
        bars1 = ax.bar(x_pos - width / 2, total_expected, width,
                       label='Total Expected', color='lightblue', alpha=0.7)
        bars2 = ax.bar(x_pos + width / 2, total_realized, width,
                       label='Total Realized',
                       color=[self.colors[h] for h in horizons], alpha=0.8)

        # Add value labels
        for i, (exp, real) in enumerate(zip(total_expected, total_realized)):
            ax.text(i - width / 2, exp + 1, f'{exp:.1f}%',
                    ha='center', va='bottom', fontweight='bold', fontsize=10)
            ax.text(i + width / 2, real + 1, f'{real:.1f}%',
                    ha='center', va='bottom', fontweight='bold', fontsize=10)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(horizon_labels)
        ax.set_ylabel('Cumulative Return (%)', fontweight='bold')
        ax.set_title('Performance by Forecast Horizon', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

    def _create_mini_scatter(self, ax, expected, realized, periods, horizon, title):
        """Create mini scatter plot for individual horizon"""

        color = self.colors[horizon]

        ax.scatter(expected, realized, s=100, c=color, alpha=0.8,
                   edgecolors='white', linewidth=1)

        # Perfect line
        if expected and realized:
            min_val = min(min(expected), min(realized)) - 1
            max_val = max(max(expected), max(realized)) + 1
            ax.plot([min_val, max_val], [min_val, max_val],
                    'r--', alpha=0.5, linewidth=1)

        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=9)

        if expected and realized:
            ax.set_xlim(min_val, max_val)
            ax.set_ylim(min_val, max_val)

    def _create_calibration_by_horizon(self, ax, data_2024):
        """Create calibration quality by horizon"""

        horizons = ['monthly', 'quarterly', 'half_yearly', 'yearly']
        horizon_labels = ['Monthly', 'Quarterly', 'Half-Yearly', 'Yearly']

        correlations = []
        r_squareds = []
        hit_rates = []
        maes = []

        for horizon in horizons:
            horizon_data = data_2024[horizon]
            expected = [d['expected'] for d in horizon_data]
            realized = [d['realized'] for d in horizon_data]

            if len(expected) > 1:
                corr = np.corrcoef(expected, realized)[0, 1]
                _, _, r_val, _, _ = stats.linregress(expected, realized)
                r_sq = r_val ** 2
            else:
                corr = 1.0 if expected[0] * realized[0] > 0 else -1.0
                r_sq = 1.0

            hit_rate = sum([(e > 0) == (r > 0) for e, r in zip(expected, realized)]) / len(expected) * 100
            mae = np.mean([abs(r - e) for r, e in zip(realized, expected)])

            correlations.append(corr)
            r_squareds.append(r_sq)
            hit_rates.append(hit_rate)
            maes.append(mae)

        # Create grouped bar chart
        x_pos = np.arange(len(horizons))
        width = 0.2

        bars1 = ax.bar(x_pos - 1.5 * width, correlations, width,
                       label='Correlation', alpha=0.8)
        bars2 = ax.bar(x_pos - 0.5 * width, r_squareds, width,
                       label='R-Squared', alpha=0.8)
        bars3 = ax.bar(x_pos + 0.5 * width, [h / 100 for h in hit_rates], width,
                       label='Hit Rate (÷100)', alpha=0.8)
        bars4 = ax.bar(x_pos + 1.5 * width, [m / 10 for m in maes], width,
                       label='MAE (÷10)', alpha=0.8)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(horizon_labels)
        ax.set_ylabel('Metric Value', fontweight='bold')
        ax.set_title('Calibration Quality by Horizon', fontweight='bold')
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')

    def _create_performance_attribution(self, ax, data_2024):
        """Create performance attribution chart"""

        horizons = ['monthly', 'quarterly', 'half_yearly', 'yearly']
        horizon_labels = ['Monthly', 'Quarterly', 'Half-Yearly', 'Yearly']

        expected_totals = []
        realized_totals = []
        outperformance = []

        for horizon in horizons:
            horizon_data = data_2024[horizon]
            expected = [d['expected'] for d in horizon_data]
            realized = [d['realized'] for d in horizon_data]

            exp_total = sum(expected)
            real_total = sum(realized)

            expected_totals.append(exp_total)
            realized_totals.append(real_total)
            outperformance.append(real_total - exp_total)

        # Create stacked bar chart
        x_pos = np.arange(len(horizons))

        bars1 = ax.bar(x_pos, expected_totals, label='Expected',
                       color='lightgray', alpha=0.7)
        bars2 = ax.bar(x_pos, outperformance, bottom=expected_totals,
                       label='Outperformance',
                       color=[self.colors[h] for h in horizons], alpha=0.8)

        # Add total labels
        for i, (exp, real) in enumerate(zip(expected_totals, realized_totals)):
            ax.text(i, real + 1, f'{real:.1f}%',
                    ha='center', va='bottom', fontweight='bold')

        ax.set_xticks(x_pos)
        ax.set_xticklabels(horizon_labels)
        ax.set_ylabel('Cumulative Return (%)', fontweight='bold')
        ax.set_title('Performance Attribution by Horizon', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

    def _create_comprehensive_summary(self, ax, data_2024):
        """Create comprehensive summary table"""

        ax.axis('off')

        horizons = ['monthly', 'quarterly', 'half_yearly', 'yearly']
        horizon_labels = ['Monthly', 'Quarterly', 'Half-Yearly', 'Yearly']

        summary_data = [['Horizon', 'Periods', 'Expected Total', 'Realized Total',
                         'Outperformance', 'Correlation', 'Hit Rate', 'MAE']]

        for horizon, label in zip(horizons, horizon_labels):
            horizon_data = data_2024[horizon]
            expected = [d['expected'] for d in horizon_data]
            realized = [d['realized'] for d in horizon_data]

            periods = len(expected)
            exp_total = sum(expected)
            real_total = sum(realized)
            outperf = real_total - exp_total

            if len(expected) > 1:
                corr = np.corrcoef(expected, realized)[0, 1]
            else:
                corr = 1.0 if expected[0] * realized[0] > 0 else -1.0

            hit_rate = sum([(e > 0) == (r > 0) for e, r in zip(expected, realized)]) / len(expected) * 100
            mae = np.mean([abs(r - e) for r, e in zip(realized, expected)])

            summary_data.append([
                label, f'{periods}', f'{exp_total:.1f}%', f'{real_total:.1f}%',
                f'{outperf:+.1f}%', f'{corr:.3f}', f'{hit_rate:.0f}%', f'{mae:.1f}%'
            ])

        table = ax.table(cellText=summary_data, cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(12)
        table.scale(1, 2.5)

        # Style header
        for i in range(len(summary_data[0])):
            table[(0, i)].set_facecolor('#2F3349')
            table[(0, i)].set_text_props(weight='bold', color='white')

        # Color rows by horizon
        for i, horizon in enumerate(horizons, 1):
            for j in range(len(summary_data[0])):
                table[(i, j)].set_facecolor(self.colors[horizon])
                table[(i, j)].set_alpha(0.3)

        ax.set_title('Comprehensive Multi-Horizon Performance Summary',
                     fontsize=16, fontweight='bold', pad=30)


async def main():
    """Main execution function"""

    print("🚀 MULTI-HORIZON EXPECTED VS REALIZED CHART GENERATION")
    print("=" * 70)

    chart_gen = MultiHorizonExpectedVsRealizedCharts()

    # Generate all horizon charts
    await chart_gen.create_all_horizon_charts()

    print(f"\n🎉 ALL MULTI-HORIZON CHARTS COMPLETE!")
    print("📊 Generated Charts:")
    print("   ✅ expected_vs_realized_monthly_2024.png")
    print("   ✅ expected_vs_realized_quarterly_2024.png")
    print("   ✅ expected_vs_realized_half_yearly_2024.png")
    print("   ✅ expected_vs_realized_yearly_2024.png")
    print("   ✅ expected_vs_realized_comprehensive_all_horizons_2024.png")
    print("💼 Ready for comprehensive investment presentations!")


if __name__ == "__main__":
    asyncio.run(main())