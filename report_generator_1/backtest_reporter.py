# backtest_reporter.py
# Comprehensive report generator for backtesting results

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from typing import Dict, List, Optional
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class BacktestReporter:
    """
    Generate comprehensive backtesting reports in multiple formats
    Creates detailed analysis with visualizations and insights
    """

    def __init__(self, output_dir: str = "backtest_reports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Set up plotting style
        plt.style.use('seaborn-v0_8' if 'seaborn-v0_8' in plt.style.available else 'default')
        sns.set_palette("husl")

        logger.info(f"Backtest Reporter initialized. Output dir: {self.output_dir}")

    def generate_comprehensive_report(self,
                                      backtest_results,
                                      report_name: str = None) -> Dict[str, str]:
        """
        Generate complete backtest report with all components

        Args:
            backtest_results: BacktestResults object from performance_calculator
            report_name: Custom name for report files

        Returns:
            Dict with paths to generated files
        """

        if not report_name:
            report_name = f"backtest_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        logger.info(f"📊 Generating comprehensive report: {report_name}")

        generated_files = {}

        try:
            # 1. Executive Summary (CSV + TXT)
            logger.info("  📋 Creating executive summary...")
            summary_files = self._create_executive_summary(backtest_results, report_name)
            generated_files.update(summary_files)

            # 2. Detailed Performance Analysis (CSV)
            logger.info("  📈 Creating performance analysis...")
            perf_file = self._create_performance_analysis(backtest_results, report_name)
            generated_files['performance_csv'] = perf_file

            # 3. Monthly Results Export (CSV)
            logger.info("  📅 Exporting monthly results...")
            monthly_file = self._export_monthly_results(backtest_results, report_name)
            generated_files['monthly_csv'] = monthly_file

            # 4. Asset Attribution Analysis (CSV)
            logger.info("  🎯 Creating asset attribution...")
            attribution_file = self._create_asset_attribution_report(backtest_results, report_name)
            generated_files['attribution_csv'] = attribution_file

            # 5. Risk Metrics Report (CSV)
            logger.info("  ⚠️ Creating risk analysis...")
            risk_file = self._create_risk_report(backtest_results, report_name)
            generated_files['risk_csv'] = risk_file

            # 6. Sentiment Analysis Report (CSV + JSON)
            logger.info("  🧠 Creating sentiment analysis...")
            sentiment_files = self._create_sentiment_report(backtest_results, report_name)
            generated_files.update(sentiment_files)

            # 7. Visualization Suite (PNG files)
            logger.info("  📊 Creating visualizations...")
            viz_files = self._create_visualizations(backtest_results, report_name)
            generated_files.update(viz_files)

            # 8. Master Report Summary (TXT)
            logger.info("  📄 Creating master summary...")
            master_file = self._create_master_summary(backtest_results, generated_files, report_name)
            generated_files['master_summary'] = master_file

            logger.info(f"✅ Report generation complete! {len(generated_files)} files created")

            return generated_files

        except Exception as e:
            logger.error(f"Report generation failed: {e}")
            raise

    def _create_executive_summary(self, results, report_name: str) -> Dict[str, str]:
        """Create executive summary in multiple formats"""

        perf = results.performance_metrics
        execution = results.execution_summary
        sentiment = results.sentiment_analysis

        # Text summary
        summary_text = f"""
🚀 SENTIMENT-DRIVEN PORTFOLIO BACKTESTING REPORT
═══════════════════════════════════════════════════════════════════════
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Report: {report_name}
Period: 2023 Full Year Analysis

📈 KEY PERFORMANCE METRICS
┌─────────────────────┬─────────────┬─────────────────────────────────┐
│ Metric              │ Our Strategy│ Comments                        │
├─────────────────────┼─────────────┼─────────────────────────────────┤
│ Total Return        │   {perf.get('total_return', 0) * 100:+6.1f}%   │ {'Strong' if perf.get('total_return', 0) > 0.15 else 'Moderate' if perf.get('total_return', 0) > 0.05 else 'Weak':<30} │
│ Annualized Return   │   {perf.get('annualized_return', 0) * 100:+6.1f}%   │ Risk-adjusted performance       │
│ Volatility          │   {perf.get('volatility', 0) * 100:6.1f}%    │ Portfolio risk level            │
│ Sharpe Ratio        │    {perf.get('sharpe_ratio', 0):6.2f}      │ {'Excellent' if perf.get('sharpe_ratio', 0) > 1.2 else 'Good' if perf.get('sharpe_ratio', 0) > 0.8 else 'Fair':<30} │
│ Maximum Drawdown    │   {perf.get('max_drawdown', 0) * 100:6.1f}%    │ Worst loss period               │
│ Win Rate            │   {perf.get('win_rate', 0) * 100:6.1f}%    │ Monthly success rate            │
│ Calmar Ratio        │    {perf.get('calmar_ratio', 0):6.2f}      │ Return/Drawdown ratio           │
└─────────────────────┴─────────────┴─────────────────────────────────┘

🧠 SENTIMENT ANALYSIS PERFORMANCE
├─ KPI Coverage: {execution.get('kpi_coverage_achieved', 'N/A')}
├─ System Grade: {sentiment.get('overall_performance', {}).get('system_grade', 'N/A')}
├─ Avg Correlation: {sentiment.get('overall_performance', {}).get('average_correlation', 0):.2f}
├─ Avg Hit Rate: {sentiment.get('overall_performance', {}).get('average_hit_rate', 0) * 100:.1f}%
├─ Best Asset: {sentiment.get('overall_performance', {}).get('best_asset', 'N/A')}
└─ Worst Asset: {sentiment.get('overall_performance', {}).get('worst_asset', 'N/A')}

⚙️ EXECUTION SUMMARY
├─ Total Runtime: {execution.get('total_execution_time_seconds', 0):.1f} seconds
├─ Months Processed: {execution.get('months_processed', 0)}/12
├─ Success Rate: {(execution.get('successful_months', 0) / max(execution.get('months_processed', 1), 1) * 100):.1f}%
├─ Risk Profile: {execution.get('risk_profile_used', 'N/A')}
└─ Status: {execution.get('backtest_completion_status', 'UNKNOWN')}

💎 KEY INSIGHTS
"""

        # Add insights based on performance
        if perf.get('sharpe_ratio', 0) > 1.0:
            summary_text += "✅ Superior Risk-Adjusted Returns: Strategy shows strong risk-adjusted performance\n"

        if perf.get('max_drawdown', 0) < -0.15:
            summary_text += "⚠️ High Drawdown Risk: Maximum loss exceeded 15%\n"
        elif perf.get('max_drawdown', 0) > -0.10:
            summary_text += "✅ Effective Downside Protection: Drawdown kept under 10%\n"

        if perf.get('win_rate', 0) > 0.7:
            summary_text += "✅ Consistent Performance: High monthly success rate\n"

        if sentiment.get('overall_performance', {}).get('average_correlation', 0) > 0.5:
            summary_text += "✅ Strong Sentiment Signals: KPIs show good predictive power\n"
        else:
            summary_text += "⚠️ Weak Sentiment Signals: KPI effectiveness needs improvement\n"

        # Benchmark comparison
        benchmarks = perf.get('benchmark_comparisons', {})
        if 'nifty_50' in benchmarks:
            nifty_excess = benchmarks['nifty_50'].get('excess_return', 0)
            if nifty_excess > 0:
                summary_text += f"✅ Outperformed Nifty 50: +{nifty_excess * 100:.1f}% excess return\n"
            else:
                summary_text += f"⚠️ Underperformed Nifty 50: {nifty_excess * 100:.1f}% excess return\n"

        # Save text summary
        summary_path = self.output_dir / f"{report_name}_executive_summary.txt"
        with open(summary_path, 'w') as f:
            f.write(summary_text)

        # CSV summary for data analysis
        summary_data = {
            'Metric': ['Total Return', 'Annualized Return', 'Volatility', 'Sharpe Ratio',
                       'Max Drawdown', 'Win Rate', 'Calmar Ratio', 'Months Analyzed'],
            'Value': [
                f"{perf.get('total_return', 0) * 100:.2f}%",
                f"{perf.get('annualized_return', 0) * 100:.2f}%",
                f"{perf.get('volatility', 0) * 100:.2f}%",
                f"{perf.get('sharpe_ratio', 0):.3f}",
                f"{perf.get('max_drawdown', 0) * 100:.2f}%",
                f"{perf.get('win_rate', 0) * 100:.2f}%",
                f"{perf.get('calmar_ratio', 0):.3f}",
                str(perf.get('months_analyzed', 0))
            ]
        }

        summary_df = pd.DataFrame(summary_data)
        csv_path = self.output_dir / f"{report_name}_executive_summary.csv"
        summary_df.to_csv(csv_path, index=False)

        return {
            'executive_summary_txt': str(summary_path),
            'executive_summary_csv': str(csv_path)
        }

    def _create_performance_analysis(self, results, report_name: str) -> str:
        """Create detailed performance analysis CSV"""

        perf = results.performance_metrics
        benchmarks = perf.get('benchmark_comparisons', {})

        # Main performance data
        perf_data = []

        # Strategy metrics
        perf_data.append({
            'Category': 'Returns',
            'Metric': 'Total Return',
            'Strategy': f"{perf.get('total_return', 0) * 100:.2f}%",
            'Nifty_50': f"{benchmarks.get('nifty_50', {}).get('total_return', 0) * 100:.2f}%" if 'nifty_50' in benchmarks else 'N/A',
            'SP_500': f"{benchmarks.get('sp_500', {}).get('total_return', 0) * 100:.2f}%" if 'sp_500' in benchmarks else 'N/A'
        })

        perf_data.append({
            'Category': 'Returns',
            'Metric': 'Annualized Return',
            'Strategy': f"{perf.get('annualized_return', 0) * 100:.2f}%",
            'Nifty_50': f"{benchmarks.get('nifty_50', {}).get('annualized_return', 0) * 100:.2f}%" if 'nifty_50' in benchmarks else 'N/A',
            'SP_500': f"{benchmarks.get('sp_500', {}).get('annualized_return', 0) * 100:.2f}%" if 'sp_500' in benchmarks else 'N/A'
        })

        perf_data.append({
            'Category': 'Risk',
            'Metric': 'Volatility',
            'Strategy': f"{perf.get('volatility', 0) * 100:.2f}%",
            'Nifty_50': f"{benchmarks.get('nifty_50', {}).get('volatility', 0) * 100:.2f}%" if 'nifty_50' in benchmarks else 'N/A',
            'SP_500': f"{benchmarks.get('sp_500', {}).get('volatility', 0) * 100:.2f}%" if 'sp_500' in benchmarks else 'N/A'
        })

        perf_data.append({
            'Category': 'Risk-Adjusted',
            'Metric': 'Sharpe Ratio',
            'Strategy': f"{perf.get('sharpe_ratio', 0):.3f}",
            'Nifty_50': f"{benchmarks.get('nifty_50', {}).get('sharpe_ratio', 0):.3f}" if 'nifty_50' in benchmarks else 'N/A',
            'SP_500': f"{benchmarks.get('sp_500', {}).get('sharpe_ratio', 0):.3f}" if 'sp_500' in benchmarks else 'N/A'
        })

        perf_data.append({
            'Category': 'Drawdown',
            'Metric': 'Maximum Drawdown',
            'Strategy': f"{perf.get('max_drawdown', 0) * 100:.2f}%",
            'Nifty_50': 'N/A',
            'SP_500': 'N/A'
        })

        perf_data.append({
            'Category': 'Success',
            'Metric': 'Win Rate',
            'Strategy': f"{perf.get('win_rate', 0) * 100:.2f}%",
            'Nifty_50': 'N/A',
            'SP_500': 'N/A'
        })

        # Excess returns
        if 'nifty_50' in benchmarks:
            perf_data.append({
                'Category': 'Excess Returns',
                'Metric': 'vs Nifty 50',
                'Strategy': f"{benchmarks['nifty_50'].get('excess_return', 0) * 100:.2f}%",
                'Nifty_50': '0.00%',
                'SP_500': 'N/A'
            })

        if 'sp_500' in benchmarks:
            sp_excess = perf.get('total_return', 0) - benchmarks['sp_500'].get('total_return', 0)
            perf_data.append({
                'Category': 'Excess Returns',
                'Metric': 'vs S&P 500',
                'Strategy': f"{sp_excess * 100:.2f}%",
                'Nifty_50': 'N/A',
                'SP_500': '0.00%'
            })

        # Convert to DataFrame and save
        perf_df = pd.DataFrame(perf_data)
        perf_path = self.output_dir / f"{report_name}_performance_analysis.csv"
        perf_df.to_csv(perf_path, index=False)

        return str(perf_path)

    def _export_monthly_results(self, results, report_name: str) -> str:
        """Export detailed monthly results to CSV"""

        monthly_data = []

        for result in results.monthly_results:
            if 'error' in result:
                continue

            row = {
                'Date': result['date'],
                'Month_Number': result['month_number'],
                'Total_Return_Pct': f"{result['total_return'] * 100:.3f}",
                'Portfolio_Value': f"{result['portfolio_value']:.2f}",

                # Sentiment scores
                'Sentiment_NIFTY50': f"{result['sentiment_scores'].get('NIFTY50', 0):.3f}",
                'Sentiment_Gold': f"{result['sentiment_scores'].get('GOLD', 0):.3f}",
                'Sentiment_Bitcoin': f"{result['sentiment_scores'].get('BITCOIN', 0):.3f}",
                'Sentiment_REIT': f"{result['sentiment_scores'].get('REIT', 0):.3f}",

                # Portfolio allocation
                'Allocation_Equities_Pct': f"{result['allocation'].get('Equities', 0):.2f}",
                'Allocation_Gold_Pct': f"{result['allocation'].get('Gold', 0):.2f}",
                'Allocation_Bitcoin_Pct': f"{result['allocation'].get('Bitcoin', 0):.2f}",
                'Allocation_REITs_Pct': f"{result['allocation'].get('REITs', 0):.2f}",

                # Asset returns
                'Return_Equities_Pct': f"{result['asset_returns'].get('Equities', 0) * 100:.3f}",
                'Return_Gold_Pct': f"{result['asset_returns'].get('Gold', 0) * 100:.3f}",
                'Return_Bitcoin_Pct': f"{result['asset_returns'].get('Bitcoin', 0) * 100:.3f}",
                'Return_REITs_Pct': f"{result['asset_returns'].get('REITs', 0) * 100:.3f}",

                # Benchmark returns
                'Benchmark_Nifty50_Pct': f"{result.get('benchmark_returns', {}).get('nifty_50', 0) * 100:.3f}",
                'Benchmark_SP500_Pct': f"{result.get('benchmark_returns', {}).get('sp_500', 0) * 100:.3f}",
                'Benchmark_Gold_Pct': f"{result.get('benchmark_returns', {}).get('gold', 0) * 100:.3f}",
                'Benchmark_Bitcoin_Pct': f"{result.get('benchmark_returns', {}).get('bitcoin', 0) * 100:.3f}"
            }

            monthly_data.append(row)

        monthly_df = pd.DataFrame(monthly_data)
        monthly_path = self.output_dir / f"{report_name}_monthly_results.csv"
        monthly_df.to_csv(monthly_path, index=False)

        return str(monthly_path)

    def _create_asset_attribution_report(self, results, report_name: str) -> str:
        """Create asset attribution analysis CSV"""

        attribution_data = []

        for asset, data in results.asset_attribution.items():
            attribution_data.append({
                'Asset': asset,
                'Total_Contribution_Pct': f"{data.get('total_contribution', 0) * 100:.3f}",
                'Average_Weight_Pct': f"{data.get('average_weight', 0) * 100:.2f}",
                'Months_Held': data.get('months_held', 0),
                'Best_Month_Contribution_Pct': f"{data.get('best_month_contribution', 0) * 100:.3f}",
                'Worst_Month_Contribution_Pct': f"{data.get('worst_month_contribution', 0) * 100:.3f}",
                'Contribution_Volatility': f"{data.get('contribution_volatility', 0) * 100:.3f}"
            })

        attribution_df = pd.DataFrame(attribution_data)
        attribution_path = self.output_dir / f"{report_name}_asset_attribution.csv"
        attribution_df.to_csv(attribution_path, index=False)

        return str(attribution_path)

    def _create_risk_report(self, results, report_name: str) -> str:
        """Create detailed risk metrics CSV"""

        risk = results.risk_metrics

        risk_data = [
            {'Risk_Metric': 'Value at Risk (95%)', 'Value': f"{risk.get('value_at_risk_95', 0) * 100:.3f}%"},
            {'Risk_Metric': 'Expected Shortfall (95%)', 'Value': f"{risk.get('expected_shortfall_95', 0) * 100:.3f}%"},
            {'Risk_Metric': 'Downside Deviation', 'Value': f"{risk.get('downside_deviation', 0) * 100:.3f}%"},
            {'Risk_Metric': 'Sortino Ratio', 'Value': f"{risk.get('sortino_ratio', 0):.3f}"},
            {'Risk_Metric': 'Max Consecutive Losses', 'Value': str(risk.get('max_consecutive_losses', 0))},
            {'Risk_Metric': 'Pain Index', 'Value': f"{risk.get('pain_index', 0) * 100:.3f}%"},
            {'Risk_Metric': 'Skewness', 'Value': f"{risk.get('skewness', 0):.3f}"},
            {'Risk_Metric': 'Kurtosis', 'Value': f"{risk.get('kurtosis', 0):.3f}"},
            {'Risk_Metric': 'Negative Months', 'Value': str(risk.get('negative_months', 0))},
            {'Risk_Metric': 'Worst Month Return', 'Value': f"{risk.get('worst_month_return', 0) * 100:.3f}%"}
        ]

        risk_df = pd.DataFrame(risk_data)
        risk_path = self.output_dir / f"{report_name}_risk_metrics.csv"
        risk_df.to_csv(risk_path, index=False)

        return str(risk_path)

    def _create_sentiment_report(self, results, report_name: str) -> Dict[str, str]:
        """Create sentiment analysis reports in CSV and JSON"""

        sentiment = results.sentiment_analysis

        # Individual asset performance CSV
        asset_data = []
        for asset, data in sentiment.get('individual_assets', {}).items():
            asset_data.append({
                'Asset': asset,
                'Correlation_with_Returns': f"{data.get('correlation_with_returns', 0):.3f}",
                'Hit_Rate_Pct': f"{data.get('hit_rate', 0) * 100:.1f}",
                'Total_Signals': data.get('total_signals', 0),
                'Non_Neutral_Signals': data.get('non_neutral_signals', 0),
                'Average_Sentiment': f"{data.get('average_sentiment', 0):.3f}",
                'Sentiment_Volatility': f"{data.get('sentiment_volatility', 0):.3f}",
                'Performance_Grade': data.get('grade', 'N/A')
            })

        sentiment_df = pd.DataFrame(asset_data)
        sentiment_csv_path = self.output_dir / f"{report_name}_sentiment_analysis.csv"
        sentiment_df.to_csv(sentiment_csv_path, index=False)

        # Complete sentiment data as JSON for detailed analysis
        sentiment_json_path = self.output_dir / f"{report_name}_sentiment_complete.json"
        with open(sentiment_json_path, 'w') as f:
            json.dump(sentiment, f, indent=2, default=str)

        return {
            'sentiment_csv': str(sentiment_csv_path),
            'sentiment_json': str(sentiment_json_path)
        }

    def _create_visualizations(self, results, report_name: str) -> Dict[str, str]:
        """Create visualization suite"""

        viz_files = {}

        try:
            # 1. Performance Chart
            perf_chart = self._create_performance_chart(results, report_name)
            viz_files['performance_chart'] = perf_chart

            # 2. Asset Allocation Evolution
            allocation_chart = self._create_allocation_chart(results, report_name)
            viz_files['allocation_chart'] = allocation_chart

            # 3. Sentiment Heatmap
            sentiment_heatmap = self._create_sentiment_heatmap(results, report_name)
            viz_files['sentiment_heatmap'] = sentiment_heatmap

            # 4. Drawdown Analysis
            drawdown_chart = self._create_drawdown_chart(results, report_name)
            viz_files['drawdown_chart'] = drawdown_chart

            # 5. Risk-Return Scatter
            risk_return_chart = self._create_risk_return_scatter(results, report_name)
            viz_files['risk_return_chart'] = risk_return_chart

        except Exception as e:
            logger.warning(f"Some visualizations failed: {e}")

        return viz_files

    def _create_performance_chart(self, results, report_name: str) -> str:
        """Create cumulative performance chart"""

        # Extract monthly returns
        dates = []
        strategy_returns = []
        nifty_returns = []
        sp500_returns = []

        for result in results.monthly_results:
            if 'error' in result:
                continue

            dates.append(pd.to_datetime(result['date']))
            strategy_returns.append(result['total_return'])

            benchmarks = result.get('benchmark_returns', {})
            nifty_returns.append(benchmarks.get('nifty_50', 0))
            sp500_returns.append(benchmarks.get('sp_500', 0))

        if not dates:
            return ""

        # Calculate cumulative returns
        strategy_cumulative = np.cumprod([1 + r for r in strategy_returns]) * 100
        nifty_cumulative = np.cumprod([1 + r for r in nifty_returns]) * 100 if any(nifty_returns) else None
        sp500_cumulative = np.cumprod([1 + r for r in sp500_returns]) * 100 if any(sp500_returns) else None

        # Create plot
        plt.figure(figsize=(12, 8))

        plt.plot(dates, strategy_cumulative, linewidth=3, label='Sentiment Strategy', color='#2E86AB')

        if nifty_cumulative is not None:
            plt.plot(dates, nifty_cumulative, linewidth=2, label='Nifty 50', color='#A23B72', alpha=0.8)

        if sp500_cumulative is not None:
            plt.plot(dates, sp500_cumulative, linewidth=2, label='S&P 500', color='#F18F01', alpha=0.8)

        plt.title('Cumulative Performance Comparison - 2023', fontsize=16, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Cumulative Return (Base=100)', fontsize=12)
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # Save chart
        chart_path = self.output_dir / f"{report_name}_performance_chart.png"
        plt.savefig(chart_path, dpi=300, bbox_inches='tight')
        plt.close()

        return str(chart_path)

    def _create_allocation_chart(self, results, report_name: str) -> str:
        """Create asset allocation evolution chart"""

        dates = []
        allocations = {'Equities': [], 'Gold': [], 'Bitcoin': [], 'REITs': []}

        for result in results.monthly_results:
            if 'error' in result:
                continue

            dates.append(pd.to_datetime(result['date']))
            allocation = result['allocation']

            for asset in allocations.keys():
                allocations[asset].append(allocation.get(asset, 0))

        if not dates:
            return ""

        # Create stacked area chart
        plt.figure(figsize=(12, 8))

        # Stack the allocations
        bottom = np.zeros(len(dates))
        colors = ['#2E86AB', '#F18F01', '#C73E1D', '#A23B72']

        for i, (asset, values) in enumerate(allocations.items()):
            plt.fill_between(dates, bottom, bottom + values,
                             label=asset, alpha=0.8, color=colors[i])
            bottom += values

        plt.title('Portfolio Allocation Evolution - 2023', fontsize=16, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Allocation (%)', fontsize=12)
        plt.ylim(0, 100)
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # Save chart
        chart_path = self.output_dir / f"{report_name}_allocation_evolution.png"
        plt.savefig(chart_path, dpi=300, bbox_inches='tight')
        plt.close()

        return str(chart_path)

    def _create_sentiment_heatmap(self, results, report_name: str) -> str:
        """Create sentiment heatmap across months and assets"""

        # Build sentiment matrix
        dates = []
        sentiment_data = {'NIFTY50': [], 'GOLD': [], 'BITCOIN': [], 'REIT': []}

        for result in results.monthly_results:
            if 'error' in result:
                continue

            dates.append(result['date'][:7])  # YYYY-MM format
            sentiments = result['sentiment_scores']

            for asset in sentiment_data.keys():
                sentiment_data[asset].append(sentiments.get(asset, 0))

        if not dates:
            return ""

        # Create DataFrame for heatmap
        sentiment_df = pd.DataFrame(sentiment_data, index=dates)

        # Create heatmap
        plt.figure(figsize=(10, 6))

        sns.heatmap(sentiment_df.T,
                    annot=True,
                    fmt='.2f',
                    cmap='RdYlBu_r',
                    center=0,
                    cbar_kws={'label': 'Sentiment Score'},
                    linewidths=0.5)

        plt.title('Sentiment Score Heatmap - 2023', fontsize=16, fontweight='bold')
        plt.xlabel('Month', fontsize=12)
        plt.ylabel('Asset Class', fontsize=12)
        plt.tight_layout()

        # Save chart
        chart_path = self.output_dir / f"{report_name}_sentiment_heatmap.png"
        plt.savefig(chart_path, dpi=300, bbox_inches='tight')
        plt.close()

        return str(chart_path)

    def _create_drawdown_chart(self, results, report_name: str) -> str:
        """Create drawdown analysis chart"""

        # Extract returns and calculate drawdowns
        returns = [r['total_return'] for r in results.monthly_results if 'error' not in r]
        dates = [pd.to_datetime(r['date']) for r in results.monthly_results if 'error' not in r]

        if not returns:
            return ""

        # Calculate cumulative returns and drawdowns
        cumulative = np.cumprod([1 + r for r in returns])
        running_max = np.maximum.accumulate(cumulative)
        drawdowns = (cumulative - running_max) / running_max * 100

        # Create plot
        plt.figure(figsize=(12, 6))

        plt.fill_between(dates, drawdowns, 0, alpha=0.6, color='red', label='Drawdown')
        plt.axhline(y=0, color='black', linestyle='-', linewidth=1)
        plt.axhline(y=-10, color='orange', linestyle='--', alpha=0.7, label='10% Drawdown')
        plt.axhline(y=-20, color='red', linestyle='--', alpha=0.7, label='20% Drawdown')

        plt.title('Portfolio Drawdown Analysis - 2023', fontsize=16, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Drawdown (%)', fontsize=12)
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # Save chart
        chart_path = self.output_dir / f"{report_name}_drawdown_analysis.png"
        plt.savefig(chart_path, dpi=300, bbox_inches='tight')
        plt.close()

        return str(chart_path)

    def _create_risk_return_scatter(self, results, report_name: str) -> str:
        """Create risk-return scatter plot for assets"""

        # Calculate risk-return for each asset
        asset_stats = {}
        assets = ['Equities', 'Gold', 'Bitcoin', 'REITs']

        for asset in assets:
            returns = []
            weights = []

            for result in results.monthly_results:
                if 'error' in result and asset in result['asset_returns']:
                    returns.append(result['asset_returns'][asset])
                    weights.append(result['allocation'].get(asset, 0) / 100.0)

            if returns:
                avg_return = np.mean(returns) * 12  # Annualized
                volatility = np.std(returns) * np.sqrt(12)  # Annualized
                avg_weight = np.mean(weights)

                asset_stats[asset] = {
                    'return': avg_return,
                    'risk': volatility,
                    'weight': avg_weight
                }

        if not asset_stats:
            return ""

        # Create scatter plot
        plt.figure(figsize=(10, 8))

        colors = ['#2E86AB', '#F18F01', '#C73E1D', '#A23B72']

        for i, (asset, stats) in enumerate(asset_stats.items()):
            plt.scatter(stats['risk'] * 100, stats['return'] * 100,
                        s=stats['weight'] * 1000,  # Size by weight
                        c=colors[i], alpha=0.7, label=asset)

        plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)

        plt.title('Risk-Return Analysis by Asset - 2023', fontsize=16, fontweight='bold')
        plt.xlabel('Annualized Volatility (%)', fontsize=12)
        plt.ylabel('Annualized Return (%)', fontsize=12)
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # Save chart
        chart_path = self.output_dir / f"{report_name}_risk_return_scatter.png"
        plt.savefig(chart_path, dpi=300, bbox_inches='tight')
        plt.close()

        return str(chart_path)

    def _create_master_summary(self, results, generated_files: Dict, report_name: str) -> str:
        """Create master summary file with all report information"""

        summary = f"""
SENTIMENT-DRIVEN PORTFOLIO BACKTESTING - MASTER REPORT
====================================================

Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Report Name: {report_name}
Analysis Period: 2023 Full Year

GENERATED FILES SUMMARY:
{'-' * 30}
"""

        for file_type, file_path in generated_files.items():
            summary += f"{file_type:25}: {Path(file_path).name}\n"

        summary += f"\nTOTAL FILES GENERATED: {len(generated_files)}\n"

        # Add key insights
        perf = results.performance_metrics
        summary += f"""
KEY PERFORMANCE HIGHLIGHTS:
{'-' * 30}
• Total Return: {perf.get('total_return', 0) * 100:+.2f}%
• Sharpe Ratio: {perf.get('sharpe_ratio', 0):.2f}
• Maximum Drawdown: {perf.get('max_drawdown', 0) * 100:.1f}%
• Win Rate: {perf.get('win_rate', 0) * 100:.1f}%

SENTIMENT SYSTEM PERFORMANCE:
{'-' * 30}
• KPI Coverage: {results.execution_summary.get('kpi_coverage_achieved', 'N/A')}
• System Grade: {results.sentiment_analysis.get('overall_performance', {}).get('system_grade', 'N/A')}
• Best Asset Signal: {results.sentiment_analysis.get('overall_performance', {}).get('best_asset', 'N/A')}

NEXT STEPS:
{'-' * 30}
1. Review detailed CSV files for quantitative analysis
2. Examine visualizations for trend identification  
3. Analyze sentiment effectiveness by asset class
4. Consider strategy improvements based on insights

For questions or analysis requests, refer to individual report files.
"""

        master_path = self.output_dir / f"{report_name}_MASTER_SUMMARY.txt"
        with open(master_path, 'w') as f:
            f.write(summary)

        return str(master_path)


# Utility function for quick report generation
def generate_backtest_report(backtest_results, report_name: str = None, output_dir: str = None) -> Dict[str, str]:
    """
    Convenience function to generate complete backtest report

    Args:
        backtest_results: BacktestResults object from performance_calculator
        report_name: Custom report name
        output_dir: Custom output directory

    Returns:
        Dict with paths to all generated files
    """

    reporter = BacktestReporter(output_dir or "backtest_reports")
    return reporter.generate_comprehensive_report(backtest_results, report_name)


# Example usage
if __name__ == "__main__":
    print("🧪 Backtest Reporter - Example Usage")
    print("This module generates comprehensive reports from backtest results")
    print("Use generate_backtest_report() function after running backtest")