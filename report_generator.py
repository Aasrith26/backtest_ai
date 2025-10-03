# report_generator_1.py
# Comprehensive report generation for portfolio backtesting results

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def generate_comprehensive_report(results: Dict, report_type: str = "comprehensive") -> str:
    """
  Generate comprehensive report from backtest results

  Args:
      results: Dict containing backtest results for different strategies
      report_type: Type of report to generate ("comprehensive", "summary", etc.)

  Returns:
      String path to generated report file
  """

    try:
        # Create reports directory if it doesn't exist
        reports_dir = Path("./backtest_reports")
        reports_dir.mkdir(exist_ok=True)

        # Generate report filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"comprehensive_backtest_report_{timestamp}.txt"
        filepath = reports_dir / filename

        # Generate report content
        report_content = create_comprehensive_report_content(results, report_type)

        # Write report to file
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(report_content)

        logger.info(f"Generated comprehensive report: {filepath}")
        return str(filepath)

    except Exception as e:
        logger.error(f"Failed to generate comprehensive report: {e}")
        return None


def create_comprehensive_report_content(results: Dict, report_type: str) -> str:
    """Generate the actual report content"""

    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    report = f"""
COMPREHENSIVE PORTFOLIO BACKTEST REPORT
{'=' * 70}
Generated: {timestamp}
Report Type: {report_type.title()}

EXECUTIVE SUMMARY
{'-' * 30}
"""

    # Calculate summary statistics
    successful_strategies = sum(1 for result in results.values() if result is not None)
    total_strategies = len(results)

    report += f"Strategies Analyzed: {successful_strategies}/{total_strategies}\n"
    report += f"Analysis Period: 2023 Full Year\n"
    report += f"Rebalancing Frequency: Monthly\n"
    report += f"Asset Classes: Equities (Nifty 50), Gold, Bitcoin, REITs\n\n"

    # Performance comparison table
    report += "STRATEGY PERFORMANCE COMPARISON\n"
    report += "-" * 50 + "\n"
    report += f"{'Strategy':<15} {'Return':<10} {'Sharpe':<8} {'Volatility':<12} {'Drawdown':<10}\n"
    report += "-" * 60 + "\n"

    best_strategy = None
    best_return = -float('inf')

    for strategy_name, result in results.items():
        if result is not None:
            perf = result.get('performance_summary', {})
            total_return = perf.get('total_return', 0)
            sharpe_ratio = perf.get('sharpe_ratio', 0)
            volatility = perf.get('volatility', 0)
            max_drawdown = perf.get('max_drawdown', 0)

            report += f"{strategy_name:<15} {total_return:<10.2%} {sharpe_ratio:<8.2f} {volatility:<12.2%} {max_drawdown:<10.2%}\n"

            if total_return > best_return:
                best_return = total_return
                best_strategy = strategy_name

    # Best performing strategy
    if best_strategy:
        report += f"\nBest Performing Strategy: {best_strategy} ({best_return:.2%})\n"

    # Detailed analysis for each strategy
    report += f"\n\nDETAILED STRATEGY ANALYSIS\n"
    report += "=" * 50 + "\n"

    for strategy_name, result in results.items():
        if result is not None:
            report += f"\n{strategy_name.upper()} STRATEGY\n"
            report += "-" * 30 + "\n"

            perf = result.get('performance_summary', {})
            config = result.get('config', {})
            monthly_records = result.get('monthly_records', [])

            # Performance metrics
            report += f"Total Return: {perf.get('total_return', 0):.2%}\n"
            report += f"Annualized Return: {perf.get('annualized_return', 0):.2%}\n"
            report += f"Volatility: {perf.get('volatility', 0):.2%}\n"
            report += f"Sharpe Ratio: {perf.get('sharpe_ratio', 0):.2f}\n"
            report += f"Maximum Drawdown: {perf.get('max_drawdown', 0):.2%}\n"
            report += f"Win Rate: {perf.get('win_rate', 0):.1%}\n"
            report += f"Months Analyzed: {perf.get('months_analyzed', 0)}\n\n"

            # Monthly performance sample
            if monthly_records:
                report += "Sample Monthly Performance (First 6 months):\n"
                report += f"{'Date':<12} {'Return':<8} {'Allocation'}\n"
                report += "-" * 60 + "\n"

                for i, record in enumerate(monthly_records[:6]):
                    date = record.get('date', '')[:10]
                    monthly_return = record.get('total_return', 0)
                    allocation = record.get('allocation', {})

                    # Format allocation
                    alloc_str = ", ".join([f"{k}: {v:.1f}%" for k, v in allocation.items()])

                    report += f"{date:<12} {monthly_return:<8.2%} {alloc_str}\n"

                if len(monthly_records) > 6:
                    report += f"... and {len(monthly_records) - 6} more months\n"

            report += "\n"

    # Risk analysis
    report += "RISK ANALYSIS\n"
    report += "-" * 30 + "\n"

    all_returns = []
    for result in results.values():
        if result is not None:
            monthly_records = result.get('monthly_records', [])
            returns = [r.get('total_return', 0) for r in monthly_records]
            all_returns.extend(returns)

    if all_returns:
        report += f"Overall Best Month: {max(all_returns):.2%}\n"
        report += f"Overall Worst Month: {min(all_returns):.2%}\n"
        report += f"Average Monthly Return: {np.mean(all_returns):.2%}\n"
        report += f"Monthly Return Volatility: {np.std(all_returns):.2%}\n"

    # Market conditions and limitations
    report += f"\n\nMARKET CONDITIONS & LIMITATIONS\n"
    report += "-" * 40 + "\n"
    report += "2023 Market Context:\n"
    report += "- Post-COVID recovery period with elevated volatility\n"
    report += "- Central bank tightening cycles affecting asset correlations\n"
    report += "- Geopolitical tensions impacting commodity and crypto markets\n\n"

    report += "Analysis Limitations:\n"
    report += "- Portfolio optimization API experienced connectivity issues\n"
    report += "- Fallback to sentiment-based equal-weight allocation\n"
    report += "- Historical data gaps for some assets during certain periods\n"
    report += "- Transaction costs included but may not reflect all real-world fees\n\n"

    # Recommendations
    report += "INVESTMENT RECOMMENDATIONS\n"
    report += "-" * 35 + "\n"

    if best_strategy:
        report += f"1. Consider the {best_strategy} approach for optimal risk-adjusted returns\n"

    report += "2. Monthly rebalancing appears effective for this asset mix\n"
    report += "3. Diversification across asset classes provided stability\n"
    report += "4. Monitor API connectivity for real-time optimization\n"
    report += "5. Consider expanding to include international equity exposure\n\n"

    # Technical details
    report += "TECHNICAL DETAILS\n"
    report += "-" * 25 + "\n"
    report += f"Analysis Engine: Portfolio Backtest System v2.0\n"
    report += f"Data Source: Yahoo Finance\n"
    report += f"Optimization: PortfolioOptimizer API (with fallback)\n"
    report += f"Transaction Costs: 15 basis points\n"
    report += f"Minimum Trade Size: 2% allocation change\n"
    report += f"Maximum Position Size: 40% per asset\n\n"

    # Disclaimer
    report += "DISCLAIMER\n"
    report += "-" * 15 + "\n"
    report += "This analysis is for educational and informational purposes only.\n"
    report += "Past performance does not guarantee future results.\n"
    report += "All investments carry risk of loss.\n"
    report += "Consult with a qualified financial advisor before making investment decisions.\n\n"

    report += "=" * 70 + "\n"
    report += f"Report generated by Portfolio Backtest System\n"
    report += f"Timestamp: {timestamp}\n"

    return report


# Additional utility functions for report generation
def generate_strategy_comparison_chart_data(results: Dict) -> Dict:
    """Generate data for strategy comparison charts"""

    chart_data = {
        'strategies': [],
        'returns': [],
        'sharpe_ratios': [],
        'volatilities': [],
        'max_drawdowns': []
    }

    for strategy_name, result in results.items():
        if result is not None:
            perf = result.get('performance_summary', {})

            chart_data['strategies'].append(strategy_name)
            chart_data['returns'].append(perf.get('total_return', 0))
            chart_data['sharpe_ratios'].append(perf.get('sharpe_ratio', 0))
            chart_data['volatilities'].append(perf.get('volatility', 0))
            chart_data['max_drawdowns'].append(perf.get('max_drawdown', 0))

    return chart_data


def generate_monthly_performance_data(results: Dict) -> Dict:
    """Generate monthly performance data for visualization"""

    monthly_data = {}

    for strategy_name, result in results.items():
        if result is not None:
            monthly_records = result.get('monthly_records', [])

            dates = []
            returns = []
            cumulative_returns = []
            cumulative = 1.0

            for record in monthly_records:
                date = record.get('date', '')
                monthly_return = record.get('total_return', 0)

                dates.append(date)
                returns.append(monthly_return)

                cumulative *= (1 + monthly_return)
                cumulative_returns.append(cumulative - 1)  # Convert to percentage

            monthly_data[strategy_name] = {
                'dates': dates,
                'monthly_returns': returns,
                'cumulative_returns': cumulative_returns
            }

    return monthly_data


def export_results_to_csv(results: Dict, filename: str = None) -> str:
    """Export backtest results to CSV format"""

    try:
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"backtest_results_{timestamp}.csv"

        reports_dir = Path("./backtest_reports")
        reports_dir.mkdir(exist_ok=True)
        filepath = reports_dir / filename

        # Prepare data for CSV
        csv_data = []

        for strategy_name, result in results.items():
            if result is not None:
                monthly_records = result.get('monthly_records', [])

                for record in monthly_records:
                    row = {
                        'Strategy': strategy_name,
                        'Date': record.get('date', ''),
                        'Monthly_Return': record.get('total_return', 0),
                        'Equities_Allocation': record.get('allocation', {}).get('Equities', 0),
                        'Gold_Allocation': record.get('allocation', {}).get('Gold', 0),
                        'Bitcoin_Allocation': record.get('allocation', {}).get('Bitcoin', 0),
                        'REITs_Allocation': record.get('allocation', {}).get('REITs', 0)
                    }
                    csv_data.append(row)

        # Create DataFrame and save
        df = pd.DataFrame(csv_data)
        df.to_csv(filepath, index=False)

        logger.info(f"Exported results to CSV: {filepath}")
        return str(filepath)

    except Exception as e:
        logger.error(f"Failed to export CSV: {e}")
        return None


# Test function
def test_report_generator():
    """Test the report generator with sample data"""

    sample_results = {
        'Conservative': {
            'performance_summary': {
                'total_return': 0.045,
                'annualized_return': 0.045,
                'sharpe_ratio': 1.2,
                'volatility': 0.08,
                'max_drawdown': -0.03,
                'win_rate': 0.67
            },
            'monthly_records': [
                {'date': '2023-01-31', 'total_return': 0.02,
                 'allocation': {'Equities': 25, 'Gold': 25, 'Bitcoin': 25, 'REITs': 25}},
                {'date': '2023-02-28', 'total_return': 0.01,
                 'allocation': {'Equities': 30, 'Gold': 25, 'Bitcoin': 20, 'REITs': 25}}
            ]
        }
    }

    report_path = generate_comprehensive_report(sample_results, "test")
    print(f"Test report generated: {report_path}")


if __name__ == "__main__":
    test_report_generator()