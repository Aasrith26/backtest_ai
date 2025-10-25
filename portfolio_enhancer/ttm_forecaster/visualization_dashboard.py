# portfolio_enhancer/ttm_forecaster/visualization_dashboard.py
"""
Visualization Dashboard for TTM Results
Creates publication-quality charts for asset forecasts and portfolio performance.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Optional
import os
import logging

logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['legend.fontsize'] = 10


class VisualizationDashboard:
    """
    Create publication-quality charts for TTM forecasting results.

    Usage:
        dashboard = VisualizationDashboard()
        dashboard.plot_actual_vs_predicted(forecast_df, 'Equities', 'output.png')
        dashboard.generate_full_dashboard('2023', 'results/2023_backtesting')
    """

    def __init__(self, style='whitegrid'):
        """
        Args:
            style: Seaborn style ('whitegrid', 'darkgrid', 'white', 'dark', 'ticks')
        """
        sns.set_style(style)
        logger.info("VisualizationDashboard initialized")

    def plot_actual_vs_predicted(
            self,
            forecast_df: pd.DataFrame,
            asset_name: str,
            save_path: str,
            metrics: Optional[Dict] = None,
            show_uncertainty: bool = True
    ):
        """
        Time series plot: Actual vs Predicted returns with confidence bands.

        Args:
            forecast_df: DataFrame with columns [date, actual_return, predicted_return, p10, p90]
            asset_name: Asset name for title
            save_path: Path to save PNG
            metrics: Optional metrics dict to display
            show_uncertainty: Whether to show p10-p90 bands
        """
        fig, ax = plt.subplots(figsize=(16, 8))

        # Convert date to datetime
        forecast_df = forecast_df.copy()
        forecast_df['date'] = pd.to_datetime(forecast_df['date'])

        # Plot actual returns
        ax.plot(
            forecast_df['date'],
            forecast_df['actual_return'] * 100,  # Convert to percentage
            color='#2E86AB',
            linewidth=2,
            label='Actual Returns',
            marker='o',
            markersize=4,
            alpha=0.9
        )

        # Plot predicted returns
        ax.plot(
            forecast_df['date'],
            forecast_df['predicted_return'] * 100,
            color='#A23B72',
            linewidth=2,
            label='TTM Predicted',
            linestyle='--',
            marker='s',
            markersize=3,
            alpha=0.8
        )

        # Show uncertainty bands (p10-p90)
        if show_uncertainty and 'p10' in forecast_df.columns and 'p90' in forecast_df.columns:
            ax.fill_between(
                forecast_df['date'],
                forecast_df['p10'] * 100,
                forecast_df['p90'] * 100,
                color='gray',
                alpha=0.2,
                label='10th-90th Percentile'
            )

        # Zero line
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.3)

        # Formatting
        ax.set_xlabel('Date', fontsize=13, fontweight='bold')
        ax.set_ylabel('Weekly Return (%)', fontsize=13, fontweight='bold')
        ax.set_title(
            f'{asset_name} - Actual vs TTM Predicted Returns (2023)',
            fontsize=16,
            fontweight='bold',
            pad=20
        )

        ax.legend(loc='upper left', framealpha=0.95, fontsize=11)
        ax.grid(True, alpha=0.3)

        # Add metrics text box
        if metrics:
            textstr = '\n'.join([
                f"IC: {metrics.get('ic', 0):.3f}",
                f"RMSE: {metrics.get('rmse', 0) * 100:.2f}%",
                f"Hit Rate: {metrics.get('hit_rate', 0):.1f}%",
                f"MAE: {metrics.get('mae', 0) * 100:.2f}%"
            ])
            props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
            ax.text(
                0.98, 0.97,
                textstr,
                transform=ax.transAxes,
                fontsize=11,
                verticalalignment='top',
                horizontalalignment='right',
                bbox=props
            )

        # Rotate x-axis labels
        plt.xticks(rotation=45, ha='right')

        # Tight layout
        plt.tight_layout()

        # Save
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"✓ Saved chart: {save_path}")

    def plot_forecast_accuracy_comparison(
            self,
            metrics_df: pd.DataFrame,
            save_path: str
    ):
        """
        Bar chart comparing IC, RMSE, Hit Rate across assets.

        Args:
            metrics_df: DataFrame with columns [asset, ic, rmse, hit_rate]
            save_path: Path to save PNG
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        assets = metrics_df['asset'].values
        colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']

        # IC chart
        axes[0].bar(assets, metrics_df['ic'].values, color=colors, alpha=0.8, edgecolor='black')
        axes[0].axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        axes[0].set_ylabel('Information Coefficient', fontsize=12, fontweight='bold')
        axes[0].set_title('Forecast Correlation (IC)', fontsize=14, fontweight='bold')
        axes[0].set_ylim([0, max(metrics_df['ic'].values) * 1.2])
        axes[0].grid(axis='y', alpha=0.3)

        # Add value labels
        for i, (asset, ic) in enumerate(zip(assets, metrics_df['ic'].values)):
            axes[0].text(i, ic + 0.01, f'{ic:.3f}', ha='center', va='bottom', fontweight='bold')

        # RMSE chart
        rmse_pct = metrics_df['rmse'].values * 100  # Convert to percentage
        axes[1].bar(assets, rmse_pct, color=colors, alpha=0.8, edgecolor='black')
        axes[1].set_ylabel('Root Mean Squared Error (%)', fontsize=12, fontweight='bold')
        axes[1].set_title('Forecast Error (RMSE)', fontsize=14, fontweight='bold')
        axes[1].set_ylim([0, max(rmse_pct) * 1.2])
        axes[1].grid(axis='y', alpha=0.3)

        # Add value labels
        for i, (asset, rmse) in enumerate(zip(assets, rmse_pct)):
            axes[1].text(i, rmse + 0.1, f'{rmse:.2f}%', ha='center', va='bottom', fontweight='bold')

        # Hit Rate chart
        axes[2].bar(assets, metrics_df['hit_rate'].values, color=colors, alpha=0.8, edgecolor='black')
        axes[2].axhline(y=50, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Random (50%)')
        axes[2].set_ylabel('Hit Rate (%)', fontsize=12, fontweight='bold')
        axes[2].set_title('Directional Accuracy', fontsize=14, fontweight='bold')
        axes[2].set_ylim([45, 65])
        axes[2].legend(loc='lower right')
        axes[2].grid(axis='y', alpha=0.3)

        # Add value labels
        for i, (asset, hr) in enumerate(zip(assets, metrics_df['hit_rate'].values)):
            axes[2].text(i, hr + 0.5, f'{hr:.1f}%', ha='center', va='bottom', fontweight='bold')

        # Overall title
        fig.suptitle('TTM Forecast Accuracy Comparison Across Assets',
                     fontsize=16, fontweight='bold', y=1.02)

        plt.tight_layout()

        # Save
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"✓ Saved comparison chart: {save_path}")

    def plot_portfolio_performance(
            self,
            portfolio_results: pd.DataFrame,
            save_path: str,
            benchmark_returns: Optional[pd.Series] = None
    ):
        """
        Cumulative return chart with drawdown overlay.

        Args:
            portfolio_results: DataFrame with columns [date, portfolio_return]
            save_path: Path to save PNG
            benchmark_returns: Optional benchmark returns for comparison
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10),
                                       gridspec_kw={'height_ratios': [3, 1]})

        # Calculate cumulative returns
        portfolio_results = portfolio_results.copy()
        portfolio_results['date'] = pd.to_datetime(portfolio_results['date'])
        portfolio_results['cumulative_return'] = (1 + portfolio_results['portfolio_return']).cumprod() - 1

        # Plot cumulative returns
        ax1.plot(
            portfolio_results['date'],
            portfolio_results['cumulative_return'] * 100,
            color='#2E86AB',
            linewidth=2.5,
            label='TTM-Optimized Portfolio',
            marker='o',
            markersize=3
        )

        # Plot benchmark if provided
        if benchmark_returns is not None:
            benchmark_cum = (1 + benchmark_returns).cumprod() - 1
            ax1.plot(
                portfolio_results['date'],
                benchmark_cum * 100,
                color='gray',
                linewidth=2,
                label='Equal-Weight Benchmark',
                linestyle='--',
                alpha=0.7
            )

        ax1.set_ylabel('Cumulative Return (%)', fontsize=13, fontweight='bold')
        ax1.set_title('TTM-Optimized Portfolio Performance', fontsize=16, fontweight='bold', pad=20)
        ax1.legend(loc='upper left', framealpha=0.95, fontsize=11)
        ax1.grid(True, alpha=0.3)
        ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.3)

        # Calculate drawdown
        cumulative = 1 + portfolio_results['portfolio_return'].cumsum()
        running_max = cumulative.cummax()
        drawdown = ((cumulative - running_max) / running_max) * 100

        # Plot drawdown
        ax2.fill_between(
            portfolio_results['date'],
            drawdown,
            0,
            color='#C73E1D',
            alpha=0.6,
            label='Drawdown'
        )
        ax2.set_xlabel('Date', fontsize=13, fontweight='bold')
        ax2.set_ylabel('Drawdown (%)', fontsize=13, fontweight='bold')
        ax2.set_title('Portfolio Drawdown', fontsize=14, fontweight='bold')
        ax2.legend(loc='lower right', framealpha=0.95, fontsize=11)
        ax2.grid(True, alpha=0.3)

        # Rotate x-axis labels
        for ax in [ax1, ax2]:
            plt.sca(ax)
            plt.xticks(rotation=45, ha='right')

        plt.tight_layout()

        # Save
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"✓ Saved portfolio performance chart: {save_path}")

    def generate_full_dashboard(
            self,
            forecasts_dict: Dict[str, pd.DataFrame],
            metrics_df: pd.DataFrame,
            output_dir: str,
            year: str,
            portfolio_results: Optional[pd.DataFrame] = None
    ):
        """
        Generate all charts and save to output_dir.

        Args:
            forecasts_dict: {asset_name: forecast_df}
            metrics_df: DataFrame with metrics for all assets
            output_dir: Directory to save charts
            year: Year for title (e.g., '2023')
            portfolio_results: Optional portfolio performance data
        """
        logger.info(f"\n{'=' * 70}")
        logger.info(f"Generating visualization dashboard for {year}")
        logger.info(f"Output directory: {output_dir}")
        logger.info(f"{'=' * 70}\n")

        # Create output directories
        asset_forecasts_dir = os.path.join(output_dir, 'asset_forecasts')
        os.makedirs(asset_forecasts_dir, exist_ok=True)

        # 1. Individual asset charts (4 charts)
        logger.info("Creating individual asset forecast charts...")
        for asset_name, forecast_df in forecasts_dict.items():
            # Get metrics for this asset
            asset_metrics = metrics_df[metrics_df['asset'] == asset_name].iloc[0].to_dict()

            # Create chart
            save_path = os.path.join(
                asset_forecasts_dir,
                f"{asset_name}_actual_vs_predicted_{year}.png"
            )

            self.plot_actual_vs_predicted(
                forecast_df=forecast_df,
                asset_name=asset_name,
                save_path=save_path,
                metrics=asset_metrics,
                show_uncertainty=True
            )

        # 2. Forecast accuracy comparison
        logger.info("Creating forecast accuracy comparison chart...")
        comparison_path = os.path.join(output_dir, f'forecast_accuracy_comparison_{year}.png')
        self.plot_forecast_accuracy_comparison(
            metrics_df=metrics_df,
            save_path=comparison_path
        )

        # 3. Portfolio performance (if provided)
        if portfolio_results is not None:
            logger.info("Creating portfolio performance chart...")
            portfolio_path = os.path.join(output_dir, f'portfolio_performance_{year}.png')
            self.plot_portfolio_performance(
                portfolio_results=portfolio_results,
                save_path=portfolio_path
            )

        logger.info(f"\n{'=' * 70}")
        logger.info(f"✓ Dashboard generation complete!")
        logger.info(f"  Individual asset charts: {asset_forecasts_dir}/")
        logger.info(f"  Comparison chart: {comparison_path}")
        if portfolio_results is not None:
            logger.info(f"  Portfolio chart: {portfolio_path}")
        logger.info(f"{'=' * 70}\n")
