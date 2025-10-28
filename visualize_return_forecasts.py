# visualize_backtest_2023.py - N-BEATS Style Visualization for 2023 Backtest
"""
Visualize 2023 backtest results in N-BEATS style (like your reference image).
Shows predicted vs actual returns over time.

Usage:
    python visualize_backtest_2023.py --forecasts results/backtest_2023.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
import argparse
from scipy.stats import spearmanr
import warnings

warnings.filterwarnings('ignore')

plt.style.use('default')
plt.rcParams['figure.figsize'] = [16, 10]
plt.rcParams['font.size'] = 12


def create_nbeats_style_chart(asset_data, asset_name, save_path):
    """Create N-BEATS style chart (like your reference image)."""
    fig, ax = plt.subplots(figsize=(16, 9))

    asset_data = asset_data.sort_values('date')
    dates = pd.to_datetime(asset_data['date'])

    # Convert to percentage
    predicted_returns_pct = asset_data['pred_mean'] * 100
    actual_returns_pct = asset_data['actual_return'] * 100

    # Calculate IC
    ic, _ = spearmanr(predicted_returns_pct, actual_returns_pct)

    # Plot with N-BEATS styling
    ax.plot(dates, actual_returns_pct,
            color='black', linewidth=2.5, label='Actual',
            solid_capstyle='round', alpha=0.8)
    ax.plot(dates, predicted_returns_pct,
            color='#1f77b4', linewidth=2.5, linestyle='--',
            label=f'Forecast (IC={ic:.3f})',
            solid_capstyle='round', alpha=0.8)

    # Add zero line
    ax.axhline(y=0, color='gray', linestyle=':', linewidth=1.5, alpha=0.4)

    # Title and labels (N-BEATS style)
    ax.set_title(f'{asset_name} - 2023 Backtest',
                 fontsize=18, fontweight='bold', pad=20)
    ax.set_xlabel('Date', fontsize=14, fontweight='bold')
    ax.set_ylabel('Daily Return (%)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.2, linestyle='-', linewidth=0.5)
    ax.legend(loc='upper left', fontsize=13, framealpha=0.9)

    # Format axes
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:,.1f}%'))

    # Add subtle background
    ax.set_facecolor('#fafafa')

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    return ic


def create_combined_nbeats_chart(forecast_df, save_path):
    """Create 2x2 combined chart (N-BEATS style)."""
    fig, axes = plt.subplots(2, 2, figsize=(20, 12))
    axes = axes.flatten()

    for i, asset in enumerate(sorted(forecast_df['asset'].unique())):
        if i >= 4:
            break

        ax = axes[i]
        asset_data = forecast_df[forecast_df['asset'] == asset].sort_values('date')
        dates = pd.to_datetime(asset_data['date'])

        predicted_returns_pct = asset_data['pred_mean'] * 100
        actual_returns_pct = asset_data['actual_return'] * 100

        ic, _ = spearmanr(predicted_returns_pct, actual_returns_pct)

        # Plot
        ax.plot(dates, actual_returns_pct,
                color='black', linewidth=2.0, label='Actual', alpha=0.8)
        ax.plot(dates, predicted_returns_pct,
                color='#1f77b4', linewidth=2.0, linestyle='--',
                label='Forecast', alpha=0.8)
        ax.axhline(y=0, color='gray', linestyle=':', linewidth=1, alpha=0.4)

        ax.set_title(f'{asset} - IC: {ic:.3f}', fontsize=15, fontweight='bold')
        ax.grid(True, alpha=0.2)
        ax.legend(loc='upper left', fontsize=11)
        ax.set_ylabel('Daily Return (%)', fontsize=12, fontweight='bold')
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.1f}%'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        ax.set_facecolor('#fafafa')

    plt.suptitle('2023 Backtest Results - All Assets',
                 fontsize=18, fontweight='bold', y=0.995)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()


def create_scatter_plot(forecast_df, save_path):
    """Create scatter plot of predicted vs actual returns."""
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    axes = axes.flatten()

    for i, asset in enumerate(sorted(forecast_df['asset'].unique())):
        if i >= 4:
            break

        ax = axes[i]
        asset_data = forecast_df[forecast_df['asset'] == asset]

        predicted_returns_pct = asset_data['pred_mean'] * 100
        actual_returns_pct = asset_data['actual_return'] * 100

        ic, _ = spearmanr(predicted_returns_pct, actual_returns_pct)

        # Scatter plot
        ax.scatter(predicted_returns_pct, actual_returns_pct,
                   alpha=0.6, s=30, color='#1f77b4', edgecolors='white', linewidth=0.5)

        # Add diagonal line (perfect prediction)
        min_val = min(predicted_returns_pct.min(), actual_returns_pct.min())
        max_val = max(predicted_returns_pct.max(), actual_returns_pct.max())
        ax.plot([min_val, max_val], [min_val, max_val],
                'r--', linewidth=2.5, alpha=0.6, label='Perfect Prediction')

        ax.set_title(f'{asset} - IC: {ic:.3f}', fontsize=15, fontweight='bold')
        ax.set_xlabel('Predicted Return (%)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Actual Return (%)', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left', fontsize=11)
        ax.set_facecolor('#fafafa')

        # Add IC text box
        ax.text(0.05, 0.95, f'IC = {ic:.3f}\nn = {len(asset_data)}',
                transform=ax.transAxes, fontsize=12, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'))

    plt.suptitle('2023 Backtest - Predicted vs Actual Returns',
                 fontsize=18, fontweight='bold', y=0.995)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()


def calculate_metrics(forecast_df):
    """Calculate and display comprehensive metrics."""
    print("\n" + "=" * 80)
    print("2023 BACKTEST METRICS")
    print("=" * 80)

    for asset in sorted(forecast_df['asset'].unique()):
        asset_data = forecast_df[forecast_df['asset'] == asset]

        predicted_returns = asset_data['pred_mean']
        actual_returns = asset_data['actual_return']

        ic, _ = spearmanr(predicted_returns, actual_returns)
        rmse = np.sqrt(np.mean((predicted_returns - actual_returns) ** 2)) * 100

        # Hit rate (directional accuracy)
        hit_rate = np.mean(np.sign(predicted_returns) == np.sign(actual_returns)) * 100

        # Prediction variance check
        pred_std = predicted_returns.std()

        print(f"\n{asset}:")
        print(f"  IC (Rank Correlation):   {ic:.4f}")
        print(f"  RMSE:                   {rmse:.2f}%")
        print(f"  Hit Rate (Direction):    {hit_rate:.1f}%")
        print(f"  Trading Days:            {len(asset_data)}")
        print(f"  Mean Predicted:          {predicted_returns.mean() * 100:.2f}%")
        print(f"  Pred Std Dev:            {pred_std * 100:.2f}%")
        print(f"  Mean Actual:             {actual_returns.mean() * 100:.2f}%")

        # Check for model collapse
        if pred_std < 0.001:
            print(f"  ⚠️ WARNING: Predictions nearly constant!")
        else:
            print(f"  ✓ Predictions varying properly")

    # Overall metrics
    overall_ic, _ = spearmanr(forecast_df['pred_mean'], forecast_df['actual_return'])
    overall_hit = np.mean(np.sign(forecast_df['pred_mean']) == np.sign(forecast_df['actual_return'])) * 100

    print(f"\n{'─' * 80}")
    print(f"OVERALL ENSEMBLE:")
    print(f"  IC: {overall_ic:.4f}")
    print(f"  Hit Rate: {overall_hit:.1f}%")
    print(f"  Total Forecasts: {len(forecast_df)}")
    print("=" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Visualize 2023 backtest results")
    parser.add_argument('--forecasts', type=str, required=True,
                        help='Path to backtest CSV file')
    parser.add_argument('--output-dir', type=str, default='results/backtest_charts',
                        help='Output directory for charts')
    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("2023 BACKTEST VISUALIZATION (N-BEATS STYLE)")
    print("=" * 80)

    # Load forecasts
    forecast_df = pd.read_csv(args.forecasts)
    forecast_df['date'] = pd.to_datetime(forecast_df['date'])

    print(f"\nLoaded {len(forecast_df)} forecasts")
    print(f"Date range: {forecast_df['date'].min().date()} to {forecast_df['date'].max().date()}")
    print(f"Assets: {', '.join(sorted(forecast_df['asset'].unique()))}")

    # Calculate metrics
    calculate_metrics(forecast_df)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Individual N-BEATS style charts
    print("Creating N-BEATS style charts...")
    for asset in sorted(forecast_df['asset'].unique()):
        asset_data = forecast_df[forecast_df['asset'] == asset]
        save_path = output_dir / f"{asset.lower()}_backtest_2023.png"
        ic = create_nbeats_style_chart(asset_data, asset, str(save_path))
        print(f"  ✓ {asset}: {save_path.name} (IC: {ic:.3f})")

    # Combined chart
    print("\nCreating combined chart...")
    combined_path = output_dir / "combined_backtest_2023.png"
    create_combined_nbeats_chart(forecast_df, str(combined_path))
    print(f"  ✓ Combined: {combined_path.name}")

    # Scatter plot
    print("\nCreating scatter plot...")
    scatter_path = output_dir / "scatter_backtest_2023.png"
    create_scatter_plot(forecast_df, str(scatter_path))
    print(f"  ✓ Scatter: {scatter_path.name}")

    print(f"\n{'=' * 80}")
    print("✓ VISUALIZATION COMPLETE")
    print(f"{'=' * 80}")
    print(f"\nCharts saved to: {output_dir}")
    print("\n📊 N-BEATS style charts generated successfully!")
    print("   Check for varying predictions - IC should be realistic (0.05-0.15)")


if __name__ == "__main__":
    main()
