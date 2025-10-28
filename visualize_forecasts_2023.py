# visualize_price_forecasts_FINAL.py - N-BEATS Visualization
"""
Creates N-BEATS style charts with TRUE forecast accuracy.

Usage:
    python visualize_price_forecasts_FINAL.py --forecasts results/price_forecasts_final.csv --all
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
plt.rcParams['figure.figsize'] = [14, 8]
plt.rcParams['font.size'] = 12


def create_chart(asset_data, asset_name, save_path):
    """Create N-BEATS style chart."""
    fig, ax = plt.subplots(figsize=(14, 8))

    asset_data = asset_data.sort_values('date')
    dates = pd.to_datetime(asset_data['date'])

    # Calculate IC
    ic, _ = spearmanr(asset_data['predicted_price'], asset_data['actual_price'])

    # Plot
    ax.plot(dates, asset_data['actual_price'],
            color='black', linewidth=2.5, label='Actual', solid_capstyle='round')
    ax.plot(dates, asset_data['predicted_price'],
            color='#2E86C1', linewidth=2.5, linestyle='--',
            label=f'Forecast (IC={ic:.3f})', solid_capstyle='round')

    ticker = asset_data['ticker'].iloc[0]
    ax.set_title(f'{asset_name} - Price Forecast vs Actual ({ticker})',
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Date', fontsize=14, fontweight='bold')
    ax.set_ylabel('Price (USD)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left', fontsize=12)

    # Format axes
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    return ic


def create_combined_chart(price_df, save_path):
    """Create 2x2 combined chart."""
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    axes = axes.flatten()

    for i, asset in enumerate(sorted(price_df['asset'].unique())):
        if i >= 4:
            break

        ax = axes[i]
        asset_data = price_df[price_df['asset'] == asset].sort_values('date')
        dates = pd.to_datetime(asset_data['date'])

        ic, _ = spearmanr(asset_data['predicted_price'], asset_data['actual_price'])

        ax.plot(dates, asset_data['actual_price'], color='black', linewidth=2.0, label='Actual')
        ax.plot(dates, asset_data['predicted_price'], color='#2E86C1', linewidth=2.0,
                linestyle='--', label='Forecast')

        ticker = asset_data['ticker'].iloc[0]
        ax.set_title(f'{asset} ({ticker}) - IC: {ic:.3f}', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left', fontsize=10)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    plt.suptitle('TTM Ensemble Price Forecasts vs Actual (FINAL)', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def calculate_metrics(price_df):
    """Calculate metrics."""
    print("\n" + "=" * 70)
    print("FINAL PRICE FORECAST METRICS")
    print("=" * 70)

    for asset in sorted(price_df['asset'].unique()):
        asset_data = price_df[price_df['asset'] == asset]

        ic, _ = spearmanr(asset_data['predicted_price'], asset_data['actual_price'])
        rmse = np.sqrt(np.mean((asset_data['predicted_price'] - asset_data['actual_price']) ** 2))
        mape = np.mean(
            np.abs((asset_data['actual_price'] - asset_data['predicted_price']) / asset_data['actual_price'])) * 100

        print(f"\n{asset}:")
        print(f"  IC:    {ic:.4f}")
        print(f"  RMSE:  ${rmse:,.2f}")
        print(f"  MAPE:  {mape:.2f}%")

    print(f"\n{'=' * 70}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--forecasts', type=str, required=True)
    parser.add_argument('--output-dir', type=str, default='results/charts')
    parser.add_argument('--all', action='store_true')
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("N-BEATS VISUALIZATION - FINAL VERSION")
    print("=" * 70)

    price_df = pd.read_csv(args.forecasts)
    price_df['date'] = pd.to_datetime(price_df['date'])

    print(f"\nLoaded {len(price_df)} forecasts")
    print(f"Date range: {price_df['date'].min().date()} to {price_df['date'].max().date()}")

    calculate_metrics(price_df)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Individual charts
    print("Creating charts...")
    for asset in sorted(price_df['asset'].unique()):
        asset_data = price_df[price_df['asset'] == asset]
        save_path = output_dir / f"{asset.lower()}_price_forecast_final.png"
        ic = create_chart(asset_data, asset, str(save_path))
        print(f"  ✓ {asset}: {save_path.name} (IC: {ic:.3f})")

    # Combined chart
    combined_path = output_dir / "combined_price_forecasts_final.png"
    create_combined_chart(price_df, str(combined_path))
    print(f"  ✓ Combined: {combined_path.name}")

    print(f"\n{'=' * 70}")
    print("✓ COMPLETE")
    print(f"{'=' * 70}")
    print(f"\nCharts saved to: {output_dir}")


if __name__ == "__main__":
    main()
