# visualize_forecasts_2023.py - Create Forecast vs Actual Charts
"""
Generate visualization charts showing forecast vs actual returns for 2023.
Similar to the N-BEATS forecast chart you provided.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse


def plot_asset_forecast(forecast_df, asset_name: str, output_path: str = None):
    """
    Plot forecast vs actual for a single asset.

    Args:
        forecast_df: DataFrame with columns [date, asset, pred_mean, actual_return, ...]
        asset_name: Name of asset to plot (e.g., 'Equities', 'Bitcoin')
        output_path: Where to save the chart (optional)

    Returns:
        Figure object
    """
    # Filter for specific asset
    asset_data = forecast_df[forecast_df['asset'] == asset_name].copy()
    asset_data = asset_data.sort_values('date')

    # Cumulative returns (like in your chart)
    asset_data['actual_cumsum'] = (1 + asset_data['actual_return']).cumprod() * 100
    asset_data['pred_cumsum'] = (1 + asset_data['pred_mean']).cumprod() * 100

    # Create figure
    fig, ax = plt.subplots(figsize=(14, 7))

    # Plot lines
    ax.plot(asset_data['date'], asset_data['actual_cumsum'],
            label='Actual', color='black', linewidth=2.0, linestyle='-')
    ax.plot(asset_data['date'], asset_data['pred_cumsum'],
            label='Forecast', color='#1f77b4', linewidth=2.0, linestyle='--')

    # Formatting
    ax.set_xlabel('Date', fontsize=12, fontweight='bold')
    ax.set_ylabel('Cumulative Return (%)', fontsize=12, fontweight='bold')
    ax.set_title(f'{asset_name} Forecast vs Actual (2023)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='upper left')
    ax.grid(True, alpha=0.3, linestyle='--')

    # Rotate x-axis labels for readability
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()

    # Save if output path provided
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_path}")

    return fig


def plot_all_assets_comparison(forecast_df, output_dir: str = "results/charts"):
    """
    Create forecast vs actual charts for all assets.

    Args:
        forecast_df: DataFrame with all assets and forecasts
        output_dir: Directory to save charts
    """
    print("\n" + "=" * 70)
    print("CREATING FORECAST CHARTS")
    print("=" * 70)

    assets = forecast_df['asset'].unique()

    for asset in sorted(assets):
        output_path = f"{output_dir}/{asset.lower()}_forecast.png"
        fig = plot_asset_forecast(forecast_df, asset, output_path)
        plt.close(fig)

    print(f"\n✓ All charts saved to: {output_dir}/")


def plot_combined_chart(forecast_df, output_path: str = "results/charts/combined_forecast.png"):
    """
    Create a combined chart with all assets.

    Args:
        forecast_df: DataFrame with all assets
        output_path: Where to save the chart
    """
    print("\nCreating combined chart...")

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    assets = sorted(forecast_df['asset'].unique())

    for idx, asset in enumerate(assets):
        ax = axes[idx]
        asset_data = forecast_df[forecast_df['asset'] == asset].copy()
        asset_data = asset_data.sort_values('date')

        # Cumulative returns
        asset_data['actual_cumsum'] = (1 + asset_data['actual_return']).cumprod() * 100
        asset_data['pred_cumsum'] = (1 + asset_data['pred_mean']).cumprod() * 100

        # Plot
        ax.plot(asset_data['date'], asset_data['actual_cumsum'],
                label='Actual', color='black', linewidth=2.0)
        ax.plot(asset_data['date'], asset_data['pred_cumsum'],
                label='Forecast', color='#1f77b4', linewidth=2.0, linestyle='--')

        # Formatting
        ax.set_title(f'{asset}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Date', fontsize=10)
        ax.set_ylabel('Cumulative Return (%)', fontsize=10)
        ax.legend(fontsize=10, loc='upper left')
        ax.grid(True, alpha=0.3, linestyle='--')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    plt.suptitle('2023 Forecast vs Actual (All Assets)', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()

    # Save
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")

    plt.close(fig)


def plot_accuracy_bars(forecast_df, output_path: str = "results/charts/accuracy_metrics.png"):
    """
    Create bar charts showing accuracy metrics (IC, RMSE, Hit Rate).

    Args:
        forecast_df: DataFrame with forecasts
        output_path: Where to save the chart
    """
    print("Creating accuracy metrics chart...")

    metrics = []
    assets = sorted(forecast_df['asset'].unique())

    for asset in assets:
        asset_df = forecast_df[forecast_df['asset'] == asset]

        if len(asset_df) >= 2:
            ic = np.corrcoef(asset_df['pred_mean'], asset_df['actual_return'])[0, 1]
            rmse = np.sqrt(np.mean((asset_df['pred_mean'] - asset_df['actual_return']) ** 2))
            hit_rate = np.mean(
                np.sign(asset_df['pred_mean']) == np.sign(asset_df['actual_return'])
            )

            metrics.append({
                'asset': asset,
                'IC': ic,
                'RMSE': rmse,
                'Hit Rate': hit_rate * 100
            })

    metrics_df = pd.DataFrame(metrics)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # IC Chart
    axes[0].bar(metrics_df['asset'], metrics_df['IC'], color='steelblue', alpha=0.7)
    axes[0].set_title('Information Coefficient (IC)', fontweight='bold')
    axes[0].set_ylabel('IC Value')
    axes[0].axhline(y=0, color='red', linestyle='--', linewidth=1)
    axes[0].grid(True, alpha=0.3, axis='y')

    # RMSE Chart
    axes[1].bar(metrics_df['asset'], metrics_df['RMSE'], color='coral', alpha=0.7)
    axes[1].set_title('Root Mean Square Error (RMSE)', fontweight='bold')
    axes[1].set_ylabel('RMSE Value')
    axes[1].grid(True, alpha=0.3, axis='y')

    # Hit Rate Chart
    axes[2].bar(metrics_df['asset'], metrics_df['Hit Rate'], color='lightgreen', alpha=0.7)
    axes[2].set_title('Hit Rate (Direction Accuracy)', fontweight='bold')
    axes[2].set_ylabel('Hit Rate (%)')
    axes[2].axhline(y=50, color='red', linestyle='--', linewidth=1, label='Random')
    axes[2].set_ylim([0, 100])
    axes[2].legend()
    axes[2].grid(True, alpha=0.3, axis='y')

    # Rotate x labels
    for ax in axes:
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    plt.suptitle('2023 Forecast Accuracy Metrics', fontsize=14, fontweight='bold')
    plt.tight_layout()

    # Save
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Visualize forecast vs actual")
    parser.add_argument('--forecasts', type=str, default='results/2023_forecasts.csv',
                        help='Path to forecasts CSV')
    parser.add_argument('--output-dir', type=str, default='results/charts',
                        help='Output directory for charts')
    parser.add_argument('--individual', action='store_true',
                        help='Create individual charts for each asset')
    parser.add_argument('--combined', action='store_true',
                        help='Create combined 2x2 chart')
    parser.add_argument('--metrics', action='store_true',
                        help='Create accuracy metrics chart')
    parser.add_argument('--all', action='store_true',
                        help='Create all charts')

    args = parser.parse_args()

    # Load forecasts
    print(f"Loading forecasts from: {args.forecasts}")
    forecast_df = pd.read_csv(args.forecasts)
    forecast_df['date'] = pd.to_datetime(forecast_df['date'])

    print(f"✓ Loaded {len(forecast_df)} forecasts for {forecast_df['asset'].nunique()} assets")

    # Determine what to plot
    create_individual = args.individual or args.all
    create_combined = args.combined or args.all
    create_metrics = args.metrics or args.all

    # If nothing specified, create all
    if not (args.individual or args.combined or args.metrics or args.all):
        create_individual = True
        create_combined = True
        create_metrics = True

    # Create charts
    if create_individual:
        plot_all_assets_comparison(forecast_df, args.output_dir)

    if create_combined:
        plot_combined_chart(forecast_df, f"{args.output_dir}/combined_forecast.png")

    if create_metrics:
        plot_accuracy_bars(forecast_df, f"{args.output_dir}/accuracy_metrics.png")

    print("\n" + "=" * 70)
    print("✓ All visualizations complete!")
    print(f"Charts saved to: {args.output_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
