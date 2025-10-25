# generate_forecasts.py - Showcase Script
"""
Generate asset-level forecasts and visualizations for showcase.
This creates actual vs predicted charts for each asset.

Usage:
    python generate_forecasts.py --year 2023 --output results/2023_backtesting
    python generate_forecasts.py --year 2024 --output results/2024_backtesting
"""

import argparse
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import pandas as pd
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Import TTM modules
from portfolio_enhancer.ttm_forecaster.config import get_config
from portfolio_enhancer.ttm_forecaster.ttm_model import TTMFinancialModel
from portfolio_enhancer.ttm_forecaster.data_prep import create_dataloaders
from portfolio_enhancer.ttm_forecaster.asset_forecaster import AssetForecaster
from portfolio_enhancer.ttm_forecaster.visualization_dashboard import VisualizationDashboard


def load_trained_model(checkpoint_path: str, config):
    """Load trained TTM model from checkpoint."""
    logger.info(f"Loading model from {checkpoint_path}")

    model, checkpoint = TTMFinancialModel.load_checkpoint(checkpoint_path, config)
    model.eval()

    logger.info(f"✓ Model loaded successfully")
    logger.info(f"  Trained epochs: {checkpoint['epoch']}")
    logger.info(f"  Validation IC: {checkpoint['metrics'].get('val_ic', 'N/A')}")

    return model


def main():
    parser = argparse.ArgumentParser(description='Generate TTM Asset Forecasts and Visualizations')
    parser.add_argument('--year', type=str, required=True,
                        choices=['2023', '2024'],
                        help='Year to generate forecasts for')
    parser.add_argument('--output', type=str, required=True,
                        help='Output directory for results')
    parser.add_argument('--checkpoint', type=str,
                        default='checkpoints/ttm/best_model_full.pt',
                        help='Path to trained model checkpoint')
    parser.add_argument('--data-path', type=str,
                        default='Training_Panel_All.csv',
                        help='Path to training data CSV')
    parser.add_argument('--horizon', type=str, default='W',
                        choices=['W', 'M'],
                        help='Forecast horizon (W=weekly, M=monthly)')

    args = parser.parse_args()

    # Print header
    print("\n" + "=" * 80)
    print(f"GENERATING TTM ASSET FORECASTS FOR {args.year}")
    print("=" * 80 + "\n")

    # Create output directory
    os.makedirs(args.output, exist_ok=True)

    # Get config
    config = get_config({'data_path': args.data_path})

    # Load data
    logger.info("Loading data...")
    _, _, _, dataset = create_dataloaders(
        data_path=config.data_path,
        assets=config.assets,
        exog_features=config.exogenous_features,
        train_start=config.train_start,
        train_end=config.train_end,
        val_start=config.val_start,
        val_end=config.val_end,
        test_start=config.test_start,
        test_end=config.test_end,
        context_length=config.context_length,
        batch_size=1,
        horizon=args.horizon
    )

    # Load trained model
    if not os.path.exists(args.checkpoint):
        logger.error(f"Checkpoint not found: {args.checkpoint}")
        logger.error("Please train the model first: python ttm_train.py --mode full --epochs 100")
        sys.exit(1)

    model = load_trained_model(args.checkpoint, config)

    # Create forecaster
    logger.info("Initializing asset forecaster...")
    forecaster = AssetForecaster(model, dataset)

    # Generate forecasts for all assets
    start_date = f"{args.year}-01-01"
    end_date = f"{args.year}-12-31"

    logger.info(f"Generating forecasts from {start_date} to {end_date}...")
    forecasts_dict, metrics_df = forecaster.generate_all_assets(
        start_date=start_date,
        end_date=end_date
    )

    # Save forecasts to CSV
    forecasts_dir = os.path.join(args.output, 'forecasts')
    os.makedirs(forecasts_dir, exist_ok=True)

    logger.info(f"\nSaving forecast CSVs to {forecasts_dir}/...")
    forecaster.save_forecasts(
        forecasts_dict=forecasts_dict,
        output_dir=forecasts_dir,
        prefix=f'{args.year}_'
    )

    # Save metrics
    metrics_path = os.path.join(args.output, f'forecast_metrics_{args.year}.csv')
    metrics_df.to_csv(metrics_path, index=False)
    logger.info(f"✓ Saved metrics to {metrics_path}")

    # Create visualizations
    logger.info("\nGenerating visualizations...")
    dashboard = VisualizationDashboard()

    dashboard.generate_full_dashboard(
        forecasts_dict=forecasts_dict,
        metrics_df=metrics_df,
        output_dir=args.output,
        year=args.year,
        portfolio_results=None  # Add portfolio results if available
    )

    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"\nForecast Accuracy Metrics ({args.year}):\n")
    print(metrics_df.to_string(index=False))
    print("\n" + "=" * 80)
    print("FILES GENERATED:")
    print("=" * 80)
    print(f"\n  Forecast CSVs:     {forecasts_dir}/")
    print(f"  Metrics CSV:       {metrics_path}")
    print(f"  Charts:            {args.output}/asset_forecasts/")
    print(f"  Comparison chart:  {args.output}/forecast_accuracy_comparison_{args.year}.png")
    print("\n" + "=" * 80)
    print(f"✓ ALL DONE! Check {args.output}/ for results")
    print("=" * 80 + "\n")


if __name__ == '__main__':
    main()
