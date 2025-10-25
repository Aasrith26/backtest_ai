# generate_forecasts_2023.py - COMPLETE FIXED VERSION
"""
Generate asset forecasts for 2023 using the trained TTM model.
ALL FIXES APPLIED:
- PyTorch 2.6 compatibility (weights_only=False)
- Checkpoint key error handling
- Robust error handling
"""

import pandas as pd
import numpy as np
import torch
from pathlib import Path
import argparse

from portfolio_enhancer.ttm_forecaster.config import get_config
from portfolio_enhancer.ttm_forecaster.ttm_model import create_ttm_model
from portfolio_enhancer.ttm_forecaster.data_prep import PortfolioTSDataset, parse_dates_flexible


def load_model(checkpoint_path: str, config):
    """Load trained model from checkpoint"""
    print(f"Loading model from: {checkpoint_path}")

    model = create_ttm_model(config)
    checkpoint = torch.load(checkpoint_path, map_location=config.device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Robust checkpoint info display
    epoch = checkpoint.get('epoch', 'unknown')
    best_ic = checkpoint.get('best_ic', checkpoint.get('best_val_ic', 0.0))
    print(f"✓ Model loaded (epoch {epoch}, best IC: {best_ic:.4f})")

    return model


def generate_forecasts_2023(model, data_path: str, config, output_path: str = "results/2023_forecasts.csv"):
    """Generate forecasts for all weeks in 2023."""
    print("\n" + "=" * 70)
    print("GENERATING 2023 FORECASTS")
    print("=" * 70)

    # Load data
    df = pd.read_csv(data_path)
    df['date_decision'] = parse_dates_flexible(df['date_decision'])

    # Use all data up to end of 2023 for context
    historical_df = df[df['date_decision'] <= '2023-12-31']

    print(f"Loaded {len(historical_df)} rows of historical data")

    # Create dataset for inference
    dataset = PortfolioTSDataset(
        historical_df,
        config.assets,
        config.exogenous_features,
        context_length=config.context_length,
        horizon='W',
        normalize=True
    )

    # Get all 2023 dates
    dates_2023 = sorted(df[(df['date_decision'] >= '2023-01-01') &
                           (df['date_decision'] <= '2023-12-31')]['date_decision'].unique())

    print(f"Generating forecasts for {len(dates_2023)} weeks in 2023...")

    # Generate forecasts
    forecasts = []

    with torch.no_grad():
        for target_date in dates_2023:
            # Find the index for this date
            try:
                date_idx = dataset.dates.index(target_date)
            except ValueError:
                print(f"  ⚠️  Date {target_date} not in dataset, skipping...")
                continue

            # Need context_length history before this date
            if date_idx < config.context_length:
                continue

            # Get sample
            sample_idx = date_idx - config.context_length
            if sample_idx < 0 or sample_idx >= len(dataset):
                continue

            sample = dataset[sample_idx]

            # Add batch dimension
            context = sample['context'].unsqueeze(0)
            exogenous = sample['exogenous'].unsqueeze(0)

            # Forward pass
            predictions, regime_logits = model(context, exogenous)
            pred = predictions[0].cpu().numpy()

            # Denormalize and save predictions for each asset
            for i, asset in enumerate(config.assets):
                mean_pred = dataset.return_scalers[asset].inverse_transform(
                    pred[i, 0].reshape(-1, 1)
                )[0, 0]

                p10_pred = dataset.return_scalers[asset].inverse_transform(
                    pred[i, 1].reshape(-1, 1)
                )[0, 0]

                p50_pred = dataset.return_scalers[asset].inverse_transform(
                    pred[i, 2].reshape(-1, 1)
                )[0, 0]

                p90_pred = dataset.return_scalers[asset].inverse_transform(
                    pred[i, 3].reshape(-1, 1)
                )[0, 0]

                sharpe_pred = pred[i, 4]

                # Get actual return
                actual_ret = historical_df[
                    (historical_df['date_decision'] == target_date) &
                    (historical_df['asset'] == asset)
                    ]['target_fwd_ret'].values

                if len(actual_ret) > 0:
                    actual_ret = actual_ret[0]
                else:
                    actual_ret = np.nan

                forecasts.append({
                    'date': target_date,
                    'asset': asset,
                    'pred_mean': mean_pred,
                    'pred_p10': p10_pred,
                    'pred_p50': p50_pred,
                    'pred_p90': p90_pred,
                    'pred_sharpe': sharpe_pred,
                    'actual_return': actual_ret
                })

    # Create DataFrame
    forecast_df = pd.DataFrame(forecasts)

    if len(forecast_df) == 0:
        print("⚠️  No forecasts generated! Check data dates.")
        return forecast_df

    # Remove rows with NaN actual returns
    forecast_df = forecast_df.dropna(subset=['actual_return'])

    # Calculate accuracy metrics
    print("\n" + "=" * 70)
    print("FORECAST ACCURACY (2023)")
    print("=" * 70)

    for asset in config.assets:
        asset_df = forecast_df[forecast_df['asset'] == asset]

        if len(asset_df) < 2:
            print(f"{asset:15s} | Not enough data")
            continue

        ic = np.corrcoef(asset_df['pred_mean'], asset_df['actual_return'])[0, 1]
        rmse = np.sqrt(np.mean((asset_df['pred_mean'] - asset_df['actual_return']) ** 2))
        hit_rate = np.mean(
            np.sign(asset_df['pred_mean']) == np.sign(asset_df['actual_return'])
        )

        print(f"{asset:15s} | IC: {ic:+.4f} | RMSE: {rmse:.4f} | Hit Rate: {hit_rate:.2%}")

    # Overall metrics
    if len(forecast_df) >= 2:
        overall_ic = np.corrcoef(forecast_df['pred_mean'], forecast_df['actual_return'])[0, 1]
        overall_rmse = np.sqrt(np.mean((forecast_df['pred_mean'] - forecast_df['actual_return']) ** 2))
        overall_hit_rate = np.mean(
            np.sign(forecast_df['pred_mean']) == np.sign(forecast_df['actual_return'])
        )

        print(f"{'─' * 70}")
        print(f"{'OVERALL':15s} | IC: {overall_ic:+.4f} | RMSE: {overall_rmse:.4f} | Hit Rate: {overall_hit_rate:.2%}")

    # Save forecasts
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    forecast_df.to_csv(output_path, index=False)

    print(f"\n✓ Forecasts saved to: {output_path}")
    print(f"✓ Generated {len(forecast_df)} forecasts ({len(forecast_df) // 4} weeks, {len(config.assets)} assets)")
    print("=" * 70)

    return forecast_df


def main():
    parser = argparse.ArgumentParser(description="Generate 2023 forecasts")
    parser.add_argument('--checkpoint', type=str, default='checkpoints/ttm/best_model_full.pt',
                        help='Path to model checkpoint')
    parser.add_argument('--data', type=str, default='Training_Panel_All.csv',
                        help='Path to data CSV')
    parser.add_argument('--output', type=str, default='results/2023_forecasts.csv',
                        help='Output path for forecasts')

    args = parser.parse_args()

    # Load config
    config = get_config()

    # Load model
    model = load_model(args.checkpoint, config)

    # Generate forecasts
    forecast_df = generate_forecasts_2023(
        model,
        args.data,
        config,
        args.output
    )

    if len(forecast_df) > 0:
        print("\n✓ Done! Use these forecasts in your portfolio optimizer.")
        print(f"  Forecast file: {args.output}")
        print(f"  Columns: date, asset, pred_mean, pred_p10, pred_p50, pred_p90, pred_sharpe, actual_return")
    else:
        print("\n⚠️  No forecasts generated. Please check your data.")


if __name__ == "__main__":
    main()
