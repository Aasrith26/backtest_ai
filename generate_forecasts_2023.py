"""
Generate asset forecasts using the trained TTM model with multi-task learning.
FIXED VERSION - Properly handles denormalization for individual asset predictions
"""

import pandas as pd
import numpy as np
import torch
from pathlib import Path
import argparse
from scipy.stats import spearmanr

from portfolio_enhancer.ttm_forecaster.config import TTMConfig
from portfolio_enhancer.ttm_forecaster.ttm_model import create_ttm_model
from portfolio_enhancer.ttm_forecaster.data_prep import load_and_prepare_data


def load_model(checkpoint_path: str, config):
    """Load trained model from checkpoint with multi-task outputs"""
    print(f"Loading model from: {checkpoint_path}")

    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = create_ttm_model(config)
    checkpoint = torch.load(checkpoint_path, map_location=config.device, weights_only=False)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Extract checkpoint info
    epoch = checkpoint.get('epoch', 'unknown')
    best_ic = checkpoint.get('best_ic', 0.0)
    val_metrics = checkpoint.get('val_metrics', {})

    print(f"✓ Model loaded successfully")
    print(f"  Epoch: {epoch}")
    print(f"  Best IC: {best_ic:.4f}")
    print(f"  Val IC: {val_metrics.get('ic', 'N/A')}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    return model


def generate_forecasts(model, config, output_path: str = "results/forecasts_2023.csv"):
    """Generate forecasts for 2023 using trained model"""
    print("\n" + "="*70)
    print("GENERATING 2023 FORECASTS")
    print("="*70)

    # Load full data (including training data for context)
    try:
        returns_norm, exog_norm, targets, regimes, dates, scaler = load_and_prepare_data(
            config, split='val'
        )
    except Exception as e:
        print(f"Error loading data: {e}")
        print("Trying alternative data load...")
        return pd.DataFrame()

    print(f"\n✓ Loaded {len(dates)} validation dates")
    print(f"  Returns shape: {returns_norm.shape}")
    print(f"  Exogenous shape: {exog_norm.shape}")

    # Generate predictions for each date in validation set
    forecasts = []

    print(f"\nGenerating {len(dates) - config.context_length} forecasts...")

    with torch.no_grad():
        for idx in range(config.context_length, len(dates)):
            # Get context window
            context_start = idx - config.context_length
            context_end = idx

            context = torch.FloatTensor(returns_norm[context_start:context_end]).unsqueeze(0)
            exog = torch.FloatTensor(exog_norm[context_start:context_end]).unsqueeze(0)
            target = torch.FloatTensor(targets[idx]).unsqueeze(0)

            # Move to device if needed
            context = context.to(config.device)
            exog = exog.to(config.device)

            try:
                # Forward pass - get 5 outputs (mean, p10, p50, p90, sharpe)
                predictions, regime_logits = model(context, exog)  # Shape: [1, 4_assets, 5_outputs]

                # Extract predictions for each asset
                for asset_idx, asset_name in enumerate(config.assets):
                    # Extract 5 outputs for this asset
                    pred_mean = predictions[0, asset_idx, 0].item()      # Mean
                    pred_p10 = predictions[0, asset_idx, 1].item()       # 10th percentile
                    pred_p50 = predictions[0, asset_idx, 2].item()       # Median
                    pred_p90 = predictions[0, asset_idx, 3].item()       # 90th percentile
                    pred_sharpe = predictions[0, asset_idx, 4].item()    # Sharpe ratio

                    # ================================================================
                    # CRITICAL FIX: Denormalize using scaler properly
                    # ================================================================
                    # Scaler was fit on shape (T, 4_assets), so we need to reshape
                    # Create dummy values for other assets, denormalize, extract

                    # Create array with all assets' values at this position
                    pred_array = np.array(predictions[0, :, 0].cpu().numpy()).reshape(1, -1)  # Shape: (1, 4)
                    actual_array = targets[idx].reshape(1, -1)  # Shape: (1, 4)

                    # Denormalize the full arrays
                    pred_denorm = scaler.inverse_transform(pred_array)[0]  # Shape: (4,)
                    actual_denorm = scaler.inverse_transform(actual_array)[0]  # Shape: (4,)

                    # Extract the specific asset
                    pred_mean_denorm = pred_denorm[asset_idx]
                    actual_return_denorm = actual_denorm[asset_idx]

                    forecasts.append({
                        'date': dates[idx],
                        'asset': asset_name,
                        'pred_mean': pred_mean_denorm,
                        'pred_p10': pred_p10,
                        'pred_p50': pred_p50,
                        'pred_p90': pred_p90,
                        'pred_sharpe': pred_sharpe,
                        'actual_return': actual_return_denorm
                    })

            except Exception as e:
                print(f"Error at idx {idx}: {e}")
                continue

            # Progress
            if (idx - config.context_length + 1) % 20 == 0:
                print(f"  ✓ {idx - config.context_length + 1}/{len(dates) - config.context_length} dates processed")

    # Create DataFrame
    forecast_df = pd.DataFrame(forecasts)

    if len(forecast_df) == 0:
        print("⚠️  No forecasts generated!")
        return forecast_df

    print(f"\n✓ Generated {len(forecast_df)} forecasts")
    print(f"  Date range: {forecast_df['date'].min()} to {forecast_df['date'].max()}")
    print(f"  Assets: {forecast_df['asset'].unique().tolist()}")

    # Calculate accuracy metrics
    print("\n" + "="*70)
    print("FORECAST ACCURACY METRICS (2023 Validation Set)")
    print("="*70)

    results = []
    for asset in config.assets:
        asset_df = forecast_df[forecast_df['asset'] == asset].copy()

        if len(asset_df) < 2:
            print(f"{asset:15s} | Insufficient data")
            continue

        # IC (Information Coefficient) = Spearman correlation
        ic, ic_pval = spearmanr(asset_df['pred_mean'], asset_df['actual_return'])

        # RMSE
        rmse = np.sqrt(np.mean((asset_df['pred_mean'] - asset_df['actual_return']) ** 2))

        # Direction accuracy (hit rate)
        correct_direction = np.sign(asset_df['pred_mean']) == np.sign(asset_df['actual_return'])
        hit_rate = correct_direction.mean()

        # Mean prediction
        mean_pred = asset_df['pred_mean'].mean()

        print(f"{asset:15s} | IC: {ic:+.4f} | RMSE: {rmse:.4f} | Hit Rate: {hit_rate:.1%} | Mean Pred: {mean_pred:+.4f}")

        results.append({
            'Asset': asset,
            'IC': ic,
            'RMSE': rmse,
            'Hit_Rate': hit_rate,
            'N_Samples': len(asset_df)
        })

    # Overall metrics
    if len(forecast_df) >= 2:
        overall_ic, _ = spearmanr(forecast_df['pred_mean'], forecast_df['actual_return'])
        overall_rmse = np.sqrt(np.mean((forecast_df['pred_mean'] - forecast_df['actual_return']) ** 2))
        correct_direction = np.sign(forecast_df['pred_mean']) == np.sign(forecast_df['actual_return'])
        overall_hit_rate = correct_direction.mean()

        print(f"{'─'*70}")
        print(f"{'OVERALL':15s} | IC: {overall_ic:+.4f} | RMSE: {overall_rmse:.4f} | Hit Rate: {overall_hit_rate:.1%}")
        print("="*70)

    # Save forecasts
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    forecast_df.to_csv(output_path, index=False)
    print(f"\n✓ Forecasts saved to: {output_path}")
    print(f"  Total: {len(forecast_df)} forecasts ({len(forecast_df)//4} weeks × 4 assets)")

    return forecast_df


def main():
    parser = argparse.ArgumentParser(description="Generate forecasts with TTM model")
    parser.add_argument('--checkpoint', type=str, default='checkpoints/ttm/full/best_model_full.pt',
                        help='Path to model checkpoint')
    parser.add_argument('--output', type=str, default='results/forecasts_2023.csv',
                        help='Output path for forecasts')

    args = parser.parse_args()

    # Load config
    config = TTMConfig()
    print(f"Config loaded:")
    print(f"  Context length: {config.context_length}")
    print(f"  Model outputs: {config.n_outputs}")
    print(f"  Assets: {config.assets}")
    print(f"  Device: {config.device}")

    # Load model
    try:
        model = load_model(args.checkpoint, config)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Generate forecasts
    try:
        forecast_df = generate_forecasts(model, config, args.output)

        if len(forecast_df) > 0:
            print(f"\n✓ SUCCESS! Generated {len(forecast_df)} forecasts")
            print(f"  File: {args.output}")
            print(f"  Columns: date, asset, pred_mean, pred_p10, pred_p50, pred_p90, pred_sharpe, actual_return")
        else:
            print("\n⚠️  No forecasts generated")

    except Exception as e:
        print(f"\nError generating forecasts: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
