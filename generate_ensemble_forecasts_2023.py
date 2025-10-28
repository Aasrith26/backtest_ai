# backtest_2023_yfinance_FIXED.py - TRUE 2023 Backtest with Real YFinance Data (PyTorch 2.6 Compatible)
"""
Generate forecasts for 2023 (Jan-Dec) using trained ensemble models.
Fetches REAL data from yfinance and compares model predictions vs actual returns.

FIXED: PyTorch 2.6 compatibility - uses weights_only=False

Usage:
    python backtest_2023_yfinance_FIXED.py --start-date 2023-01-01 --end-date 2024-01-01 --output results/backtest_2023.csv
"""

import torch
import numpy as np
import pandas as pd
import yfinance as yf
from pathlib import Path
import argparse
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

from portfolio_enhancer.ttm_forecaster.config import TTMConfig
from portfolio_enhancer.ttm_forecaster.ttm_model import create_ttm_model

# Asset tickers for yfinance
ASSET_TICKERS = {
    'Equities': 'SPY',
    'Gold': 'GLD',
    'REITs': 'VNQ',
    'Bitcoin': 'BTC-USD'
}


def fetch_real_data(start_date, end_date):
    """Fetch real price data from yfinance."""
    print("\n📈 Fetching REAL data from yfinance...")
    print(f"   Period: {start_date} to {end_date}\n")

    all_data = {}

    for asset_name, ticker in ASSET_TICKERS.items():
        print(f"   {asset_name} ({ticker})...", end=" ")
        try:
            data = yf.download(ticker, start=start_date, end=end_date, progress=False)
            if data.empty:
                print("❌ No data")
                continue

            # Get adjusted close prices
            if isinstance(data.columns, pd.MultiIndex):
                prices = data[('Adj Close', ticker)] if ('Adj Close', ticker) in data.columns else data[
                    ('Close', ticker)]
            else:
                prices = data['Adj Close'] if 'Adj Close' in data.columns else data['Close']

            # Calculate daily returns
            returns = prices.pct_change().dropna()

            all_data[asset_name] = {
                'prices': prices,
                'returns': returns,
                'dates': returns.index
            }

            print(f"✓ {len(returns)} days")

        except Exception as e:
            print(f"❌ Error: {e}")
            continue

    return all_data


def load_ensemble_models(checkpoint_dir, num_models=5):
    """Load all trained ensemble models - FIXED for PyTorch 2.6"""
    print("\n🔧 Loading ensemble models...")

    config = TTMConfig()
    models = []

    for model_id in range(1, num_models + 1):
        checkpoint_path = checkpoint_dir / f"model_{model_id}" / "full"/ "full" / "best_model_full.pt"

        if not checkpoint_path.exists():
            print(f"   ⚠ Model {model_id} not found: {checkpoint_path}")
            continue

        print(f"   Model {model_id}...", end=" ")

        try:
            model = create_ttm_model(config)

            # FIX: Add weights_only=False for PyTorch 2.6 compatibility
            checkpoint = torch.load(checkpoint_path, map_location=config.device, weights_only=False)

            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()
            models.append(model)
            print("✓")
        except Exception as e:
            print(f"❌ {e}")
            continue

    print(f"\n✓ Loaded {len(models)}/{num_models} models\n")
    return models, config


def prepare_model_input(real_data, target_date, config):
    """
    Prepare input features for model prediction on a specific date.
    Uses 128 days (context_length) of historical data before target_date.
    """
    context_length = config.context_length

    # Get historical returns for all assets
    asset_returns = []
    asset_names = config.assets

    valid = True
    for asset_name in asset_names:
        if asset_name not in real_data:
            valid = False
            break

        returns = real_data[asset_name]['returns']
        dates = real_data[asset_name]['dates']

        # Find target date index
        try:
            target_idx = dates.get_loc(target_date) if target_date in dates else None
        except:
            valid = False
            break

        if target_idx is None or target_idx < context_length:
            valid = False
            break

        # Get context window (last 128 days before target)
        context_returns = returns.iloc[target_idx - context_length:target_idx].values
        asset_returns.append(context_returns)

    if not valid:
        return None

    # Stack into (context, assets) array
    context = np.stack(asset_returns, axis=1)  # Shape: (context_length, n_assets)

    # Add exogenous features (use zeros for simplicity - ideally fetch VIX, TNX, DXY)
    exogenous = np.zeros((context_length, config.n_exog))

    return context, exogenous


def generate_backtest_forecasts(models, real_data, config):
    """Generate forecasts for all trading days."""
    print("🔮 Generating forecasts...")

    # Get all trading days (use Equities as reference since it has all trading days)
    if 'Equities' not in real_data:
        print("❌ No Equities data!")
        return pd.DataFrame()

    all_dates = real_data['Equities']['dates']

    results = []
    context_length = config.context_length

    successful = 0
    failed = 0

    for i, target_date in enumerate(all_dates[context_length:]):
        if (i + 1) % 50 == 0:
            print(f"   Processed {i + 1}/{len(all_dates) - context_length} days (✓{successful} / ❌{failed})...")

        # Prepare input
        model_input = prepare_model_input(real_data, target_date, config)

        if model_input is None:
            failed += 1
            continue

        context, exogenous = model_input

        # Convert to tensors
        context_tensor = torch.FloatTensor(context).unsqueeze(0).to(config.device)  # (1, context, assets)
        exog_tensor = torch.FloatTensor(exogenous).unsqueeze(0).to(config.device)  # (1, context, exog)

        # Get predictions from all models
        model_predictions = []

        with torch.no_grad():
            for model in models:
                try:
                    pred, _ = model(context_tensor, exog_tensor)
                    # pred shape: (1, n_assets, n_outputs)
                    pred_mean = pred[0, :, 0].cpu().numpy()  # Get mean prediction
                    model_predictions.append(pred_mean)
                except Exception as e:
                    continue

        if len(model_predictions) == 0:
            failed += 1
            continue

        # Average across models
        ensemble_pred = np.mean(model_predictions, axis=0)
        ensemble_std = np.std(model_predictions, axis=0)

        # Get actual returns for this date
        for asset_idx, asset_name in enumerate(config.assets):
            if asset_name not in real_data:
                continue

            returns = real_data[asset_name]['returns']

            # Get actual return on target date
            if target_date in returns.index:
                actual_return = returns.loc[target_date]
            else:
                continue

            results.append({
                'date': target_date,
                'asset': asset_name,
                'pred_mean': ensemble_pred[asset_idx],
                'pred_std': ensemble_std[asset_idx],
                'actual_return': actual_return
            })
            successful += 1

    print(f"   ✓ Generated {len(results)} forecasts (✓{successful} / ❌{failed})\n")

    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description='Backtest 2023 with yfinance data')
    parser.add_argument('--start-date', type=str, default='2023-01-01',
                        help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, default='2024-01-01',
                        help='End date (YYYY-MM-DD)')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints/ttm_ensemble',
                        help='Directory containing model checkpoints')
    parser.add_argument('--num-models', type=int, default=5,
                        help='Number of models in ensemble')
    parser.add_argument('--output', type=str, default='results/backtest_2023.csv',
                        help='Output CSV path')
    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("TRUE 2023 BACKTEST - YFINANCE DATA (PyTorch 2.6 Compatible)")
    print("=" * 80)
    print(f"\n🎯 Configuration:")
    print(f"   Period: {args.start_date} to {args.end_date}")
    print(f"   Checkpoint dir: {args.checkpoint_dir}")
    print(f"   Number of models: {args.num_models}")
    print(f"   Output: {args.output}")

    # Step 1: Fetch real data from yfinance
    real_data = fetch_real_data(args.start_date, args.end_date)

    if not real_data:
        print("\n❌ No data fetched!")
        return

    # Step 2: Load trained models
    models, config = load_ensemble_models(Path(args.checkpoint_dir), args.num_models)

    if not models:
        print("\n❌ No models loaded!")
        print("\n💡 TIP: Check that checkpoints exist at:")
        print(f"   {args.checkpoint_dir}/model_1/full/best_model_full.pt")
        print(f"   {args.checkpoint_dir}/model_2/full/best_model_full.pt")
        print("   etc...")
        return

    # Step 3: Generate forecasts
    forecast_df = generate_backtest_forecasts(models, real_data, config)

    if len(forecast_df) == 0:
        print("\n❌ No forecasts generated!")
        return

    # Step 4: Calculate metrics
    from scipy.stats import spearmanr

    print("=" * 80)
    print("BACKTEST RESULTS (2023)")
    print("=" * 80)

    for asset in config.assets:
        asset_df = forecast_df[forecast_df['asset'] == asset]

        if len(asset_df) == 0:
            continue

        ic, _ = spearmanr(asset_df['pred_mean'], asset_df['actual_return'])
        pred_std = asset_df['pred_mean'].std()

        print(f"\n{asset}:")
        print(f"  IC: {ic:.4f}")
        print(f"  Predictions: {len(asset_df)}")
        print(f"  Pred std: {pred_std:.4f}")

        if pred_std < 0.001:
            print(f"  ⚠️ WARNING: Predictions nearly constant!")
        else:
            print(f"  ✓ Predictions varying properly")

    # Overall IC
    overall_ic, _ = spearmanr(forecast_df['pred_mean'], forecast_df['actual_return'])
    print(f"\nOverall IC: {overall_ic:.4f}")

    # Step 5: Save results
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    forecast_df.to_csv(args.output, index=False)

    print("\n" + "=" * 80)
    print("✓ BACKTEST COMPLETE")
    print("=" * 80)
    print(f"\n✓ Saved {len(forecast_df)} forecasts to: {args.output}")
    print(f"\n🚀 NEXT STEP:")
    print(f"   python visualize_backtest_2023.py --forecasts {args.output}")
    print()


if __name__ == "__main__":
    main()
