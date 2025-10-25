# portfolio_enhancer/ttm_forecaster/asset_forecaster.py
"""
Individual Asset Forecasting Module
Generates time series predictions for each asset separately.
Used for visualization and analysis of TTM forecast accuracy.
"""

import pandas as pd
import numpy as np
import torch
from typing import Dict, Tuple, Optional
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)


class AssetForecaster:
    """
    Generate walk-forward time series forecasts for individual assets.

    Usage:
        forecaster = AssetForecaster(model, dataset)
        forecast_df = forecaster.forecast_asset_timeseries(
            asset_name='Equities',
            start_date='2023-01-01',
            end_date='2023-12-31'
        )
    """

    def __init__(self, model, dataset):
        """
        Args:
            model: Trained TTMFinancialModel
            dataset: PortfolioTSDataset with normalization parameters
        """
        self.model = model
        self.dataset = dataset
        self.model.eval()  # Set to evaluation mode

        logger.info(f"AssetForecaster initialized with model on {model.device}")

    def forecast_asset_timeseries(
            self,
            asset_name: str,
            start_date: str,
            end_date: str
    ) -> pd.DataFrame:
        """
        Generate day-by-day walk-forward forecasts for a single asset.

        Args:
            asset_name: One of ['Equities', 'Gold', 'REITs', 'Bitcoin']
            start_date: Start date for forecasting (YYYY-MM-DD)
            end_date: End date for forecasting (YYYY-MM-DD)

        Returns:
            DataFrame with columns:
                - date: Forecast date
                - actual_return: Actual realized return
                - predicted_return: TTM predicted return
                - predicted_vol: Predicted volatility
                - p10: 10th percentile
                - p50: Median (50th percentile)
                - p90: 90th percentile
                - error: Prediction error (actual - predicted)
                - abs_error: Absolute prediction error
        """
        if asset_name not in self.dataset.assets:
            raise ValueError(f"Unknown asset: {asset_name}. Choose from {self.dataset.assets}")

        asset_idx = self.dataset.assets.index(asset_name)

        # Filter dates
        start_date_dt = pd.to_datetime(start_date)
        end_date_dt = pd.to_datetime(end_date)

        forecast_dates = [
            d for d in self.dataset.dates
            if start_date_dt <= d <= end_date_dt
        ]

        if len(forecast_dates) == 0:
            raise ValueError(f"No data found between {start_date} and {end_date}")

        logger.info(f"Forecasting {asset_name}: {len(forecast_dates)} dates from {start_date} to {end_date}")

        # Generate forecasts
        results = []

        with torch.no_grad():
            for date_idx, date in enumerate(tqdm(forecast_dates, desc=f"Forecasting {asset_name}")):
                try:
                    # Get the sample index in dataset
                    full_date_idx = self.dataset.dates.index(date)

                    # Need context_length history
                    if full_date_idx < self.dataset.context_length:
                        continue

                    # Get sample
                    sample_idx = full_date_idx - self.dataset.context_length
                    sample = self.dataset[sample_idx]

                    # Prepare input
                    context = sample['context'].unsqueeze(0).to(self.model.device)  # [1, L, n_assets]
                    exogenous = sample['exogenous'].unsqueeze(0).to(self.model.device)  # [1, L, n_exog]

                    # Predict
                    predictions, _ = self.model(context, exogenous)

                    # Extract asset-specific predictions
                    pred_return = predictions[0, asset_idx, 0].cpu().item()  # Expected return
                    pred_vol = predictions[0, asset_idx, 1].cpu().item()  # Volatility
                    pred_p10 = predictions[0, asset_idx, 2].cpu().item()  # 10th percentile
                    pred_p50 = predictions[0, asset_idx, 3].cpu().item()  # Median
                    pred_p90 = predictions[0, asset_idx, 4].cpu().item()  # 90th percentile

                    # Get actual return
                    actual_return = sample['target'][asset_idx].item()

                    # Denormalize returns
                    pred_return_denorm = self.dataset.inverse_transform_returns(
                        np.array([pred_return]), asset_name
                    )[0]
                    actual_return_denorm = self.dataset.inverse_transform_returns(
                        np.array([actual_return]), asset_name
                    )[0]

                    # Denormalize quantiles
                    pred_p10_denorm = self.dataset.inverse_transform_returns(
                        np.array([pred_p10]), asset_name
                    )[0]
                    pred_p50_denorm = self.dataset.inverse_transform_returns(
                        np.array([pred_p50]), asset_name
                    )[0]
                    pred_p90_denorm = self.dataset.inverse_transform_returns(
                        np.array([pred_p90]), asset_name
                    )[0]

                    # Calculate error
                    error = actual_return_denorm - pred_return_denorm

                    results.append({
                        'date': date,
                        'actual_return': actual_return_denorm,
                        'predicted_return': pred_return_denorm,
                        'predicted_vol': pred_vol,
                        'p10': pred_p10_denorm,
                        'p50': pred_p50_denorm,
                        'p90': pred_p90_denorm,
                        'error': error,
                        'abs_error': abs(error)
                    })

                except Exception as e:
                    logger.warning(f"Failed to forecast {asset_name} on {date}: {e}")
                    continue

        # Convert to DataFrame
        forecast_df = pd.DataFrame(results)

        logger.info(f"Generated {len(forecast_df)} forecasts for {asset_name}")

        return forecast_df

    def calculate_metrics(self, forecast_df: pd.DataFrame, asset_name: str) -> Dict[str, float]:
        """
        Calculate forecast accuracy metrics for an asset.

        Args:
            forecast_df: DataFrame from forecast_asset_timeseries()
            asset_name: Asset name (for logging)

        Returns:
            Dictionary with metrics:
                - ic: Information Coefficient (correlation)
                - rank_ic: Rank Information Coefficient (Spearman)
                - rmse: Root Mean Squared Error
                - mae: Mean Absolute Error
                - hit_rate: Directional accuracy (%)
                - mean_error: Average error
                - std_error: Standard deviation of error
        """
        actual = forecast_df['actual_return'].values
        predicted = forecast_df['predicted_return'].values

        # Information Coefficient (Pearson correlation)
        ic = np.corrcoef(actual, predicted)[0, 1]

        # Rank IC (Spearman correlation)
        from scipy.stats import spearmanr
        rank_ic, _ = spearmanr(actual, predicted)

        # RMSE
        rmse = np.sqrt(np.mean((actual - predicted) ** 2))

        # MAE
        mae = np.mean(np.abs(actual - predicted))

        # Hit Rate (directional accuracy)
        actual_direction = np.sign(actual)
        predicted_direction = np.sign(predicted)
        hit_rate = np.mean(actual_direction == predicted_direction) * 100

        # Error statistics
        errors = forecast_df['error'].values
        mean_error = np.mean(errors)
        std_error = np.std(errors)

        metrics = {
            'asset': asset_name,
            'ic': ic,
            'rank_ic': rank_ic,
            'rmse': rmse,
            'mae': mae,
            'hit_rate': hit_rate,
            'mean_error': mean_error,
            'std_error': std_error,
            'n_forecasts': len(forecast_df)
        }

        logger.info(f"Metrics for {asset_name}:")
        logger.info(f"  IC: {ic:.4f}")
        logger.info(f"  Rank IC: {rank_ic:.4f}")
        logger.info(f"  RMSE: {rmse:.4f}")
        logger.info(f"  Hit Rate: {hit_rate:.2f}%")

        return metrics

    def generate_all_assets(
            self,
            start_date: str,
            end_date: str
    ) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
        """
        Generate forecasts for all 4 assets.

        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)

        Returns:
            Tuple of:
                - forecasts_dict: {asset_name: forecast_df}
                - metrics_df: DataFrame with metrics for all assets
        """
        logger.info(f"\n{'=' * 70}")
        logger.info(f"Generating forecasts for all assets: {start_date} to {end_date}")
        logger.info(f"{'=' * 70}\n")

        forecasts_dict = {}
        metrics_list = []

        for asset_name in self.dataset.assets:
            # Generate forecast
            forecast_df = self.forecast_asset_timeseries(
                asset_name=asset_name,
                start_date=start_date,
                end_date=end_date
            )

            forecasts_dict[asset_name] = forecast_df

            # Calculate metrics
            metrics = self.calculate_metrics(forecast_df, asset_name)
            metrics_list.append(metrics)

            print()  # Blank line for readability

        # Create metrics DataFrame
        metrics_df = pd.DataFrame(metrics_list)

        # Print summary table
        print(f"\n{'=' * 70}")
        print("FORECAST ACCURACY SUMMARY")
        print(f"{'=' * 70}")
        print(metrics_df.to_string(index=False))
        print(f"{'=' * 70}\n")

        return forecasts_dict, metrics_df

    def save_forecasts(
            self,
            forecasts_dict: Dict[str, pd.DataFrame],
            output_dir: str,
            prefix: str = ''
    ):
        """
        Save forecast DataFrames to CSV files.

        Args:
            forecasts_dict: {asset_name: forecast_df}
            output_dir: Directory to save files
            prefix: Optional prefix for filenames
        """
        import os
        os.makedirs(output_dir, exist_ok=True)

        for asset_name, forecast_df in forecasts_dict.items():
            filename = f"{prefix}{asset_name}_forecast.csv" if prefix else f"{asset_name}_forecast.csv"
            filepath = os.path.join(output_dir, filename)

            forecast_df.to_csv(filepath, index=False)
            logger.info(f"Saved {asset_name} forecasts to {filepath}")

        logger.info(f"\n✓ All forecasts saved to {output_dir}")
