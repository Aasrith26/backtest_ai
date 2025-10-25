# portfolio_enhancer/forecaster.py - UPDATED (NO FALLBACK, RAISE ERRORS)
"""
Updated forecaster.py with TTM integration.
CRITICAL: No EWMA fallback - raises detailed errors if TTM fails.
"""

import pandas as pd
import numpy as np
import logging
import torch
from typing import Optional, Dict

logger = logging.getLogger(__name__)

# TTM Integration
USE_TTM = False  # Toggle via initialize_ttm_model()
TTM_MODEL = None
TTM_DATASET = None


class TTMForecastError(Exception):
    """
    Custom exception for TTM forecasting failures.
    Provides detailed context for debugging.
    """

    def __init__(self, message: str, context: Optional[Dict] = None):
        super().__init__(message)
        self.context = context or {}
        self.message = message

    def __str__(self):
        error_msg = f"\n{'=' * 80}\n"
        error_msg += "TTM FORECASTING ERROR\n"
        error_msg += f"{'=' * 80}\n\n"
        error_msg += f"Error: {self.message}\n\n"

        if self.context:
            error_msg += "Context:\n"
            for key, value in self.context.items():
                error_msg += f"  {key}: {value}\n"
            error_msg += "\n"

        error_msg += "Troubleshooting:\n"
        error_msg += "  1. Check model checkpoint exists: ls checkpoints/ttm/\n"
        error_msg += "  2. Verify model was initialized: initialize_ttm_model(...)\n"
        error_msg += "  3. Check input data shapes match expected format\n"
        error_msg += "  4. Review TensorBoard logs: tensorboard --logdir=runs/ttm\n"
        error_msg += "  5. Check device (CUDA/CPU) availability\n\n"
        error_msg += f"{'=' * 80}\n"

        return error_msg


def initialize_ttm_model(checkpoint_path: str, config_path: Optional[str] = None):
    """
    Initialize TTM model for inference.
    Call this once at startup (in main.py).

    Args:
        checkpoint_path: Path to trained TTM checkpoint
        config_path: Optional path to config file

    Raises:
        TTMForecastError: If model initialization fails
    """
    global TTM_MODEL, TTM_DATASET, USE_TTM

    try:
        from portfolio_enhancer.ttm_forecaster.config import get_config
        from portfolio_enhancer.ttm_forecaster.ttm_model import TTMFinancialModel
        from portfolio_enhancer.ttm_forecaster.data_prep import create_dataloaders

        # Check checkpoint exists
        import os
        if not os.path.exists(checkpoint_path):
            raise TTMForecastError(
                f"Checkpoint file not found: {checkpoint_path}",
                context={
                    'checkpoint_path': checkpoint_path,
                    'solution': 'Train model first: python ttm_train.py --mode full --epochs 100'
                }
            )

        # Load config
        config = get_config()

        # Load model
        logger.info(f"Loading TTM model from {checkpoint_path}...")
        TTM_MODEL, checkpoint = TTMFinancialModel.load_checkpoint(checkpoint_path, config)
        TTM_MODEL.eval()  # Set to evaluation mode

        # Load dataset for normalization parameters
        logger.info("Loading dataset for normalization...")
        _, _, _, TTM_DATASET = create_dataloaders(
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
            horizon='W'
        )

        USE_TTM = True

        # Log success
        logger.info("=" * 70)
        logger.info("✓ TTM MODEL INITIALIZED SUCCESSFULLY")
        logger.info("=" * 70)
        logger.info(f"  Checkpoint: {checkpoint_path}")
        logger.info(f"  Epoch: {checkpoint['epoch']}")
        logger.info(f"  Validation IC: {checkpoint['metrics'].get('val_ic', 'N/A'):.4f}")
        logger.info(f"  Validation RMSE: {checkpoint['metrics'].get('val_rmse', 'N/A'):.4f}")
        logger.info(f"  Device: {TTM_MODEL.device}")
        logger.info(f"  Assets: {config.assets}")
        logger.info("=" * 70)

    except TTMForecastError:
        raise  # Re-raise our custom errors
    except Exception as e:
        raise TTMForecastError(
            f"Failed to initialize TTM model: {str(e)}",
            context={
                'error_type': type(e).__name__,
                'checkpoint_path': checkpoint_path,
                'traceback': str(e)
            }
        ) from e


def generate_forecasted_returns(
        returns_df: pd.DataFrame,
        asset_sentiment_scores: dict,
        exogenous_df: Optional[pd.DataFrame] = None,
        use_ttm: bool = None
) -> pd.Series:
    """
    Generate forecasted returns using TTM (NO EWMA FALLBACK).

    Args:
        returns_df: DataFrame of historical returns [date, Equities, Gold, REITs, Bitcoin]
        asset_sentiment_scores: Dict mapping asset names to sentiment scores
        exogenous_df: DataFrame with exogenous features [date, VIX, TNX, DXY, ...]
        use_ttm: Override global USE_TTM flag

    Returns:
        pd.Series: Forecasted returns per asset

    Raises:
        TTMForecastError: If TTM forecasting fails (NO FALLBACK)
    """
    # Determine forecasting mode
    use_ttm_forecaster = use_ttm if use_ttm is not None else USE_TTM

    if not use_ttm_forecaster:
        raise TTMForecastError(
            "TTM forecasting is disabled but no fallback allowed",
            context={
                'use_ttm': use_ttm_forecaster,
                'USE_TTM': USE_TTM,
                'solution': 'Call initialize_ttm_model() or set use_ttm=True'
            }
        )

    # Check model initialized
    if TTM_MODEL is None:
        raise TTMForecastError(
            "TTM model not initialized",
            context={
                'model_loaded': False,
                'dataset_loaded': TTM_DATASET is not None,
                'solution': 'Call initialize_ttm_model(checkpoint_path) before forecasting'
            }
        )

    if TTM_DATASET is None:
        raise TTMForecastError(
            "TTM dataset not initialized",
            context={
                'model_loaded': TTM_MODEL is not None,
                'dataset_loaded': False,
                'solution': 'Dataset should load automatically with model'
            }
        )

    # Validate inputs
    if returns_df is None or returns_df.empty:
        raise TTMForecastError(
            "Empty returns_df provided",
            context={
                'returns_df_shape': None,
                'solution': 'Provide historical returns DataFrame'
            }
        )

    if exogenous_df is None or exogenous_df.empty:
        raise TTMForecastError(
            "Missing exogenous features (VIX, TNX, DXY required)",
            context={
                'exogenous_provided': False,
                'solution': 'Provide exogenous DataFrame with VIX, TNX, DXY columns'
            }
        )

    # Generate TTM forecasts (with detailed error handling)
    try:
        logger.info("Generating TTM forecasts...")
        forecasts = _generate_ttm_forecasts(returns_df, exogenous_df, asset_sentiment_scores)
        logger.info(f"✓ TTM forecasts generated: {dict(forecasts)}")
        return forecasts

    except torch.cuda.OutOfMemoryError as e:
        raise TTMForecastError(
            "CUDA out of memory during TTM inference",
            context={
                'error_type': 'cuda_oom',
                'device': str(TTM_MODEL.device),
                'context_length': TTM_DATASET.context_length,
                'solution': 'Reduce context_length in config.py or switch to CPU'
            }
        ) from e

    except ValueError as e:
        raise TTMForecastError(
            f"Invalid input data: {str(e)}",
            context={
                'error_type': 'invalid_input',
                'returns_shape': returns_df.shape,
                'exog_shape': exogenous_df.shape if exogenous_df is not None else None,
                'expected_assets': TTM_DATASET.assets,
                'solution': 'Check DataFrame columns match expected assets'
            }
        ) from e

    except RuntimeError as e:
        raise TTMForecastError(
            f"Runtime error during TTM forward pass: {str(e)}",
            context={
                'error_type': 'runtime_error',
                'model_state': 'training' if TTM_MODEL.training else 'eval',
                'device': str(TTM_MODEL.device),
                'solution': 'Check model checkpoint integrity, retrain if necessary'
            }
        ) from e

    except Exception as e:
        raise TTMForecastError(
            f"Unexpected error during TTM forecasting: {str(e)}",
            context={
                'error_type': type(e).__name__,
                'model_device': str(TTM_MODEL.device),
                'context_length': TTM_DATASET.context_length,
                'traceback': str(e)
            }
        ) from e


def _generate_ttm_forecasts(
        returns_df: pd.DataFrame,
        exogenous_df: pd.DataFrame,
        asset_sentiment_scores: dict
) -> pd.Series:
    """
    Internal function: Generate forecasts using TTM model.

    Args:
        returns_df: Historical returns
        exogenous_df: Exogenous features (VIX, TNX, DXY)
        asset_sentiment_scores: Sentiment scores (optional adjustment)

    Returns:
        pd.Series: Forecasted returns per asset

    Raises:
        ValueError: If input data is invalid
    """
    from portfolio_enhancer.ttm_forecaster.data_prep import prepare_data_for_inference

    # Validate asset columns
    required_assets = TTM_DATASET.assets
    missing_assets = set(required_assets) - set(returns_df.columns)
    if missing_assets:
        raise ValueError(
            f"Missing asset columns in returns_df: {missing_assets}. "
            f"Required: {required_assets}"
        )

    # Validate exogenous columns
    required_exog = TTM_DATASET.exog_features
    missing_exog = set(required_exog) - set(exogenous_df.columns)
    if missing_exog:
        raise ValueError(
            f"Missing exogenous columns: {missing_exog}. "
            f"Required: {required_exog}"
        )

    # Check sufficient history
    if len(returns_df) < TTM_DATASET.context_length:
        raise ValueError(
            f"Insufficient history: need {TTM_DATASET.context_length} rows, "
            f"got {len(returns_df)}"
        )

    # Prepare data for inference
    try:
        inference_data = prepare_data_for_inference(
            returns_history=returns_df,
            exog_history=exogenous_df,
            dataset=TTM_DATASET,
            context_length=TTM_MODEL.config.context_length
        )
    except Exception as e:
        raise ValueError(f"Failed to prepare inference data: {str(e)}") from e

    # Move to device
    context = inference_data['context'].to(TTM_MODEL.device)
    exogenous = inference_data['exogenous'].to(TTM_MODEL.device)

    # Generate predictions
    with torch.no_grad():
        predictions = TTM_MODEL.predict(context, exogenous, return_dict=True)

    # Extract expected returns
    expected_returns = predictions['expected_return'].cpu().numpy()[0]  # [n_assets]

    # Create Series with asset names
    assets = TTM_DATASET.assets
    forecasts = pd.Series(expected_returns, index=assets)

    # Optional: Adjust with sentiment scores (MILD adjustment only)
    if asset_sentiment_scores:
        for asset, sentiment in asset_sentiment_scores.items():
            if asset in forecasts.index:
                sentiment_clipped = np.clip(float(sentiment), -0.2, 0.2)
                forecasts.loc[asset] *= (1.0 + sentiment_clipped * 0.3)  # Max ±6% adjustment

    # Denormalize returns
    for i, asset in enumerate(assets):
        forecasts.loc[asset] = TTM_DATASET.inverse_transform_returns(
            np.array([forecasts.loc[asset]]),
            asset
        )[0]

    # Clip to reasonable bounds
    forecasts = forecasts.clip(lower=-0.5, upper=1.0)

    return forecasts


def get_ttm_uncertainty(
        returns_df: pd.DataFrame,
        exogenous_df: pd.DataFrame
) -> Dict[str, np.ndarray]:
    """
    Get uncertainty estimates from TTM (p10, p50, p90, volatility).
    Use this for scenario generation and risk throttling.

    Args:
        returns_df: Historical returns
        exogenous_df: Exogenous features

    Returns:
        Dictionary with keys: 'p10', 'p50', 'p90', 'volatility' (each [n_assets])

    Raises:
        TTMForecastError: If TTM not available or inference fails
    """
    if TTM_MODEL is None or not USE_TTM:
        raise TTMForecastError(
            "Cannot get uncertainty: TTM not initialized",
            context={'use_ttm': USE_TTM, 'model_loaded': False}
        )

    try:
        from portfolio_enhancer.ttm_forecaster.data_prep import prepare_data_for_inference

        inference_data = prepare_data_for_inference(
            returns_history=returns_df,
            exog_history=exogenous_df,
            dataset=TTM_DATASET,
            context_length=TTM_MODEL.config.context_length
        )

        context = inference_data['context'].to(TTM_MODEL.device)
        exogenous = inference_data['exogenous'].to(TTM_MODEL.device)

        with torch.no_grad():
            predictions = TTM_MODEL.predict(context, exogenous, return_dict=True)

        uncertainty = {
            'p10': predictions['p10'].cpu().numpy()[0],
            'p50': predictions['p50'].cpu().numpy()[0],
            'p90': predictions['p90'].cpu().numpy()[0],
            'volatility': predictions['volatility'].cpu().numpy()[0]
        }

        return uncertainty

    except Exception as e:
        raise TTMForecastError(
            f"Failed to get TTM uncertainty: {str(e)}",
            context={'error_type': type(e).__name__}
        ) from e


# Validation function
def validate_ttm_status() -> Dict[str, any]:
    """
    Check TTM status for debugging.

    Returns:
        Dictionary with status information
    """
    return {
        'use_ttm': USE_TTM,
        'model_loaded': TTM_MODEL is not None,
        'dataset_loaded': TTM_DATASET is not None,
        'model_device': str(TTM_MODEL.device) if TTM_MODEL else None,
        'model_training': TTM_MODEL.training if TTM_MODEL else None,
        'assets': TTM_DATASET.assets if TTM_DATASET else None,
        'context_length': TTM_DATASET.context_length if TTM_DATASET else None
    }
