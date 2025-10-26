"""
Data preparation module for TTM-based portfolio forecasting.
FINAL FIXED VERSION - Removes date from batch (PyTorch can't handle Timestamps)
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Optional
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

from .config import TTMConfig


class FinancialTimeSeriesDataset(Dataset):
    """
    PyTorch Dataset for multi-asset financial time series.

    Each sample contains:
    - context: Historical returns (context_length x num_assets)
    - exogenous: Macro features (context_length x num_exog)
    - target: Forward returns (num_assets,)
    - regime: Market regime label
    """

    def __init__(
        self,
        returns: np.ndarray,  # (T, num_assets)
        exogenous: np.ndarray,  # (T, num_exog)
        targets: np.ndarray,  # (T, num_assets)
        regimes: Optional[np.ndarray],  # (T,)
        context_length: int,
        dates: List[pd.Timestamp]
    ):
        self.returns = returns
        self.exogenous = exogenous
        self.targets = targets
        self.regimes = regimes
        self.context_length = context_length
        self.dates = dates

        # Calculate valid indices (need context_length history)
        self.valid_indices = list(range(context_length, len(returns)))

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        # Get the actual index
        actual_idx = self.valid_indices[idx]

        # Get context window
        context_start = actual_idx - self.context_length
        context_end = actual_idx

        context = torch.FloatTensor(self.returns[context_start:context_end])
        exog = torch.FloatTensor(self.exogenous[context_start:context_end])
        target = torch.FloatTensor(self.targets[actual_idx])

        # Get regime if available
        regime = torch.LongTensor([self.regimes[actual_idx]]) if self.regimes is not None else torch.LongTensor([0])

        # CRITICAL FIX: Don't include date in batch (PyTorch can't handle Timestamps)
        # Store date separately if needed for debugging
        return {
            'context': context,
            'exogenous': exog,
            'target': target,
            'regime': regime
            # Removed 'date' field - PyTorch DataLoader can't collate pd.Timestamp
        }


def load_and_prepare_data(
    config: TTMConfig,
    split: str = 'train'
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], List[pd.Timestamp], StandardScaler]:
    """
    Load and prepare data for a given split.

    Args:
        config: Configuration object
        split: One of 'train', 'val', 'test'

    Returns:
        returns: Asset returns (T, num_assets)
        exogenous: Macro features (T, num_exog)
        targets: Forward returns (T, num_assets)
        regimes: Market regimes (T,) or None
        dates: List of dates
        scaler: Fitted StandardScaler (for inverse transform)
    """

    # Load data
    data_path = Path(config.data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    df = pd.read_csv(data_path)

    # Parse dates (handle different formats)
    try:
        df['date_decision'] = pd.to_datetime(df['date_decision'], dayfirst=True)
    except:
        df['date_decision'] = pd.to_datetime(df['date_decision'])

    # Filter by horizon
    df = df[df["horizon"] == "1d"].copy()

    # Get date range for split
    if split == 'train':
        start_date = pd.to_datetime(config.train_start)
        end_date = pd.to_datetime(config.train_end)
    elif split == 'val':
        start_date = pd.to_datetime(config.val_start)
        end_date = pd.to_datetime(config.val_end)
    else:  # test
        start_date = pd.to_datetime(config.test_start)
        end_date = pd.to_datetime(config.test_end)

    # Filter by date range
    mask = (df['date_decision'] >= start_date) & (df['date_decision'] <= end_date)
    df_split = df[mask].copy()

    if len(df_split) == 0:
        raise ValueError(f"No data found for {split} split ({start_date} to {end_date})")

    # Get unique dates and assets
    dates = sorted(df_split['date_decision'].unique())
    assets = sorted(df_split['asset'].unique())

    print(f"✓ Prepared data: {len(dates)} dates, {len(assets)} assets")

    # Pivot to get returns matrix
    returns_df = df_split.pivot(index='date_decision', columns='asset', values='target_fwd_ret')
    returns_df = returns_df.reindex(dates)
    returns = returns_df[assets].values

    print(f"  Returns shape: {returns.shape}")

    # Get exogenous features
    exog_cols = [col for col in df_split.columns if col in config.exogenous_features]
    if len(exog_cols) == 0:
        # Fallback to common macro features
        exog_cols = [col for col in df_split.columns if any(x in col for x in ['VIX', 'TNX', 'DXY', 'chg'])]

    # Get first row for each date (same exog for all assets)
    exog_df = df_split.drop_duplicates('date_decision').set_index('date_decision')[exog_cols]
    exog_df = exog_df.reindex(dates)
    exogenous = exog_df.values

    print(f"  Exogenous shape: {exogenous.shape}")

    # Get regimes if available
    regimes = None
    if 'regime' in df_split.columns:
        regime_df = df_split.drop_duplicates('date_decision').set_index('date_decision')['regime']
        regime_df = regime_df.reindex(dates)

        # Convert to numeric
        regime_map = {'risk_on': 0, 'risk_off': 1, 'neutral': 2}
        regimes = regime_df.map(regime_map).fillna(2).values.astype(int)

    # ========================================================================
    # CRITICAL FIX: CLIP EXTREME VALUES TO PREVENT NaN
    # ========================================================================
    # Cap returns at ±50% to prevent numerical instability
    returns = np.clip(returns, -0.5, 0.5)

    # Handle NaN and Inf
    returns = np.nan_to_num(returns, nan=0.0, posinf=0.5, neginf=-0.5)
    exogenous = np.nan_to_num(exogenous, nan=0.0, posinf=1.0, neginf=-1.0)

    # Normalize features
    scaler_returns = StandardScaler()
    scaler_exog = StandardScaler()

    returns_norm = scaler_returns.fit_transform(returns)
    exog_norm = scaler_exog.fit_transform(exogenous)

    # Additional safety: clip normalized values
    returns_norm = np.clip(returns_norm, -5, 5)  # Within 5 std devs
    exog_norm = np.clip(exog_norm, -5, 5)

    print("✓ Normalized all features")

    # Targets are same as returns (predicting next period)
    targets = returns.copy()

    return returns_norm, exog_norm, targets, regimes, dates, scaler_returns


def create_dataloaders(
    config: TTMConfig
) -> Tuple[DataLoader, DataLoader, DataLoader, Dataset]:
    """
    Create train, validation, and test dataloaders.

    Returns:
        train_loader, val_loader, test_loader, train_dataset
    """

    print("\n" + "="*60)
    print(f"Creating DataLoaders for horizon={config.horizon}")
    print("="*60)

    # Load data for each split
    train_returns, train_exog, train_targets, train_regimes, train_dates, train_scaler = \
        load_and_prepare_data(config, 'train')

    val_returns, val_exog, val_targets, val_regimes, val_dates, _ = \
        load_and_prepare_data(config, 'val')

    test_returns, test_exog, test_targets, test_regimes, test_dates, _ = \
        load_and_prepare_data(config, 'test')

    # Create datasets
    train_dataset = FinancialTimeSeriesDataset(
        train_returns, train_exog, train_targets, train_regimes,
        config.context_length, train_dates
    )

    val_dataset = FinancialTimeSeriesDataset(
        val_returns, val_exog, val_targets, val_regimes,
        config.context_length, val_dates
    )

    test_dataset = FinancialTimeSeriesDataset(
        test_returns, test_exog, test_targets, test_regimes,
        config.context_length, test_dates
    )

    # Check if datasets are non-empty
    if len(train_dataset) == 0:
        raise ValueError(f"Training dataset is empty! Need at least {config.context_length} samples")

    print(f"\n✓ Created DataLoaders:")
    print(f"  Train: {len(train_dataset) // config.batch_size + 1} batches ({len(train_dataset)} samples)")
    print(f"  Val:   {len(val_dataset) // config.batch_size + 1} batches ({len(val_dataset)} samples)")
    print(f"  Test:  {len(test_dataset) // config.batch_size + 1} batches ({len(test_dataset)} samples)")

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False  # Disable pin_memory to avoid warnings
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    return train_loader, val_loader, test_loader, train_dataset
