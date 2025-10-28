"""
Data preparation for TTM Financial Forecasting - UPDATED WITH FEATURE ENGINEERING
Handles datasets with multiple horizons (1d, 5d, 10d, 21d) by filtering for 1d only
NOW INCLUDES: Automatic feature engineering for 7 technical indicators
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader

# ============================================================================
# CRITICAL ADDITION: Import feature engineering
# ============================================================================
from feature_engineering import add_technical_features


def parse_dates_flexible(date_series):
    """Parse dates flexibly"""
    try:
        return pd.to_datetime(date_series)
    except:
        return pd.to_datetime(date_series, format='mixed')


def load_and_prepare_data(config, split='train'):
    """
    Load and prepare panel data for training/validation/testing.
    UPDATED:
    1. Adds feature engineering for 7 technical indicators
    2. Filters for horizon="1d" FIRST before date splitting

    Returns:
        returns_norm: np.array of shape (T, n_assets) - normalized returns
        exog_norm: np.array of shape (T, n_exog) - normalized exogenous features
        targets: np.array of shape (T, n_assets) - target returns (normalized)
        regimes: np.array of shape (T,) - market regimes
        dates: list of dates
        scaler: StandardScaler for inverse transform
    """

    print(f"✓ Prepared data: Loading {config.data_path}")

    # ================================================================
    # STEP 1: Load raw data
    # ================================================================
    df = pd.read_csv(config.data_path)

    print(f"  Raw data shape: {df.shape}")
    print(f"  Columns: {df.columns.tolist()}")

    # ================================================================
    # STEP 1.5: FEATURE ENGINEERING - Add technical indicators
    # ================================================================
    # This adds 7 new columns: returns_5d, returns_21d, volatility_21d,
    # volatility_ratio, trend_strength, risk_adj_momentum, relative_strength
    print(f"\n  Running feature engineering...")
    df = add_technical_features(df, config.assets)
    print(f"  After feature engineering: {df.shape}")
    print(f"  New columns added: 7 technical indicators\n")

    # ================================================================
    # STEP 2: CRITICAL - Filter for 1d horizon FIRST!
    # ================================================================
    if 'horizon' in df.columns:
        print(f"  Unique horizons in data: {df['horizon'].unique()}")
        df = df[df['horizon'] == '1d'].copy()
        print(f"  After filtering horizon='1d': {df.shape}")

    if len(df) == 0:
        raise ValueError("No data after filtering for horizon='1d'!")

    # ================================================================
    # STEP 3: Parse dates
    # ================================================================
    if 'date_decision' in df.columns:
        date_col = 'date_decision'
    elif 'date' in df.columns:
        date_col = 'date'
    else:
        raise ValueError(f"No date column found! Columns: {df.columns.tolist()}")

    df[date_col] = parse_dates_flexible(df[date_col])

    # ================================================================
    # STEP 4: Filter by date range for this split
    # ================================================================
    if split == 'train':
        start_date = pd.to_datetime(config.train_start)
        end_date = pd.to_datetime(config.train_end)
    elif split == 'val':
        start_date = pd.to_datetime(config.val_start)
        end_date = pd.to_datetime(config.val_end)
    elif split == 'test':
        start_date = pd.to_datetime(config.test_start)
        end_date = pd.to_datetime(config.test_end)
    else:
        raise ValueError(f"Invalid split: {split}")

    df = df[(df[date_col] >= start_date) & (df[date_col] <= end_date)].copy()

    if len(df) == 0:
        raise ValueError(f"No data found for {split} split ({start_date} to {end_date})")

    print(f"  {split.upper()} split: {start_date} to {end_date}")
    print(f"  After date filtering: {df.shape}")

    # ================================================================
    # STEP 5: Pivot to panel format (dates x assets)
    # ================================================================
    dates = sorted(df[date_col].unique())
    assets = sorted(df['asset'].unique())

    print(f"  Dates: {len(dates)} unique dates")
    print(f"  Assets: {assets}")

    # Create returns matrix (T x n_assets)
    returns = []
    exog_list = []

    for date in dates:
        date_data = df[df[date_col] == date]

        # Returns for each asset
        returns_row = []
        for asset in assets:
            asset_data = date_data[date_data['asset'] == asset]
            if len(asset_data) > 0:
                returns_row.append(asset_data['target_fwd_ret'].iloc[0])
            else:
                returns_row.append(np.nan)

        returns.append(returns_row)

        # Exogenous features (same for all assets on given date)
        # NOW INCLUDES 13 FEATURES (was 6)
        exog_row = []
        first_row = date_data.iloc[0]
        for feat in config.exogenous_features:
            if feat in first_row:
                exog_row.append(first_row[feat])
            else:
                # Fallback for missing features
                print(f"  ⚠️  Feature '{feat}' not found, using 0.0")
                exog_row.append(0.0)

        exog_list.append(exog_row)

    returns = np.array(returns)  # Shape: (T, n_assets)
    exog = np.array(exog_list)  # Shape: (T, n_exog) - now 13 instead of 6

    print(f"  Returns shape: {returns.shape}")
    print(f"  Exogenous shape: {exog.shape} (expected: (T, {config.n_exog}))")

    # ================================================================
    # STEP 6: Handle NaNs
    # ================================================================
    # Fill NaNs with 0 (or forward fill)
    returns = pd.DataFrame(returns).fillna(0).values

    # Use ffill() instead of deprecated fillna(method='ffill')
    exog = pd.DataFrame(exog).ffill().fillna(0).values

    # ================================================================
    # STEP 7: Normalize features
    # ================================================================
    scaler = StandardScaler()
    returns_norm = scaler.fit_transform(returns)

    exog_scaler = StandardScaler()
    exog_norm = exog_scaler.fit_transform(exog)

    # Targets are same as returns (next-day prediction)
    targets = returns_norm.copy()

    # Regimes (dummy for now)
    regimes = np.zeros(len(dates), dtype=int)

    print(f"✓ Normalized all features")

    return returns_norm, exog_norm, targets, regimes, dates, scaler


def create_dataloaders(config):
    """
    Create DataLoaders for train/val/test splits.
    UPDATED: Works with filtered daily 1d horizon data + feature engineering
    """

    print(f"\n{'=' * 60}")
    print(f"Creating DataLoaders for horizon={config.horizon}")
    print(f"{'=' * 60}")

    # Load data for each split
    train_returns, train_exog, train_targets, train_regimes, train_dates, train_scaler = \
        load_and_prepare_data(config, 'train')

    val_returns, val_exog, val_targets, val_regimes, val_dates, val_scaler = \
        load_and_prepare_data(config, 'val')

    test_returns, test_exog, test_targets, test_regimes, test_dates, test_scaler = \
        load_and_prepare_data(config, 'test')

    # Check we have enough data
    if len(train_dates) < config.context_length:
        raise ValueError(f"Training dataset is empty! Need at least {config.context_length} samples")

    # Create datasets
    train_dataset = TimeSeriesDataset(
        train_returns, train_exog, train_targets, train_regimes, train_dates, config
    )

    val_dataset = TimeSeriesDataset(
        val_returns, val_exog, val_targets, val_regimes, val_dates, config
    )

    test_dataset = TimeSeriesDataset(
        test_returns, test_exog, test_targets, test_regimes, test_dates, config
    )

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        drop_last=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        drop_last=False
    )

    print(f"\n✓ Created DataLoaders:")
    print(f"  Train: {len(train_loader)} batches ({len(train_dataset)} samples)")
    print(f"  Val:   {len(val_loader)} batches ({len(val_dataset)} samples)")
    print(f"  Test:  {len(test_loader)} batches ({len(test_dataset)} samples)")

    return train_loader, val_loader, test_loader, train_dataset


class TimeSeriesDataset(Dataset):
    """
    Time series dataset for financial forecasting.
    Creates sliding windows of context + target.
    """

    def __init__(self, returns, exog, targets, regimes, dates, config):
        """
        Args:
            returns: (T, n_assets) normalized returns
            exog: (T, n_exog) normalized exogenous features (NOW 13 features)
            targets: (T, n_assets) target returns
            regimes: (T,) market regimes
            dates: list of T dates
            config: TTMConfig object
        """
        self.returns = returns
        self.exog = exog
        self.targets = targets
        self.regimes = regimes
        self.dates = dates
        self.config = config

        self.context_length = config.context_length
        self.n_assets = config.n_assets
        self.n_exog = config.n_exog

        # Valid indices (need context_length history)
        self.valid_indices = list(range(self.context_length, len(dates)))

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        """
        Returns a sample: context window + target
        """
        # Map to actual data index
        data_idx = self.valid_indices[idx]

        # Context window: [data_idx - context_length : data_idx]
        context_start = data_idx - self.context_length
        context_end = data_idx

        context_returns = self.returns[context_start:context_end]  # (context_length, n_assets)
        context_exog = self.exog[context_start:context_end]  # (context_length, n_exog=13)

        # Target: next time step
        target_returns = self.targets[data_idx]  # (n_assets,)
        regime = self.regimes[data_idx]

        # Convert to tensors
        context_returns = torch.FloatTensor(context_returns)
        context_exog = torch.FloatTensor(context_exog)
        target_returns = torch.FloatTensor(target_returns)
        regime = torch.LongTensor([regime])

        return {
            'context': context_returns,  # (context_length, n_assets)
            'exogenous': context_exog,  # (context_length, n_exog=13)
            'target': target_returns,  # (n_assets,)
            'regime': regime,  # (1,)
            #'date': self.dates[data_idx]
        }


def prepare_data_for_inference(config, date_range=None):
    """
    Prepare data for inference/forecasting.
    UPDATED: Filters for 1d horizon + adds feature engineering

    Args:
        config: TTMConfig
        date_range: tuple of (start_date, end_date) or None for all data

    Returns:
        Dataset ready for inference
    """
    df = pd.read_csv(config.data_path)

    # Add feature engineering
    df = add_technical_features(df, config.assets)

    # Filter for 1d horizon
    if 'horizon' in df.columns:
        df = df[df['horizon'] == '1d'].copy()

    # Parse dates
    if 'date_decision' in df.columns:
        date_col = 'date_decision'
    elif 'date' in df.columns:
        date_col = 'date'
    else:
        date_col = df.columns[0]

    df[date_col] = parse_dates_flexible(df[date_col])

    # Filter date range if specified
    if date_range:
        start_date, end_date = date_range
        df = df[(df[date_col] >= start_date) & (df[date_col] <= end_date)]

    # Create panel
    dates = sorted(df[date_col].unique())
    assets = sorted(df['asset'].unique())

    returns = []
    exog_list = []

    for date in dates:
        date_data = df[df[date_col] == date]

        returns_row = []
        for asset in assets:
            asset_data = date_data[date_data['asset'] == asset]
            if len(asset_data) > 0:
                returns_row.append(asset_data['target_fwd_ret'].iloc[0])
            else:
                returns_row.append(0.0)
        returns.append(returns_row)

        exog_row = []
        first_row = date_data.iloc[0]
        for feat in config.exogenous_features:
            exog_row.append(first_row.get(feat, 0.0))
        exog_list.append(exog_row)

    returns = np.array(returns)
    exog = np.array(exog_list)

    # Normalize
    scaler = StandardScaler()
    returns_norm = scaler.fit_transform(returns)

    exog_scaler = StandardScaler()
    exog_norm = exog_scaler.fit_transform(exog)

    targets = returns_norm.copy()
    regimes = np.zeros(len(dates), dtype=int)

    dataset = TimeSeriesDataset(
        returns_norm, exog_norm, targets, regimes, dates, config
    )

    return dataset, scaler


if __name__ == "__main__":
    # Test data loading
    from portfolio_enhancer.ttm_forecaster.config import TTMConfig

    config = TTMConfig()

    try:
        train_loader, val_loader, test_loader, train_dataset = create_dataloaders(config)
        print("\n✓ Data loading test passed!")
        print(f"\nVerify feature dimensions:")
        print(f"  Expected exogenous features: {config.n_exog}")
        print(f"  Sample batch:")
        batch = next(iter(train_loader))
        print(f"    Context shape: {batch['context'].shape}")
        print(f"    Exogenous shape: {batch['exogenous'].shape}")
        print(f"    Expected exogenous: [batch_size, {config.context_length}, {config.n_exog}]")
    except Exception as e:
        print(f"\n❌ Data loading test failed: {e}")
        import traceback

        traceback.print_exc()
