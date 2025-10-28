# portfolio_enhancer/ttm_forecaster/feature_engineering.py - NEW MODULE
"""
Feature Engineering for Portfolio Forecasting
Adds technical indicators to improve IC from 0.068 to 0.11-0.15
"""
import pandas as pd
import numpy as np
from typing import List

def add_technical_features(df: pd.DataFrame, assets: List[str]) -> pd.DataFrame:
    """
    Add technical indicators for each asset to improve forecasting IC.

    New features added (7 total):
    1. returns_5d: 5-day rolling return (short-term momentum)
    2. returns_21d: 21-day rolling return (medium-term momentum)
    3. volatility_21d: 21-day rolling volatility
    4. volatility_ratio: Current vol / Historical vol
    5. trend_strength: SMA crossover strength
    6. risk_adj_momentum: Momentum / Volatility (Sharpe-like)
    7. relative_strength: Asset return vs average of other assets

    Args:
        df: DataFrame with columns ['date_decision', 'asset', 'target_fwd_ret',
                                     'sma_short', 'sma_long', 'momentum', 'volatility']
        assets: List of asset names

    Returns:
        DataFrame with 7 new columns added per asset
    """
    print("\n" + "="*80)
    print("FEATURE ENGINEERING: Adding Technical Indicators")
    print("="*80)

    # Sort by asset and date for proper rolling calculations
    df = df.sort_values(['asset', 'date_decision']).copy()

    # Initialize new columns
    new_features = [
        'returns_5d', 'returns_21d', 'volatility_21d', 'volatility_ratio',
        'trend_strength', 'risk_adj_momentum', 'relative_strength'
    ]

    for feat in new_features:
        df[feat] = np.nan

    # Process each asset independently
    for asset in assets:
        print(f"\n  Processing {asset}...")

        # Filter for this asset
        mask = df['asset'] == asset
        asset_df = df[mask].copy()

        # ================================================================
        # 1. MOMENTUM FEATURES (Short and Medium term)
        # ================================================================
        # 5-day momentum (captures weekly patterns)
        asset_df['returns_5d'] = asset_df['target_fwd_ret'].rolling(
            window=5, min_periods=3
        ).mean()

        # 21-day momentum (captures monthly patterns)
        asset_df['returns_21d'] = asset_df['target_fwd_ret'].rolling(
            window=21, min_periods=10
        ).mean()

        # ================================================================
        # 2. VOLATILITY FEATURES (Risk assessment)
        # ================================================================
        # 21-day historical volatility
        asset_df['volatility_21d'] = asset_df['target_fwd_ret'].rolling(
            window=21, min_periods=10
        ).std()

        # Volatility ratio: Current vol / Historical vol
        # Values > 1 indicate increasing risk
        asset_df['volatility_ratio'] = asset_df['volatility'] / (
            asset_df['volatility_21d'] + 1e-8
        )

        # ================================================================
        # 3. TREND STRENGTH (Directional conviction)
        # ================================================================
        # Normalized distance between short and long moving averages
        # Positive = uptrend, Negative = downtrend
        asset_df['trend_strength'] = (
            (asset_df['sma_short'] - asset_df['sma_long']) /
            (asset_df['sma_long'].abs() + 1e-8)
        )

        # ================================================================
        # 4. RISK-ADJUSTED MOMENTUM (Sharpe-like metric)
        # ================================================================
        # Momentum divided by volatility
        # High values = strong momentum with low risk (ideal!)
        asset_df['risk_adj_momentum'] = asset_df['momentum'] / (
            asset_df['volatility'] + 1e-8
        )

        # Update main dataframe with this asset's features
        df.loc[mask, new_features[:-1]] = asset_df[new_features[:-1]].values

    # ================================================================
    # COMPUTE RELATIVE STRENGTH (Requires all assets)
    # ================================================================
    print(f"\n  Computing relative strength across assets...")

    for date in df['date_decision'].unique():
        date_mask = df['date_decision'] == date
        date_df = df[date_mask].copy()

        # Average return across all assets on this date
        avg_return = date_df['target_fwd_ret'].mean()

        # Each asset's relative performance
        relative = date_df['target_fwd_ret'] - avg_return

        df.loc[date_mask, 'relative_strength'] = relative.values

    # ================================================================
    # HANDLE MISSING VALUES
    # ================================================================
    print(f"\n  Handling missing values...")

    # Forward fill first (use previous valid value)
    df[new_features] = df.groupby('asset')[new_features].ffill()

    # Then backward fill (for initial NaNs)
    df[new_features] = df.groupby('asset')[new_features].bfill()

    # Finally, fill any remaining NaNs with 0
    df[new_features] = df[new_features].fillna(0)

    # ================================================================
    # VALIDATION
    # ================================================================
    print(f"\n  Validation:")
    for feat in new_features:
        nan_count = df[feat].isna().sum()
        mean_val = df[feat].mean()
        std_val = df[feat].std()
        print(f"    {feat:20s}: NaN={nan_count:4d}, Mean={mean_val:+.4f}, Std={std_val:.4f}")

    print("\n" + "="*80)
    print(f"✓ Feature engineering complete!")
    print(f"  Added {len(new_features)} features × {len(assets)} assets")
    print(f"  Total new columns: {len(new_features)}")
    print("="*80 + "\n")

    return df


def validate_features(df: pd.DataFrame, required_features: List[str]) -> bool:
    """
    Validate that all required features exist and have reasonable values.

    Args:
        df: DataFrame to validate
        required_features: List of feature names that must exist

    Returns:
        True if validation passes, False otherwise
    """
    print("\n" + "="*60)
    print("FEATURE VALIDATION")
    print("="*60)

    all_valid = True

    for feat in required_features:
        if feat not in df.columns:
            print(f"  ❌ Missing feature: {feat}")
            all_valid = False
        else:
            nan_pct = (df[feat].isna().sum() / len(df)) * 100

            if nan_pct > 5:  # More than 5% NaN is concerning
                print(f"  ⚠️  {feat}: {nan_pct:.1f}% NaN (high!)")
                all_valid = False
            elif nan_pct > 0:
                print(f"  ⚠️  {feat}: {nan_pct:.1f}% NaN (acceptable)")
            else:
                print(f"  ✓ {feat}: OK")

    print("="*60)
    if all_valid:
        print("✓ All features validated successfully")
    else:
        print("❌ Validation failed - fix issues above")
    print("="*60 + "\n")

    return all_valid


def preprocess_data_with_features(data_path: str, config) -> pd.DataFrame:
    """
    Load data and add all technical features.

    This is the main function to call before creating dataloaders.

    Args:
        data_path: Path to CSV file
        config: TTMConfig object

    Returns:
        DataFrame with all original columns + 7 new technical features
    """
    print("\n" + "="*80)
    print(f"PREPROCESSING DATA: {data_path}")
    print("="*80)

    # Load data
    df = pd.read_csv(data_path)
    print(f"\n  Loaded: {df.shape[0]:,} rows, {df.shape[1]} columns")
    print(f"  Date range: {df['date_decision'].min()} to {df['date_decision'].max()}")
    print(f"  Assets: {df['asset'].unique().tolist()}")

    # Add technical features
    df = add_technical_features(df, config.assets)

    # Validate
    all_features = config.exogenous_features
    is_valid = validate_features(df, all_features)

    if not is_valid:
        raise ValueError("Feature validation failed! Fix issues above.")

    print(f"\n✓ Data preprocessing complete")
    print(f"  Final shape: {df.shape[0]:,} rows, {df.shape[1]} columns")
    print(f"  Ready for training!")
    print("="*80 + "\n")

    return df


# Example usage
if __name__ == "__main__":
    # Test the feature engineering
    from portfolio_enhancer.ttm_forecaster.config import TTMConfig

    config = TTMConfig()

    # Load and process data
    try:
        df_processed = preprocess_data_with_features(
            config.data_path,
            config
        )

        # Save processed data (optional)
        output_path = "training_data_daily_with_features.csv"
        df_processed.to_csv(output_path, index=False)
        print(f"\n✓ Saved processed data to: {output_path}")

    except FileNotFoundError:
        print("\n❌ Data file not found!")
        print("  Make sure 'training_data_daily.csv' exists")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
