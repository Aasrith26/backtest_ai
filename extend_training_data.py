# extend_training_data.py
"""
Extend training_data_2025.csv to include 2014 and 2015 data
Fetches historical data using yfinance and replicates the same structure
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

# Asset ticker mapping
TICKERS = {
    'Equities': '^NSEI',  # NIFTY 50
    'Gold': 'GLD',
    'REITs': 'VNQ',
    'Bitcoin': 'BTC-USD'
}

# Macro indicator tickers
MACRO_TICKERS = {
    'VIX': '^VIX',
    'VIX3M': '^VIX3M',
    'TNX': '^TNX',  # 10-year Treasury
    'TYX': '^TYX',  # 30-year Treasury
    'FVX': '^FVX',  # 5-year Treasury
    'DXY': 'DX-Y.NYB'  # Dollar Index
}


def fetch_historical_data(ticker, start_date, end_date):
    """Fetch historical price data from yfinance"""
    print(f"  Fetching {ticker}...")
    try:
        data = yf.download(ticker, start=start_date, end=end_date, progress=False)
        if data.empty:
            print(f"    WARNING: No data for {ticker}")
            return pd.DataFrame()

        # Handle multi-index columns from yfinance
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.droplevel(1)

        return data
    except Exception as e:
        print(f"    ERROR: {str(e)}")
        return pd.DataFrame()


def calculate_returns(prices, horizon='W'):
    """Calculate forward returns for given horizon"""
    if horizon == 'W':
        periods = 7  # 7 days for weekly
    elif horizon == 'M':
        periods = 30  # ~30 days for monthly
    else:
        periods = 7

    returns = prices['Close'].pct_change(periods).shift(-periods)
    return returns


def calculate_regime(vix_data):
    """Calculate market regime based on VIX"""
    vix = vix_data['Close']

    # Simple regime detection
    regime = []
    for v in vix:
        # Convert to float if needed
        try:
            v_float = float(v) if not pd.isna(v) else np.nan
        except (ValueError, TypeError):
            v_float = np.nan

        if pd.isna(v_float):
            regime.append('neutral')
        elif v_float > 25:
            regime.append('risk_off')
        elif v_float < 15:
            regime.append('risk_on')
        else:
            regime.append('neutral')

    return pd.Series(regime, index=vix_data.index)


def calculate_kpi_composite(asset_returns, vix, regime):
    """
    Generate synthetic KPI composite scores
    Based on asset performance, volatility, and regime
    """
    kpi = []

    for ret, v, reg in zip(asset_returns, vix, regime):
        if pd.isna(ret) or pd.isna(v):
            kpi.append(0.0)
            continue

        # Simple heuristic: positive returns -> positive KPI, high VIX -> negative KPI
        base_kpi = ret * 2  # Scale returns
        vix_adjustment = (20 - v) / 100  # Lower VIX is better

        if reg == 'risk_on':
            kpi_val = base_kpi + vix_adjustment + 0.05
        elif reg == 'risk_off':
            kpi_val = base_kpi + vix_adjustment - 0.1
        else:
            kpi_val = base_kpi + vix_adjustment

        # Clip to reasonable range
        kpi_val = np.clip(kpi_val, -0.5, 0.5)
        kpi.append(kpi_val)

    return pd.Series(kpi)


def safe_get_value(df, date, column='Close', default=np.nan):
    """Safely get value from DataFrame, handling missing dates and data types"""
    try:
        if date in df.index:
            val = df[column][date]
            # Convert to float
            return float(val) if not pd.isna(val) else default
        return default
    except (KeyError, ValueError, TypeError):
        return default


def generate_training_data(start_date='2014-01-01', end_date='2015-12-31'):
    """Generate complete training dataset for specified date range"""

    print(f"\nGenerating training data from {start_date} to {end_date}")
    print("=" * 60)

    # Step 1: Fetch all asset price data
    print("\n[1/5] Fetching asset price data...")
    asset_data = {}
    for asset_name, ticker in TICKERS.items():
        data = fetch_historical_data(ticker, start_date, end_date)
        if not data.empty:
            asset_data[asset_name] = data

    # Step 2: Fetch macro indicators
    print("\n[2/5] Fetching macro indicators...")
    macro_data = {}
    for indicator, ticker in MACRO_TICKERS.items():
        data = fetch_historical_data(ticker, start_date, end_date)
        if not data.empty:
            macro_data[indicator] = data

    # Step 3: Calculate regimes
    print("\n[3/5] Calculating market regimes...")
    if 'VIX' in macro_data:
        regime_series = calculate_regime(macro_data['VIX'])
    else:
        print("  WARNING: No VIX data, defaulting to neutral regime")
        # Create neutral regime for all dates
        all_dates = pd.date_range(start_date, end_date, freq='D')
        regime_series = pd.Series(['neutral'] * len(all_dates), index=all_dates)

    # Step 4: Build dataset
    print("\n[4/5] Building dataset structure...")
    all_rows = []

    # Get common date range across all assets
    all_dates = None
    for asset_name, data in asset_data.items():
        if all_dates is None:
            all_dates = data.index
        else:
            all_dates = all_dates.intersection(data.index)

    if all_dates is None or len(all_dates) == 0:
        print("ERROR: No common dates found across assets")
        return pd.DataFrame()

    print(f"  Processing {len(all_dates)} dates...")

    # Process weekly and monthly horizons
    for horizon in ['W', 'M']:
        print(f"  Processing {horizon} horizon...")

        for asset_name, asset_prices in asset_data.items():
            returns = calculate_returns(asset_prices, horizon)

            for date in all_dates[::7 if horizon == 'W' else 30]:  # Sample weekly or monthly
                if date not in returns.index:
                    continue

                target_ret = returns[date]
                if pd.isna(target_ret):
                    continue

                # Calculate period end date
                if horizon == 'W':
                    period_end = date + timedelta(days=7)
                else:
                    period_end = date + timedelta(days=30)

                # Get macro values for this date - use safe_get_value
                vix_val = safe_get_value(macro_data.get('VIX', pd.DataFrame()), date, default=18.0)
                vix3m_val = safe_get_value(macro_data.get('VIX3M', pd.DataFrame()), date, default=19.0)
                tnx_val = safe_get_value(macro_data.get('TNX', pd.DataFrame()), date, default=2.5)
                tyx_val = safe_get_value(macro_data.get('TYX', pd.DataFrame()), date, default=3.0)
                fvx_val = safe_get_value(macro_data.get('FVX', pd.DataFrame()), date, default=2.0)
                dxy_val = safe_get_value(macro_data.get('DXY', pd.DataFrame()), date, default=95.0)

                # Get regime
                regime = regime_series[date] if date in regime_series.index else 'neutral'

                # Calculate changes (use previous date approximation)
                vix_chg1 = 0.0
                vix_chg5 = 0.0
                tnx_chg1 = 0.0
                tnx_chg5 = 0.0
                dxy_chg1 = 0.0
                dxy_chg5 = 0.0

                if 'VIX' in macro_data and not macro_data['VIX'].empty:
                    prev_dates = macro_data['VIX'].index[macro_data['VIX'].index < date]
                    if len(prev_dates) >= 1:
                        prev_vix = safe_get_value(macro_data['VIX'], prev_dates[-1])
                        if not np.isnan(prev_vix) and prev_vix > 0:
                            vix_chg1 = (vix_val - prev_vix) / prev_vix
                    if len(prev_dates) >= 5:
                        prev_vix_5 = safe_get_value(macro_data['VIX'], prev_dates[-5])
                        if not np.isnan(prev_vix_5) and prev_vix_5 > 0:
                            vix_chg5 = (vix_val - prev_vix_5) / prev_vix_5

                # Similar for TNX and DXY
                if 'TNX' in macro_data and not macro_data['TNX'].empty:
                    prev_dates_tnx = macro_data['TNX'].index[macro_data['TNX'].index < date]
                    if len(prev_dates_tnx) >= 1:
                        prev_tnx = safe_get_value(macro_data['TNX'], prev_dates_tnx[-1])
                        if not np.isnan(prev_tnx):
                            tnx_chg1 = tnx_val - prev_tnx
                    if len(prev_dates_tnx) >= 5:
                        prev_tnx_5 = safe_get_value(macro_data['TNX'], prev_dates_tnx[-5])
                        if not np.isnan(prev_tnx_5):
                            tnx_chg5 = tnx_val - prev_tnx_5

                if 'DXY' in macro_data and not macro_data['DXY'].empty:
                    prev_dates_dxy = macro_data['DXY'].index[macro_data['DXY'].index < date]
                    if len(prev_dates_dxy) >= 1:
                        prev_dxy = safe_get_value(macro_data['DXY'], prev_dates_dxy[-1])
                        if not np.isnan(prev_dxy) and prev_dxy > 0:
                            dxy_chg1 = (dxy_val - prev_dxy) / prev_dxy
                    if len(prev_dates_dxy) >= 5:
                        prev_dxy_5 = safe_get_value(macro_data['DXY'], prev_dates_dxy[-5])
                        if not np.isnan(prev_dxy_5) and prev_dxy_5 > 0:
                            dxy_chg5 = (dxy_val - prev_dxy_5) / prev_dxy_5

                # Calculate derived metrics
                vix_ts_ratio = vix3m_val / vix_val if vix_val > 0 else 1.0
                yc_slope = tyx_val - tnx_val

                # Generate KPI composite
                kpi_composite = calculate_kpi_composite(
                    [target_ret], [vix_val], [regime]
                )[0]

                # Create row
                row = {
                    'date_decision': date.strftime('%d-%m-%Y'),
                    'date_period_end': period_end.strftime('%d-%m-%Y'),
                    'horizon': horizon,
                    'asset': asset_name,
                    'target_fwd_ret': float(target_ret),
                    'regime': regime,
                    'kpi_composite': float(kpi_composite),
                    'VIX3M': float(vix3m_val),
                    'VIX': float(vix_val),
                    'VIX_chg1': float(vix_chg1),
                    'vix_ts_ratio': float(vix_ts_ratio),
                    'TNX_chg1': float(tnx_chg1),
                    'DXY_chg1': float(dxy_chg1),
                    'TYX': float(tyx_val),
                    'FVX': float(fvx_val),
                    'TNX': float(tnx_val),
                    'DXY': float(dxy_val),
                    'yc_slope': float(yc_slope),
                    'VIX_chg5': float(vix_chg5),
                    'DXY_chg5': float(dxy_chg5),
                    'TNX_chg5': float(tnx_chg5)
                }

                all_rows.append(row)

    # Create DataFrame
    print("\n[5/5] Creating DataFrame...")
    df_new = pd.DataFrame(all_rows)

    if df_new.empty:
        print("ERROR: No data generated")
        return df_new

    # Sort by date and asset
    df_new = df_new.sort_values(['date_decision', 'asset']).reset_index(drop=True)

    print(f"\nGenerated {len(df_new)} rows")
    print(f"Date range: {df_new['date_decision'].min()} to {df_new['date_decision'].max()}")
    print(f"Assets: {df_new['asset'].unique()}")
    print(f"Horizons: {df_new['horizon'].unique()}")

    return df_new


def merge_with_existing(new_data_path, existing_path='training_data_2025.csv',
                        output_path='training_data_extended.csv'):
    """Merge new historical data with existing dataset"""

    print(f"\nMerging datasets...")
    print("=" * 60)

    # Load both datasets
    df_existing = pd.read_csv(existing_path)
    df_new = pd.read_csv(new_data_path)

    print(
        f"Existing data: {len(df_existing)} rows ({df_existing['date_decision'].min()} to {df_existing['date_decision'].max()})")
    print(f"New data: {len(df_new)} rows ({df_new['date_decision'].min()} to {df_new['date_decision'].max()})")

    # Combine
    df_combined = pd.concat([df_new, df_existing], ignore_index=True)

    # Remove duplicates (keep existing data if conflict)
    df_combined = df_combined.drop_duplicates(subset=['date_decision', 'asset', 'horizon'], keep='last')

    # Sort by date
    df_combined['date_sort'] = pd.to_datetime(df_combined['date_decision'], format='%d-%m-%Y')
    df_combined = df_combined.sort_values(['date_sort', 'asset', 'horizon']).reset_index(drop=True)
    df_combined = df_combined.drop('date_sort', axis=1)

    # Save
    df_combined.to_csv(output_path, index=False)

    print(f"\nMerged dataset saved: {output_path}")
    print(f"Total rows: {len(df_combined)}")
    print(f"Date range: {df_combined['date_decision'].min()} to {df_combined['date_decision'].max()}")
    print(f"Years covered: {sorted(df_combined['date_decision'].str[:4].unique())}")


def main():
    """Main execution"""

    print("\n" + "=" * 60)
    print("TRAINING DATA EXTENSION SCRIPT")
    print("Extending dataset back to 2014-2015")
    print("=" * 60)

    # Generate 2014 data
    print("\n\nGENERATING 2014 DATA")
    print("=" * 60)
    df_2014 = generate_training_data('2014-01-01', '2014-12-31')
    if not df_2014.empty:
        df_2014.to_csv('training_data_2014.csv', index=False)
        print(f"\nSaved: training_data_2014.csv ({len(df_2014)} rows)")

    # Generate 2015 data
    print("\n\nGENERATING 2015 DATA")
    print("=" * 60)
    df_2015 = generate_training_data('2015-01-01', '2015-12-31')
    if not df_2015.empty:
        df_2015.to_csv('training_data_2015.csv', index=False)
        print(f"\nSaved: training_data_2015.csv ({len(df_2015)} rows)")

    # Merge with existing data
    if not df_2014.empty and not df_2015.empty:
        print("\n\nMERGING ALL DATA")
        print("=" * 60)

        # Combine 2014 + 2015 first
        df_new_combined = pd.concat([df_2014, df_2015], ignore_index=True)
        df_new_combined.to_csv('training_data_2014_2015.csv', index=False)

        # Merge with existing
        merge_with_existing(
            'training_data_2014_2015.csv',
            'training_data_2025.csv',
            'training_data_extended.csv'
        )

    print("\n\n" + "=" * 60)
    print("EXTENSION COMPLETE!")
    print("=" * 60)
    print("\nGenerated files:")
    print("  - training_data_2014.csv")
    print("  - training_data_2015.csv")
    print("  - training_data_2014_2015.csv")
    print("  - training_data_extended.csv (FINAL - 2014-2024)")
    print("\nUse 'training_data_extended.csv' for your model training.")


if __name__ == "__main__":
    main()
