# generate_daily_training_data.py
"""
Generate daily training data from 2014-09-17 to 2025-10-10
This creates a much denser dataset compared to weekly/monthly sampling
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

# Asset ticker mapping
TICKERS = {
    'Equities': '^NSEI',
    'Gold': 'GLD',
    'REITs': 'VNQ',
    'Bitcoin': 'BTC-USD'
}

# Macro indicator tickers
MACRO_TICKERS = {
    'VIX': '^VIX',
    'VIX3M': '^VIX3M',
    'TNX': '^TNX',
    'TYX': '^TYX',
    'FVX': '^FVX',
    'DXY': 'DX-Y.NYB'
}


def fetch_historical_data(ticker, start_date, end_date):
    """Fetch historical price data from yfinance"""
    print(f"  Fetching {ticker}...")
    try:
        data = yf.download(ticker, start=start_date, end=end_date, progress=False)
        if data.empty:
            print(f"    WARNING: No data for {ticker}")
            return pd.DataFrame()

        # Handle multi-index columns
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.droplevel(1)

        # Forward fill missing values (for weekends/holidays)
        data = data.ffill()

        return data
    except Exception as e:
        print(f"    ERROR: {str(e)}")
        return pd.DataFrame()


def calculate_forward_returns(prices, horizons=[1, 5, 10, 21]):
    """
    Calculate multiple forward return horizons
    1 = 1-day, 5 = 1-week, 10 = 2-week, 21 = 1-month
    """
    returns_dict = {}
    for h in horizons:
        returns_dict[f'fwd_{h}d'] = prices['Close'].pct_change(h).shift(-h)
    return returns_dict


def calculate_regime(vix_data):
    """Calculate market regime based on VIX"""
    vix = vix_data['Close']

    regime = []
    for v in vix:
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
    """Generate synthetic KPI composite scores"""
    kpi = []

    for ret, v, reg in zip(asset_returns, vix, regime):
        if pd.isna(ret) or pd.isna(v):
            kpi.append(0.0)
            continue

        base_kpi = ret * 2
        vix_adjustment = (20 - v) / 100

        if reg == 'risk_on':
            kpi_val = base_kpi + vix_adjustment + 0.05
        elif reg == 'risk_off':
            kpi_val = base_kpi + vix_adjustment - 0.1
        else:
            kpi_val = base_kpi + vix_adjustment

        kpi_val = np.clip(kpi_val, -0.5, 0.5)
        kpi.append(kpi_val)

    return pd.Series(kpi)


def safe_get_value(df, date, column='Close', default=np.nan):
    """Safely get value from DataFrame"""
    try:
        if date in df.index:
            val = df[column][date]
            return float(val) if not pd.isna(val) else default
        return default
    except (KeyError, ValueError, TypeError):
        return default


def calculate_technical_indicators(prices, window_short=5, window_long=20):
    """Calculate technical indicators"""
    close = prices['Close']

    # Simple moving averages
    sma_short = close.rolling(window_short).mean()
    sma_long = close.rolling(window_long).mean()

    # Momentum
    momentum = close.pct_change(5)

    # Volatility (rolling std)
    volatility = close.pct_change().rolling(window_short).std()

    return {
        'sma_short': sma_short,
        'sma_long': sma_long,
        'momentum': momentum,
        'volatility': volatility
    }


def generate_daily_training_data(start_date='2014-09-17', end_date='2025-10-10'):
    """Generate complete daily training dataset"""

    print(f"\nGenerating DAILY training data")
    print(f"Period: {start_date} to {end_date}")
    print("=" * 70)

    # Fetch asset data
    print("\n[1/4] Fetching asset price data...")
    asset_data = {}
    for asset_name, ticker in TICKERS.items():
        data = fetch_historical_data(ticker, start_date, end_date)
        if not data.empty:
            asset_data[asset_name] = data
            print(f"    {asset_name}: {len(data)} days")

    # Fetch macro indicators
    print("\n[2/4] Fetching macro indicators...")
    macro_data = {}
    for indicator, ticker in MACRO_TICKERS.items():
        data = fetch_historical_data(ticker, start_date, end_date)
        if not data.empty:
            macro_data[indicator] = data
            print(f"    {indicator}: {len(data)} days")

    # Calculate regimes
    print("\n[3/4] Calculating market regimes...")
    if 'VIX' in macro_data:
        regime_series = calculate_regime(macro_data['VIX'])
    else:
        print("  WARNING: No VIX data, defaulting to neutral")
        all_dates = pd.date_range(start_date, end_date, freq='D')
        regime_series = pd.Series(['neutral'] * len(all_dates), index=all_dates)

    # Build dataset
    print("\n[4/4] Building daily dataset...")
    all_rows = []

    # Get common trading dates
    all_dates = None
    for asset_name, data in asset_data.items():
        if all_dates is None:
            all_dates = data.index
        else:
            all_dates = all_dates.intersection(data.index)

    if all_dates is None or len(all_dates) == 0:
        print("ERROR: No common dates found")
        return pd.DataFrame()

    print(f"  Processing {len(all_dates)} trading days...")

    # Process each asset
    for asset_name, asset_prices in asset_data.items():
        print(f"  Processing {asset_name}...")

        # Calculate forward returns for multiple horizons
        forward_returns = calculate_forward_returns(asset_prices, horizons=[1, 5, 10, 21])

        # Calculate technical indicators
        tech_indicators = calculate_technical_indicators(asset_prices)

        # Process each date
        for date_idx, date in enumerate(all_dates):
            # Skip if not enough history (need at least 21 days)
            if date_idx < 21:
                continue

            # Get forward returns
            fwd_1d = safe_get_value(pd.DataFrame({'Close': forward_returns['fwd_1d']}), date)
            fwd_5d = safe_get_value(pd.DataFrame({'Close': forward_returns['fwd_5d']}), date)
            fwd_10d = safe_get_value(pd.DataFrame({'Close': forward_returns['fwd_10d']}), date)
            fwd_21d = safe_get_value(pd.DataFrame({'Close': forward_returns['fwd_21d']}), date)

            # Skip if no valid forward returns
            if pd.isna(fwd_1d) and pd.isna(fwd_5d):
                continue

            # Get macro indicators
            vix_val = safe_get_value(macro_data.get('VIX', pd.DataFrame()), date, default=18.0)
            vix3m_val = safe_get_value(macro_data.get('VIX3M', pd.DataFrame()), date, default=19.0)
            tnx_val = safe_get_value(macro_data.get('TNX', pd.DataFrame()), date, default=2.5)
            tyx_val = safe_get_value(macro_data.get('TYX', pd.DataFrame()), date, default=3.0)
            fvx_val = safe_get_value(macro_data.get('FVX', pd.DataFrame()), date, default=2.0)
            dxy_val = safe_get_value(macro_data.get('DXY', pd.DataFrame()), date, default=95.0)

            # Get regime
            regime = regime_series[date] if date in regime_series.index else 'neutral'

            # Calculate changes (1-day and 5-day)
            vix_chg1 = 0.0
            vix_chg5 = 0.0
            tnx_chg1 = 0.0
            tnx_chg5 = 0.0
            dxy_chg1 = 0.0
            dxy_chg5 = 0.0

            if date_idx >= 1 and 'VIX' in macro_data:
                prev_date = all_dates[date_idx - 1]
                prev_vix = safe_get_value(macro_data['VIX'], prev_date)
                if not np.isnan(prev_vix) and prev_vix > 0:
                    vix_chg1 = (vix_val - prev_vix) / prev_vix

            if date_idx >= 5 and 'VIX' in macro_data:
                prev_date_5 = all_dates[date_idx - 5]
                prev_vix_5 = safe_get_value(macro_data['VIX'], prev_date_5)
                if not np.isnan(prev_vix_5) and prev_vix_5 > 0:
                    vix_chg5 = (vix_val - prev_vix_5) / prev_vix_5

            if date_idx >= 1 and 'TNX' in macro_data:
                prev_date = all_dates[date_idx - 1]
                prev_tnx = safe_get_value(macro_data['TNX'], prev_date)
                if not np.isnan(prev_tnx):
                    tnx_chg1 = tnx_val - prev_tnx

            if date_idx >= 5 and 'TNX' in macro_data:
                prev_date_5 = all_dates[date_idx - 5]
                prev_tnx_5 = safe_get_value(macro_data['TNX'], prev_date_5)
                if not np.isnan(prev_tnx_5):
                    tnx_chg5 = tnx_val - prev_tnx_5

            if date_idx >= 1 and 'DXY' in macro_data:
                prev_date = all_dates[date_idx - 1]
                prev_dxy = safe_get_value(macro_data['DXY'], prev_date)
                if not np.isnan(prev_dxy) and prev_dxy > 0:
                    dxy_chg1 = (dxy_val - prev_dxy) / prev_dxy

            if date_idx >= 5 and 'DXY' in macro_data:
                prev_date_5 = all_dates[date_idx - 5]
                prev_dxy_5 = safe_get_value(macro_data['DXY'], prev_date_5)
                if not np.isnan(prev_dxy_5) and prev_dxy_5 > 0:
                    dxy_chg5 = (dxy_val - prev_dxy_5) / prev_dxy_5

            # Derived metrics
            vix_ts_ratio = vix3m_val / vix_val if vix_val > 0 else 1.0
            yc_slope = tyx_val - tnx_val

            # KPI composite (use 1-day return for daily KPI)
            kpi_composite = calculate_kpi_composite([fwd_1d], [vix_val], [regime])[0]

            # Get technical indicators
            sma_short = safe_get_value(pd.DataFrame({'Close': tech_indicators['sma_short']}), date, default=0.0)
            sma_long = safe_get_value(pd.DataFrame({'Close': tech_indicators['sma_long']}), date, default=0.0)
            momentum = safe_get_value(pd.DataFrame({'Close': tech_indicators['momentum']}), date, default=0.0)
            volatility = safe_get_value(pd.DataFrame({'Close': tech_indicators['volatility']}), date, default=0.0)

            # Create rows for each horizon
            for horizon, fwd_ret in [('1d', fwd_1d), ('5d', fwd_5d), ('10d', fwd_10d), ('21d', fwd_21d)]:
                if pd.isna(fwd_ret):
                    continue

                # Calculate period end
                days_ahead = int(horizon.replace('d', ''))
                period_end = date + timedelta(days=days_ahead)

                row = {
                    'date_decision': date.strftime('%Y-%m-%d'),
                    'date_period_end': period_end.strftime('%Y-%m-%d'),
                    'horizon': horizon,
                    'asset': asset_name,
                    'target_fwd_ret': float(fwd_ret),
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
                    'TNX_chg5': float(tnx_chg5),
                    'sma_short': float(sma_short),
                    'sma_long': float(sma_long),
                    'momentum': float(momentum),
                    'volatility': float(volatility)
                }

                all_rows.append(row)

    # Create DataFrame
    print("\n  Creating DataFrame...")
    df = pd.DataFrame(all_rows)

    if df.empty:
        print("ERROR: No data generated")
        return df

    # Sort by date and asset
    df = df.sort_values(['date_decision', 'asset', 'horizon']).reset_index(drop=True)

    print(f"\n{'=' * 70}")
    print(f"DAILY DATASET COMPLETE")
    print(f"{'=' * 70}")
    print(f"Total rows: {len(df):,}")
    print(f"Date range: {df['date_decision'].min()} to {df['date_decision'].max()}")
    print(f"Assets: {df['asset'].unique()}")
    print(f"Horizons: {df['horizon'].unique()}")
    print(f"\nRows per asset:")
    for asset in df['asset'].unique():
        count = len(df[df['asset'] == asset])
        print(f"  {asset}: {count:,}")

    return df


def main():
    """Main execution"""

    print("\n" + "=" * 70)
    print("DAILY TRAINING DATA GENERATOR")
    print("Period: 2014-09-17 to 2025-10-10")
    print("=" * 70)

    # Generate daily data
    df_daily = generate_daily_training_data('2014-09-17', '2025-10-10')

    if not df_daily.empty:
        output_file = 'training_data_daily.csv'
        df_daily.to_csv(output_file, index=False)

        print(f"\n{'=' * 70}")
        print(f"SUCCESS!")
        print(f"{'=' * 70}")
        print(f"Saved: {output_file}")
        print(f"Total samples: {len(df_daily):,}")
        print(f"\nExpected improvement over weekly/monthly:")
        print(f"  - Weekly data: ~628 samples/asset")
        print(f"  - Daily data: ~{len(df_daily) // 4:,} samples/asset")
        print(f"  - Improvement: ~{(len(df_daily) // 4) // 628}x more training data!")
        print(f"\nUse '{output_file}' for TTM/N-BEATS training.")
    else:
        print("\nERROR: Failed to generate data")


if __name__ == "__main__":
    main()
