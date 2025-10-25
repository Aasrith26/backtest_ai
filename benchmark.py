import yfinance as yf
import pandas as pd
import numpy as np


def calculate_performance(daily_returns):
    """Calculates performance metrics from a series of daily returns."""
    if daily_returns.empty:
        return {
            "Total Return": "N/A",
            "Annualized Return": "N/A",
            "Annualized Volatility": "N/A",
            "Sharpe Ratio": "N/A"
        }
    total_return = (1 + daily_returns).prod() - 1
    ann_return = daily_returns.mean() * 252
    ann_volatility = daily_returns.std() * np.sqrt(252)
    sharpe_ratio = ann_return / ann_volatility if ann_volatility > 0 else 0
    return {
        "Total Return": f"{total_return:.2%}",
        "Annualized Return": f"{ann_return:.2%}",
        "Annualized Volatility": f"{ann_volatility:.2%}",
        "Sharpe Ratio": f"{sharpe_ratio:.2f}"
    }


# Define the period for comparison
start_date = "2023-01-01"
end_date = "2024-01-01"  # Fetch up to Jan 1st of the next year to include the last day of 2023

benchmark_tickers = ["^NSEI", "GLD"]

print("Downloading benchmark data for 2023...")
try:
    data = yf.download(benchmark_tickers, start=start_date, end=end_date, progress=False)['Close']

    if data.empty:
        raise ValueError("No data downloaded. Please check your tickers and internet connection.")

    daily_returns = data.pct_change().dropna()

    # --- Nifty 50 Benchmark ---
    nifty_perf = calculate_performance(daily_returns['^NSEI'])

    # --- 60/40 Benchmark (60% Nifty, 40% Gold) ---
    # Forward-fill returns to handle days where only one market was open
    daily_returns_ffill = daily_returns.fillna(0)
    sixty_forty_returns = 0.60 * daily_returns_ffill['^NSEI'] + 0.40 * daily_returns_ffill['GLD']
    sixty_forty_perf = calculate_performance(sixty_forty_returns)

    print("\n--- Benchmark Performance for 2023 ---")
    print("\nNifty 50 (^NSEI):")
    for key, value in nifty_perf.items():
        print(f"  {key}: {value}")

    print("\n60/40 Portfolio (60% Nifty / 40% Gold):")
    for key, value in sixty_forty_perf.items():
        print(f"  {key}: {value}")

except Exception as e:
    print(f"\nAn error occurred: {e}")
    print(
        "Please ensure 'yfinance' is installed (pip install yfinance) and that you have a stable internet connection.")