# portfolio_simulator.py
# Portfolio simulation engine that integrates with PortfolioOptimizer API

import requests
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging
import time
import json

logger = logging.getLogger(__name__)


class PortfolioSimulator:
    """
    Simulates portfolio performance using the existing PortfolioOptimizer API
    Handles historical data fetching and performance calculation
    """

    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        self.current_portfolio = {"Gold": 25.0, "Equities": 25.0, "REITs": 25.0, "Bitcoin": 25.0}
        self.performance_history = []

        # Asset mapping for data fetching
        self.asset_tickers = {
            'Equities': '^NSEI',  # Nifty 50
            'Gold': 'GC=F',  # Gold Futures
            'REITs': 'VNQ',  # Vanguard Real Estate ETF
            'Bitcoin': 'BTC-USD'  # Bitcoin
        }

        logger.info("Portfolio Simulator initialized")

    def _default_config(self) -> Dict:
        return {
            'optimizer_api_url': 'https://portfoliooptimizer-production.up.railway.app',
            'risk_profile': 'Sharpe',  # Default to balanced
            'transaction_cost_bps': 15,  # 15 basis points
            'min_trade_threshold': 2.0,  # 2% minimum trade size
            'max_position_size': 40.0,  # 40% maximum allocation
            'timeout_seconds': 30,
            'retry_attempts': 3
        }

    async def simulate_month(self,
                             sentiment_scores: Dict[str, float],
                             rebalance_date: str,
                             risk_profile: str = None) -> Tuple[Dict, Dict, float]:
        """
        Simulate one month of portfolio performance

        Args:
            sentiment_scores: Dict with asset sentiment scores
            rebalance_date: Date to rebalance portfolio (YYYY-MM-DD)
            risk_profile: 'Conservative', 'Balanced', or 'Aggressive'

        Returns:
            Tuple of (monthly_returns, new_allocation, total_return)
        """

        logger.info(f"📊 Simulating portfolio for {rebalance_date}")
        logger.info(f"Sentiment scores: {sentiment_scores}")

        try:
            # 1. Get optimal allocation using API (with heuristic sentiments)
            optimal_allocation = await self._get_optimal_allocation(
                sentiment_scores,
                rebalance_date,
                risk_profile or self.config['risk_profile']
            )

            # 2. Calculate transaction costs and apply constraints
            final_allocation = self._apply_portfolio_constraints(optimal_allocation)

            # 3. Calculate monthly returns
            monthly_returns = await self._calculate_monthly_returns(
                final_allocation,
                rebalance_date
            )

            # 4. Update current portfolio
            self.current_portfolio = final_allocation.copy()

            # 5. Calculate total portfolio return
            total_return = sum(monthly_returns[asset] * (weight / 100.0)
                               for asset, weight in final_allocation.items()
                               if asset in monthly_returns)

            logger.info(f"✅ Month simulation complete. Total return: {total_return:.3f}")

            return monthly_returns, final_allocation, total_return

        except Exception as e:
            logger.error(f"Portfolio simulation failed for {rebalance_date}: {e}")
            # Return neutral results
            neutral_returns = {asset: 0.0 for asset in self.asset_tickers.keys()}
            return neutral_returns, self.current_portfolio.copy(), 0.0

    async def _get_optimal_allocation(self,
                                      sentiment_scores: Dict[str, float],
                                      date: str,
                                      risk_profile: str) -> Dict[str, float]:
        """
        Get optimal portfolio allocation using the existing PortfolioOptimizer API
        """

        # Convert sentiment scores to heuristic format expected by API
        heuristic_sentiments = self._convert_sentiments_for_api(sentiment_scores)

        payload = {
            "risk_profile": risk_profile,
            "current_weights": self.current_portfolio,
            "disabled_assets": [],  # Enable all assets
            "export_csv": False
        }

        try:
            session = requests.Session()
            session.headers.update({
                'Content-Type': 'application/json',
                'Accept': 'application/json'
            })

            url = f"{self.config['optimizer_api_url']}/get_portfolio"
            logger.debug(f"Calling optimizer API: {url}")
            logger.debug(f"Payload: {payload}")

            response = session.post(url, json=payload, timeout=self.config['timeout_seconds'])
            response.raise_for_status()

            result = response.json()

            # Extract proposed allocation
            if 'proposal' in result and 'proposed' in result['proposal']:
                allocation = result['proposal']['proposed']
                logger.info(f"API returned allocation: {allocation}")
                return allocation
            else:
                logger.warning("API response missing allocation, using equal weights")
                return {"Gold": 25.0, "Equities": 25.0, "REITs": 25.0, "Bitcoin": 25.0}

        except Exception as e:
            logger.error(f"Portfolio optimization API call failed: {e}")
            # Fallback to sentiment-based allocation
            return self._create_sentiment_based_allocation(sentiment_scores)

    def _convert_sentiments_for_api(self, sentiment_scores: Dict[str, float]) -> Dict[str, float]:
        """
        Convert our sentiment format to what the API expects
        The API uses heuristic momentum-based sentiments internally
        """

        # Map our asset names to API asset names
        api_mapping = {
            'NIFTY50': 'Equities',
            'GOLD': 'Gold',
            'BITCOIN': 'Bitcoin',
            'REIT': 'REITs'
        }

        api_sentiments = {}
        for our_name, api_name in api_mapping.items():
            api_sentiments[api_name] = sentiment_scores.get(our_name, 0.0)

        return api_sentiments

    def _create_sentiment_based_allocation(self, sentiment_scores: Dict[str, float]) -> Dict[str, float]:
        """
        Create simple sentiment-based allocation as fallback
        """
        logger.info("Using sentiment-based allocation fallback")

        # Convert sentiment scores to weights
        api_sentiments = self._convert_sentiments_for_api(sentiment_scores)

        # Base equal weight allocation
        base_weights = {asset: 25.0 for asset in api_sentiments.keys()}

        # Adjust based on sentiment (±10% max adjustment)
        for asset, sentiment in api_sentiments.items():
            adjustment = sentiment * 10.0  # Max ±10%
            base_weights[asset] += adjustment

        # Normalize to 100%
        total_weight = sum(base_weights.values())
        if total_weight > 0:
            normalized_weights = {asset: (weight / total_weight * 100.0)
                                  for asset, weight in base_weights.items()}
        else:
            normalized_weights = {asset: 25.0 for asset in api_sentiments.keys()}

        # Apply position limits
        for asset in normalized_weights:
            normalized_weights[asset] = max(5.0, min(40.0, normalized_weights[asset]))

        # Final normalization
        total_weight = sum(normalized_weights.values())
        final_weights = {asset: (weight / total_weight * 100.0)
                         for asset, weight in normalized_weights.items()}

        logger.info(f"Sentiment-based allocation: {final_weights}")
        return final_weights

    def _apply_portfolio_constraints(self, allocation: Dict[str, float]) -> Dict[str, float]:
        """
        Apply practical portfolio constraints and transaction cost considerations
        """
        constrained = allocation.copy()

        # Apply maximum position size constraints
        for asset in constrained:
            constrained[asset] = min(constrained[asset], self.config['max_position_size'])

        # Apply minimum trade threshold
        for asset in constrained:
            current_weight = self.current_portfolio.get(asset, 0.0)
            trade_size = abs(constrained[asset] - current_weight)

            # If trade is too small, don't trade
            if trade_size < self.config['min_trade_threshold']:
                constrained[asset] = current_weight

        # Renormalize to 100%
        total_weight = sum(constrained.values())
        if total_weight > 0:
            constrained = {asset: (weight / total_weight * 100.0)
                           for asset, weight in constrained.items()}

        return constrained

    async def _calculate_monthly_returns(self,
                                         allocation: Dict[str, float],
                                         rebalance_date: str) -> Dict[str, float]:
        """
        Calculate actual monthly returns for each asset from rebalance date
        """

        start_date = pd.to_datetime(rebalance_date)
        end_date = start_date + pd.DateOffset(months=1)

        # Don't go beyond present date
        if end_date > pd.Timestamp.now():
            end_date = pd.Timestamp.now()

        returns = {}

        for asset, weight in allocation.items():
            if weight <= 0:
                returns[asset] = 0.0
                continue

            try:
                ticker = self.asset_tickers[asset]

                # Fetch price data
                asset_data = yf.download(ticker,
                                         start=start_date.strftime('%Y-%m-%d'),
                                         end=end_date.strftime('%Y-%m-%d'),
                                         progress=False)

                if asset_data.empty or len(asset_data) < 2:
                    logger.warning(f"Insufficient data for {asset}, using 0% return")
                    returns[asset] = 0.0
                    continue

                # Calculate return
                if 'Adj Close' in asset_data.columns:
                    start_price = asset_data['Adj Close'].iloc[0]
                    end_price = asset_data['Adj Close'].iloc[-1]
                else:
                    start_price = asset_data['Close'].iloc[0]
                    end_price = asset_data['Close'].iloc[-1]

                monthly_return = (end_price - start_price) / start_price

                # Apply transaction costs (only on trades)
                current_weight = self.current_portfolio.get(asset, 0.0)
                trade_amount = abs(weight - current_weight) / 100.0
                transaction_cost = trade_amount * (self.config['transaction_cost_bps'] / 10000.0)

                net_return = monthly_return - transaction_cost
                returns[asset] = float(net_return)

                logger.debug(f"{asset}: {monthly_return:.4f} (net: {net_return:.4f})")

            except Exception as e:
                logger.error(f"Failed to calculate return for {asset}: {e}")
                returns[asset] = 0.0

        return returns

    def get_performance_summary(self) -> Dict:
        """Get summary of portfolio performance"""
        if not self.performance_history:
            return {}

        returns = [p['total_return'] for p in self.performance_history]

        total_return = np.prod([1 + r for r in returns]) - 1
        annualized_return = (1 + total_return) ** (12 / len(returns)) - 1
        volatility = np.std(returns) * np.sqrt(12)
        sharpe_ratio = annualized_return / volatility if volatility > 0 else 0
        max_drawdown = self._calculate_max_drawdown(returns)

        return {
            'total_return': float(total_return),
            'annualized_return': float(annualized_return),
            'volatility': float(volatility),
            'sharpe_ratio': float(sharpe_ratio),
            'max_drawdown': float(max_drawdown),
            'months_analyzed': len(returns),
            'win_rate': float(sum(1 for r in returns if r > 0) / len(returns))
        }

    def _calculate_max_drawdown(self, returns: List[float]) -> float:
        """Calculate maximum drawdown from return series"""
        cumulative = np.cumprod([1 + r for r in returns])
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        return float(np.min(drawdown))

    def add_performance_record(self,
                               date: str,
                               returns: Dict[str, float],
                               allocation: Dict[str, float],
                               total_return: float,
                               sentiment_scores: Dict[str, float] = None):
        """Add performance record to history"""
        record = {
            'date': date,
            'returns_by_asset': returns,
            'allocation': allocation,
            'total_return': total_return,
            'sentiment_scores': sentiment_scores or {}
        }

        self.performance_history.append(record)
        logger.debug(f"Added performance record for {date}")


# Utility functions for backtesting
def generate_rebalance_dates(start_date: str, end_date: str) -> List[str]:
    """Generate monthly rebalance dates"""
    dates = []
    current = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)

    while current <= end:
        # Use last trading day of month
        month_end = current + pd.offsets.MonthEnd(0)
        # Adjust for weekends
        while month_end.weekday() > 4:  # Saturday = 5, Sunday = 6
            month_end -= pd.Timedelta(days=1)

        dates.append(month_end.strftime('%Y-%m-%d'))
        current += pd.offsets.MonthEnd(1)

    return dates


# Example usage
async def test_portfolio_simulator():
    """Test the portfolio simulator"""
    simulator = PortfolioSimulator()

    test_sentiments = {
        "NIFTY50": 0.25,
        "GOLD": -0.10,
        "BITCOIN": 0.45,
        "REIT": 0.05
    }

    test_date = "2023-01-31"

    print(f"🧪 Testing Portfolio Simulator for {test_date}")
    print(f"Test sentiments: {test_sentiments}")

    try:
        returns, allocation, total_return = await simulator.simulate_month(
            test_sentiments, test_date
        )

        print(f"\n✅ Results:")
        print(f"Allocation: {allocation}")
        print(f"Returns: {returns}")
        print(f"Total Return: {total_return:.3f}")

    except Exception as e:
        print(f"❌ Test failed: {e}")


if __name__ == "__main__":
    import asyncio

    asyncio.run(test_portfolio_simulator())