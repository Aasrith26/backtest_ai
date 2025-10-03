# reit_yield_spread_original.py
# HISTORICAL VERSION for backtesting - REIT Yield Spread Analysis
# Modified: Added backtest_date parameter for historical analysis

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import asyncio
from typing import Dict, Optional
import warnings

warnings.filterwarnings('ignore')


class REITYieldSpreadAnalyzer:
    """HISTORICAL VERSION - REIT Yield Spread Analysis - 35% weight in REIT composite"""

    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        print("REIT Yield Spread Analyzer (HISTORICAL) initialized")

    def _default_config(self) -> Dict:
        return {
            'lookback_days': 120,
            'reit_tickers': ['VNQ', 'SCHH'],
            'treasury_tickers': ['^TNX', '^IRX'],  # 10Y and 2Y Treasury
            'spread_weights': {'yield_spread': 0.60, 'spread_trend': 0.40}
        }

    async def fetch_yield_data(self, backtest_date: str = None) -> Dict[str, pd.DataFrame]:
        """Fetch REIT and Treasury yield data"""
        print(f"📈 Fetching yield data for {backtest_date or 'current'}")

        yield_data = {}
        all_tickers = self.config['reit_tickers'] + self.config['treasury_tickers']

        if backtest_date:
            end_date = pd.to_datetime(backtest_date)
            start_date = end_date - pd.Timedelta(days=self.config['lookback_days'])

        for ticker in all_tickers:
            try:
                ticker_obj = yf.Ticker(ticker)

                if backtest_date:
                    hist = ticker_obj.history(start=start_date.strftime('%Y-%m-%d'), end=end_date.strftime('%Y-%m-%d'),
                                              interval="1d")
                else:
                    hist = ticker_obj.history(period=f"{self.config['lookback_days']}d", interval="1d")

                if not hist.empty:
                    yield_data[ticker] = hist
                    print(f"✅ Fetched {ticker}: {len(hist)} days")
            except Exception as e:
                print(f"❌ {ticker}: {e}")

        return yield_data

    def estimate_reit_yield(self, reit_data: pd.DataFrame) -> float:
        """Estimate REIT yield from price performance"""
        # Proxy: assume REIT dividend yield around 3-4% + price appreciation
        returns = reit_data['Close'].pct_change().dropna()
        annual_return = returns.mean() * 252

        # Estimate total yield (dividend + appreciation)
        estimated_dividend_yield = 0.035  # ~3.5% assumed dividend yield for REITs
        estimated_total_yield = estimated_dividend_yield + annual_return

        return float(estimated_total_yield)

    def calculate_yield_spread_analysis(self, yield_data: Dict[str, pd.DataFrame]) -> Dict:
        """Calculate yield spread between REITs and Treasuries"""

        # Get REIT data
        reit_ticker = None
        for ticker in self.config['reit_tickers']:
            if ticker in yield_data:
                reit_ticker = ticker
                break

        if not reit_ticker:
            return {'spread_sentiment': 0.0, 'spread_regime': 'no_reit_data'}

        # Get Treasury data
        treasury_ticker = None
        for ticker in self.config['treasury_tickers']:
            if ticker in yield_data:
                treasury_ticker = ticker
                break

        if not treasury_ticker:
            return {'spread_sentiment': 0.0, 'spread_regime': 'no_treasury_data'}

        reit_data = yield_data[reit_ticker]
        treasury_data = yield_data[treasury_ticker]

        # Estimate REIT yield
        estimated_reit_yield = self.estimate_reit_yield(reit_data)

        # Current Treasury yield
        current_treasury_yield = treasury_data['Close'].iloc[-1] / 100  # Convert from percentage

        # Yield spread (REIT yield - Treasury yield)
        yield_spread = estimated_reit_yield - current_treasury_yield

        # Historical context
        treasury_avg = treasury_data['Close'].rolling(window=60).mean().iloc[-1] / 100 if len(
            treasury_data) >= 60 else current_treasury_yield
        historical_spread = estimated_reit_yield - treasury_avg

        # Spread sentiment
        if yield_spread > 0.04:  # >4% spread
            spread_sentiment = 0.6  # Attractive REIT yield premium
        elif yield_spread > 0.02:  # >2% spread
            spread_sentiment = 0.3  # Moderate REIT premium
        elif yield_spread < -0.01:  # REITs yielding less than Treasuries
            spread_sentiment = -0.4  # Unattractive relative yield
        else:
            spread_sentiment = 0.0  # Neutral

        return {
            'estimated_reit_yield_pct': float(estimated_reit_yield * 100),
            'treasury_yield_pct': float(current_treasury_yield * 100),
            'yield_spread_pct': float(yield_spread * 100),
            'spread_sentiment': float(spread_sentiment),
            'spread_regime': 'attractive' if yield_spread > 0.03 else 'moderate' if yield_spread > 0.01 else 'unattractive'
        }

    def calculate_spread_trend(self, yield_data: Dict[str, pd.DataFrame]) -> Dict:
        """Calculate yield spread trend"""

        treasury_ticker = None
        for ticker in self.config['treasury_tickers']:
            if ticker in yield_data:
                treasury_ticker = ticker
                break

        if not treasury_ticker:
            return {'trend_sentiment': 0.0, 'trend_direction': 'unknown'}

        treasury_data = yield_data[treasury_ticker]['Close']

        # Treasury yield trend (falling yields = bullish for REITs)
        current_yield = treasury_data.iloc[-1]
        past_yield = treasury_data.iloc[-30] if len(treasury_data) >= 30 else current_yield

        yield_change = (current_yield - past_yield) / past_yield if past_yield != 0 else 0

        # Trend sentiment (falling rates = bullish REITs)
        if yield_change < -0.1:  # Yields falling significantly
            trend_sentiment = 0.5
            trend_direction = 'falling_yields_bullish'
        elif yield_change < -0.05:  # Yields falling moderately
            trend_sentiment = 0.2
            trend_direction = 'moderately_falling_yields'
        elif yield_change > 0.1:  # Yields rising significantly
            trend_sentiment = -0.4
            trend_direction = 'rising_yields_bearish'
        elif yield_change > 0.05:  # Yields rising moderately
            trend_sentiment = -0.2
            trend_direction = 'moderately_rising_yields'
        else:
            trend_sentiment = 0.0
            trend_direction = 'stable_yields'

        return {
            'yield_change_pct': float(yield_change * 100),
            'trend_sentiment': float(trend_sentiment),
            'trend_direction': trend_direction
        }

    def calculate_yield_spread_composite(self, spread_analyses: Dict) -> Dict:
        """Calculate composite yield spread sentiment"""

        weights = self.config['spread_weights']

        spread_sentiment = spread_analyses['yield_spread']['spread_sentiment']
        trend_sentiment = spread_analyses['spread_trend']['trend_sentiment']

        composite_score = (
                spread_sentiment * weights['yield_spread'] +
                trend_sentiment * weights['spread_trend']
        )

        confidence = 0.7  # Moderate confidence for estimated yields

        return {
            'composite_score': float(np.clip(composite_score, -1.0, 1.0)),
            'confidence': float(confidence),
            'component_scores': {
                'yield_spread': float(spread_sentiment),
                'spread_trend': float(trend_sentiment)
            }
        }

    async def analyze_reit_yield_spread(self, backtest_date: str = None) -> Dict:
        """Main REIT yield spread analysis"""
        print(f"📈 Analyzing REIT Yield Spread for {backtest_date or 'current'}...")
        start_time = datetime.now()

        try:
            yield_data = await self.fetch_yield_data(backtest_date)

            spread_analyses = {}
            spread_analyses['yield_spread'] = self.calculate_yield_spread_analysis(yield_data)
            spread_analyses['spread_trend'] = self.calculate_spread_trend(yield_data)

            sentiment_analysis = self.calculate_yield_spread_composite(spread_analyses)
            execution_time = (datetime.now() - start_time).total_seconds()

            result = {
                'component_sentiment': sentiment_analysis['composite_score'],
                'component_confidence': sentiment_analysis['confidence'],
                'component_weight': 0.35,
                'weighted_contribution': sentiment_analysis['composite_score'] * 0.35,

                'yield_spread_analysis': spread_analyses,

                'market_context': {
                    'data_sources': len(yield_data),
                    'analysis_method': 'estimated_yield_spread',
                    'backtest_date': backtest_date or 'real_time'
                },

                'component_scores': sentiment_analysis['component_scores'],
                'execution_time_seconds': execution_time,
                'kpi_name': 'REIT_Yield_Spread',
                'analysis_timestamp': datetime.now().isoformat()
            }

            print(f"✅ REIT Yield Spread Analysis completed: {result['component_sentiment']:.3f}")
            return result

        except Exception as e:
            print(f"❌ REIT yield spread analysis failed: {e}")
            return {
                'component_sentiment': 0.0,
                'component_confidence': 0.4,
                'component_weight': 0.35 * 0.5,
                'error': str(e),
                'kpi_name': 'REIT_Yield_Spread',
                'analysis_timestamp': datetime.now().isoformat()
            }


# Test function
async def test_reit_yield_analyzer():
    analyzer = REITYieldSpreadAnalyzer()
    result = await analyzer.analyze_reit_yield_spread("2023-06-30")
    print(f"Test result: {result.get('component_sentiment', 0):.3f}")


if __name__ == "__main__":
    asyncio.run(test_reit_yield_analyzer())