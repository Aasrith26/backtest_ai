# reit_accumulation_flow_original.py
# HISTORICAL VERSION for backtesting - REIT Accumulation Flow Analysis
# Modified: Added backtest_date parameter for historical analysis

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import asyncio
from typing import Dict, Optional
import warnings

warnings.filterwarnings('ignore')


class REITAccumulationFlowAnalyzer:
    """HISTORICAL VERSION - REIT Accumulation Flow Analysis - 30% weight in REIT composite"""

    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        print("REIT Accumulation Flow Analyzer (HISTORICAL) initialized")

    def _default_config(self) -> Dict:
        return {
            'lookback_days': 90,
            'reit_tickers': ['VNQ', 'SCHH', 'IYR'],
            'flow_weights': {'accumulation_pattern': 0.50, 'institutional_flow': 0.30, 'volume_analysis': 0.20}
        }

    async def fetch_reit_data(self, backtest_date: str = None) -> pd.DataFrame:
        """Fetch REIT data with historical constraint"""
        print(f"🏢 Fetching REIT accumulation data for {backtest_date or 'current'}")

        for ticker in self.config['reit_tickers']:
            try:
                reit_ticker = yf.Ticker(ticker)

                if backtest_date:
                    end_date = pd.to_datetime(backtest_date)
                    start_date = end_date - pd.Timedelta(days=self.config['lookback_days'])
                    hist = reit_ticker.history(start=start_date.strftime('%Y-%m-%d'), end=end_date.strftime('%Y-%m-%d'),
                                               interval="1d")
                else:
                    hist = reit_ticker.history(period=f"{self.config['lookback_days']}d", interval="1d")

                if not hist.empty and len(hist) >= 30:
                    print(f"✅ Fetched {len(hist)} days from {ticker}")
                    return hist
            except Exception as e:
                print(f"❌ {ticker}: {e}")
                continue

        raise ValueError("Unable to fetch REIT data")

    def calculate_accumulation_pattern(self, reit_data: pd.DataFrame) -> Dict:
        """Calculate accumulation/distribution pattern"""

        closes = reit_data['Close']
        highs = reit_data['High']
        lows = reit_data['Low']
        volumes = reit_data['Volume'] if 'Volume' in reit_data.columns else pd.Series([1] * len(closes),
                                                                                      index=closes.index)

        # Accumulation/Distribution Line calculation
        money_flow_multiplier = ((closes - lows) - (highs - closes)) / (highs - lows)
        money_flow_multiplier = money_flow_multiplier.fillna(0)  # Handle division by zero

        money_flow_volume = money_flow_multiplier * volumes
        ad_line = money_flow_volume.cumsum()

        # Recent accumulation trend
        current_ad = ad_line.iloc[-1]
        past_ad = ad_line.iloc[-30] if len(ad_line) >= 30 else ad_line.iloc[0]

        ad_trend = (current_ad - past_ad) / abs(past_ad) if abs(past_ad) > 0 else 0

        # Accumulation sentiment
        if ad_trend > 0.1:
            accumulation_sentiment = 0.5  # Strong accumulation
        elif ad_trend > 0.05:
            accumulation_sentiment = 0.2  # Moderate accumulation
        elif ad_trend < -0.1:
            accumulation_sentiment = -0.4  # Strong distribution
        elif ad_trend < -0.05:
            accumulation_sentiment = -0.2  # Moderate distribution
        else:
            accumulation_sentiment = 0.0  # Neutral

        return {
            'ad_trend': float(ad_trend),
            'accumulation_sentiment': float(accumulation_sentiment),
            'pattern': 'accumulation' if ad_trend > 0.05 else 'distribution' if ad_trend < -0.05 else 'neutral'
        }

    def calculate_institutional_flow_proxy(self, reit_data: pd.DataFrame) -> Dict:
        """Calculate institutional flow proxy from price-volume patterns"""

        if 'Volume' not in reit_data.columns or reit_data['Volume'].sum() == 0:
            return {'institutional_sentiment': 0.0, 'flow_trend': 'no_volume_data'}

        closes = reit_data['Close']
        volumes = reit_data['Volume']

        # Price momentum
        price_momentum = (closes.iloc[-1] - closes.iloc[-21]) / closes.iloc[-21] if len(closes) >= 21 else 0

        # Volume trend
        vol_ma_20 = volumes.rolling(window=20).mean()
        current_vol = volumes.iloc[-1]
        avg_vol = vol_ma_20.iloc[-1] if not vol_ma_20.empty else current_vol
        vol_ratio = current_vol / avg_vol if avg_vol > 0 else 1.0

        # Institutional flow proxy
        # High volume + positive price momentum = institutional buying
        # High volume + negative price momentum = institutional selling

        if vol_ratio > 1.3 and price_momentum > 0.03:
            institutional_sentiment = 0.4  # Institutional buying
        elif vol_ratio > 1.3 and price_momentum < -0.03:
            institutional_sentiment = -0.4  # Institutional selling
        elif vol_ratio > 1.1:
            institutional_sentiment = 0.1 if price_momentum > 0 else -0.1
        else:
            institutional_sentiment = 0.0  # Normal activity

        return {
            'price_momentum_pct': float(price_momentum * 100),
            'volume_ratio': float(vol_ratio),
            'institutional_sentiment': float(institutional_sentiment),
            'flow_trend': 'buying' if institutional_sentiment > 0.1 else 'selling' if institutional_sentiment < -0.1 else 'neutral'
        }

    def calculate_volume_analysis(self, reit_data: pd.DataFrame) -> Dict:
        """Calculate volume-based flow analysis"""

        if 'Volume' not in reit_data.columns or reit_data['Volume'].sum() == 0:
            return {'volume_sentiment': 0.0, 'volume_pattern': 'unavailable'}

        volumes = reit_data['Volume']
        closes = reit_data['Close']

        # Volume moving averages
        vol_ma_10 = volumes.rolling(window=10).mean()
        vol_ma_30 = volumes.rolling(window=30).mean()

        current_vol = volumes.iloc[-1]
        short_vol_avg = vol_ma_10.iloc[-1] if not vol_ma_10.empty else current_vol
        long_vol_avg = vol_ma_30.iloc[-1] if not vol_ma_30.empty else current_vol

        # Volume trend
        vol_trend = (short_vol_avg - long_vol_avg) / long_vol_avg if long_vol_avg > 0 else 0

        # Price context
        price_trend = (closes.iloc[-1] - closes.iloc[-10]) / closes.iloc[-10] if len(closes) >= 10 else 0

        # Volume sentiment
        if vol_trend > 0.2 and price_trend > 0:
            volume_sentiment = 0.3  # Rising volume with rising prices
        elif vol_trend > 0.2 and price_trend < 0:
            volume_sentiment = -0.3  # Rising volume with falling prices
        elif vol_trend < -0.2:
            volume_sentiment = -0.1  # Declining volume
        else:
            volume_sentiment = 0.0  # Normal volume

        return {
            'volume_trend': float(vol_trend),
            'volume_sentiment': float(volume_sentiment),
            'volume_pattern': 'expanding' if vol_trend > 0.15 else 'contracting' if vol_trend < -0.15 else 'stable'
        }

    def calculate_accumulation_flow_composite(self, flow_analyses: Dict) -> Dict:
        """Calculate composite accumulation flow sentiment"""

        weights = self.config['flow_weights']

        accumulation_sentiment = flow_analyses['accumulation']['accumulation_sentiment']
        institutional_sentiment = flow_analyses['institutional']['institutional_sentiment']
        volume_sentiment = flow_analyses['volume']['volume_sentiment']

        composite_score = (
                accumulation_sentiment * weights['accumulation_pattern'] +
                institutional_sentiment * weights['institutional_flow'] +
                volume_sentiment * weights['volume_analysis']
        )

        confidence = 0.7

        return {
            'composite_score': float(np.clip(composite_score, -1.0, 1.0)),
            'confidence': float(confidence),
            'component_scores': {
                'accumulation_pattern': float(accumulation_sentiment),
                'institutional_flow': float(institutional_sentiment),
                'volume_analysis': float(volume_sentiment)
            }
        }

    async def analyze_reit_accumulation_flow(self, backtest_date: str = None) -> Dict:
        """Main REIT accumulation flow analysis"""
        print(f"🏢 Analyzing REIT Accumulation Flow for {backtest_date or 'current'}...")
        start_time = datetime.now()

        try:
            reit_data = await self.fetch_reit_data(backtest_date)

            flow_analyses = {}
            flow_analyses['accumulation'] = self.calculate_accumulation_pattern(reit_data)
            flow_analyses['institutional'] = self.calculate_institutional_flow_proxy(reit_data)
            flow_analyses['volume'] = self.calculate_volume_analysis(reit_data)

            sentiment_analysis = self.calculate_accumulation_flow_composite(flow_analyses)
            execution_time = (datetime.now() - start_time).total_seconds()

            result = {
                'component_sentiment': sentiment_analysis['composite_score'],
                'component_confidence': sentiment_analysis['confidence'],
                'component_weight': 0.30,
                'weighted_contribution': sentiment_analysis['composite_score'] * 0.30,

                'accumulation_flow_analysis': flow_analyses,

                'market_context': {
                    'current_price': float(reit_data['Close'].iloc[-1]),
                    'data_points': len(reit_data),
                    'backtest_date': backtest_date or 'real_time'
                },

                'component_scores': sentiment_analysis['component_scores'],
                'execution_time_seconds': execution_time,
                'kpi_name': 'REIT_Accumulation_Flow',
                'analysis_timestamp': datetime.now().isoformat()
            }

            print(f"✅ REIT Accumulation Flow Analysis completed: {result['component_sentiment']:.3f}")
            return result

        except Exception as e:
            print(f"❌ REIT accumulation flow analysis failed: {e}")
            return {
                'component_sentiment': 0.0,
                'component_confidence': 0.5,
                'component_weight': 0.30 * 0.5,
                'error': str(e),
                'kpi_name': 'REIT_Accumulation_Flow',
                'analysis_timestamp': datetime.now().isoformat()
            }


# Test function
async def test_reit_accumulation_analyzer():
    analyzer = REITAccumulationFlowAnalyzer()
    result = await analyzer.analyze_reit_accumulation_flow("2023-06-30")
    print(f"Test result: {result.get('component_sentiment', 0):.3f}")


if __name__ == "__main__":
    asyncio.run(test_reit_accumulation_analyzer())