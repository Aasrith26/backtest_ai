# reit_technical_momentum_original.py
# HISTORICAL VERSION for backtesting - REIT Technical Momentum Analysis
# Modified: Added backtest_date parameter for historical analysis

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import asyncio
from typing import Dict, Optional
import warnings

warnings.filterwarnings('ignore')


class REITTechnicalMomentumAnalyzer:
    """HISTORICAL VERSION - REIT Technical Momentum Analysis - 35% weight in REIT composite"""

    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        print("REIT Technical Momentum Analyzer (HISTORICAL) initialized")

    def _default_config(self) -> Dict:
        return {
            'lookback_days': 90,
            'reit_tickers': ['VNQ', 'SCHH', 'IYR'],  # REIT ETFs
            'momentum_weights': {'price_momentum': 0.40, 'rsi_analysis': 0.30, 'volume_trend': 0.30}
        }

    async def fetch_reit_data(self, backtest_date: str = None) -> pd.DataFrame:
        """Fetch REIT data with historical constraint"""
        print(f"🏢 Fetching REIT data for {backtest_date or 'current'}")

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

    def calculate_reit_momentum(self, reit_data: pd.DataFrame) -> Dict:
        """Calculate REIT momentum across timeframes"""
        closes = reit_data['Close']
        current_price = closes.iloc[-1]

        momentum_1m = (current_price - closes.iloc[-22]) / closes.iloc[-22] if len(closes) >= 22 else 0
        momentum_3m = (current_price - closes.iloc[-66]) / closes.iloc[-66] if len(closes) >= 66 else 0

        composite_momentum = momentum_1m * 0.6 + momentum_3m * 0.4
        momentum_sentiment = np.tanh(composite_momentum * 8)

        return {
            'momentum_1m_pct': float(momentum_1m * 100),
            'momentum_3m_pct': float(momentum_3m * 100),
            'momentum_sentiment': float(momentum_sentiment),
            'trend_direction': 'bullish' if composite_momentum > 0.02 else 'bearish' if composite_momentum < -0.02 else 'neutral'
        }

    def calculate_rsi_analysis(self, reit_data: pd.DataFrame) -> Dict:
        """Calculate RSI for REITs"""
        closes = reit_data['Close']
        delta = closes.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))

        current_rsi = rsi.iloc[-1] if not rsi.empty else 50.0

        if current_rsi >= 70:
            rsi_sentiment = -0.3
        elif current_rsi >= 60:
            rsi_sentiment = 0.4
        elif current_rsi <= 30:
            rsi_sentiment = 0.4
        elif current_rsi <= 40:
            rsi_sentiment = -0.3
        else:
            rsi_sentiment = 0.0

        return {
            'current_rsi': float(current_rsi),
            'rsi_sentiment': float(rsi_sentiment),
            'rsi_level': 'overbought' if current_rsi > 70 else 'oversold' if current_rsi < 30 else 'normal'
        }

    def calculate_volume_trend(self, reit_data: pd.DataFrame) -> Dict:
        """Calculate volume trend for REITs"""
        if 'Volume' not in reit_data.columns or reit_data['Volume'].sum() == 0:
            return {'volume_sentiment': 0.0, 'volume_trend': 'unavailable'}

        volume = reit_data['Volume']
        vol_ma_20 = volume.rolling(window=20).mean()
        current_volume = volume.iloc[-1]
        avg_volume = vol_ma_20.iloc[-1] if not vol_ma_20.empty else current_volume

        volume_ratio = current_volume / avg_volume if avg_volume > 0 else 1.0

        if volume_ratio > 1.5:
            volume_sentiment = 0.3
        elif volume_ratio < 0.7:
            volume_sentiment = -0.2
        else:
            volume_sentiment = 0.0

        return {
            'volume_ratio': float(volume_ratio),
            'volume_sentiment': float(volume_sentiment),
            'volume_trend': 'high' if volume_ratio > 1.3 else 'normal' if volume_ratio > 0.8 else 'low'
        }

    def calculate_reit_technical_composite(self, technical_analyses: Dict) -> Dict:
        """Calculate composite REIT technical sentiment"""
        weights = self.config['momentum_weights']

        momentum_sentiment = technical_analyses['momentum']['momentum_sentiment']
        rsi_sentiment = technical_analyses['rsi']['rsi_sentiment']
        volume_sentiment = technical_analyses['volume']['volume_sentiment']

        composite_score = (
                momentum_sentiment * weights['price_momentum'] +
                rsi_sentiment * weights['rsi_analysis'] +
                volume_sentiment * weights['volume_trend']
        )

        confidence = 0.75

        return {
            'composite_score': float(np.clip(composite_score, -1.0, 1.0)),
            'confidence': float(confidence),
            'component_scores': {
                'price_momentum': float(momentum_sentiment),
                'rsi_analysis': float(rsi_sentiment),
                'volume_trend': float(volume_sentiment)
            }
        }

    async def analyze_reit_technical_momentum(self, backtest_date: str = None) -> Dict:
        """Main REIT technical momentum analysis"""
        print(f"🏢 Analyzing REIT Technical Momentum for {backtest_date or 'current'}...")
        start_time = datetime.now()

        try:
            reit_data = await self.fetch_reit_data(backtest_date)

            technical_analyses = {}
            technical_analyses['momentum'] = self.calculate_reit_momentum(reit_data)
            technical_analyses['rsi'] = self.calculate_rsi_analysis(reit_data)
            technical_analyses['volume'] = self.calculate_volume_trend(reit_data)

            sentiment_analysis = self.calculate_reit_technical_composite(technical_analyses)
            execution_time = (datetime.now() - start_time).total_seconds()

            result = {
                'component_sentiment': sentiment_analysis['composite_score'],
                'component_confidence': sentiment_analysis['confidence'],
                'component_weight': 0.35,
                'weighted_contribution': sentiment_analysis['composite_score'] * 0.35,

                'technical_analysis': technical_analyses,

                'market_context': {
                    'current_price': float(reit_data['Close'].iloc[-1]),
                    'data_points': len(reit_data),
                    'backtest_date': backtest_date or 'real_time'
                },

                'component_scores': sentiment_analysis['component_scores'],
                'execution_time_seconds': execution_time,
                'kpi_name': 'REIT_Technical_Momentum',
                'analysis_timestamp': datetime.now().isoformat()
            }

            print(f"✅ REIT Technical Analysis completed: {result['component_sentiment']:.3f}")
            return result

        except Exception as e:
            print(f"❌ REIT technical analysis failed: {e}")
            return {
                'component_sentiment': 0.0,
                'component_confidence': 0.5,
                'component_weight': 0.35 * 0.5,
                'error': str(e),
                'kpi_name': 'REIT_Technical_Momentum',
                'analysis_timestamp': datetime.now().isoformat()
            }


# Test function
async def test_reit_technical_analyzer():
    analyzer = REITTechnicalMomentumAnalyzer()
    result = await analyzer.analyze_reit_technical_momentum("2023-06-30")
    print(f"Test result: {result.get('component_sentiment', 0):.3f}")


if __name__ == "__main__":
    asyncio.run(test_reit_technical_analyzer())