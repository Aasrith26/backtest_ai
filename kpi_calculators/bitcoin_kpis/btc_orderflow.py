# btc_orderflow.py
# HISTORICAL VERSION for backtesting - Bitcoin Orderflow CVD Analysis
# Modified: Added backtest_date parameter + volume proxy since real orderflow unavailable

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import asyncio
from typing import Dict, Optional
import warnings

warnings.filterwarnings('ignore')


class BitcoinOrderflowAnalyzer:
    """
    HISTORICAL VERSION - Bitcoin Orderflow CVD Analysis
    - Volume-based proxy for cumulative delta orderflow
    - 35% weight in Bitcoin composite sentiment
    """

    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        print("Bitcoin Orderflow Analyzer (HISTORICAL) initialized")
        print("⚠️ Using volume proxy - real orderflow data unavailable historically")

    def _default_config(self) -> Dict:
        return {
            'lookback_days': 45,
            'bitcoin_tickers': ['BTC-USD', 'GBTC'],
            'orderflow_weights': {
                'volume_delta_proxy': 0.50,
                'price_volume_momentum': 0.30,
                'buying_pressure_proxy': 0.20
            }
        }

    async def fetch_bitcoin_data(self, backtest_date: str = None) -> pd.DataFrame:
        """Fetch Bitcoin data with historical constraint"""
        print(f"₿ Fetching Bitcoin orderflow data for {backtest_date or 'current'}")

        for ticker in self.config['bitcoin_tickers']:
            try:
                btc_ticker = yf.Ticker(ticker)

                if backtest_date:
                    end_date = pd.to_datetime(backtest_date)
                    start_date = end_date - pd.Timedelta(days=self.config['lookback_days'])
                    hist = btc_ticker.history(start=start_date.strftime('%Y-%m-%d'), end=end_date.strftime('%Y-%m-%d'),
                                              interval="1d")
                else:
                    hist = btc_ticker.history(period=f"{self.config['lookback_days']}d", interval="1d")

                if not hist.empty and len(hist) >= 10:
                    print(f"✅ Fetched {len(hist)} days from {ticker}")
                    return hist
            except Exception as e:
                print(f"❌ {ticker}: {e}")
                continue

        raise ValueError("Unable to fetch Bitcoin data")

    def calculate_volume_delta_proxy(self, btc_data: pd.DataFrame) -> Dict:
        """Calculate volume delta proxy from price-volume patterns"""

        if 'Volume' not in btc_data.columns or btc_data['Volume'].sum() == 0:
            return {'volume_delta_sentiment': 0.0, 'trend': 'no_volume_data'}

        # Proxy CVD using up/down volume based on price movement
        price_changes = btc_data['Close'].pct_change()
        volume = btc_data['Volume']

        # Up volume (buying) vs Down volume (selling)
        up_volume = volume.where(price_changes > 0, 0)
        down_volume = volume.where(price_changes < 0, 0)

        # Cumulative Volume Delta proxy
        cvd_proxy = (up_volume - down_volume).cumsum()

        # Recent CVD trend
        cvd_change = cvd_proxy.iloc[-1] - cvd_proxy.iloc[-8] if len(cvd_proxy) >= 8 else 0
        cvd_trend = cvd_change / abs(cvd_proxy.iloc[-8]) if len(cvd_proxy) >= 8 and cvd_proxy.iloc[-8] != 0 else 0

        # CVD sentiment
        if cvd_trend > 0.1:
            volume_delta_sentiment = 0.5  # Strong buying pressure
        elif cvd_trend > 0.05:
            volume_delta_sentiment = 0.2  # Moderate buying
        elif cvd_trend < -0.1:
            volume_delta_sentiment = -0.5  # Strong selling pressure
        elif cvd_trend < -0.05:
            volume_delta_sentiment = -0.2  # Moderate selling
        else:
            volume_delta_sentiment = 0.0  # Neutral

        return {
            'cvd_trend': float(cvd_trend),
            'volume_delta_sentiment': float(volume_delta_sentiment),
            'recent_buying_ratio': float(
                up_volume.tail(7).sum() / (up_volume.tail(7).sum() + down_volume.tail(7).sum())) if (up_volume.tail(
                7).sum() + down_volume.tail(7).sum()) > 0 else 0.5
        }

    def calculate_price_volume_momentum(self, btc_data: pd.DataFrame) -> Dict:
        """Calculate price-volume momentum patterns"""

        if 'Volume' not in btc_data.columns:
            return {'pv_momentum_sentiment': 0.0}

        closes = btc_data['Close']
        volume = btc_data['Volume']

        # Price momentum
        price_momentum_7d = (closes.iloc[-1] - closes.iloc[-8]) / closes.iloc[-8] if len(closes) >= 8 else 0

        # Volume momentum
        vol_ma = volume.rolling(window=14).mean()
        vol_momentum = volume.iloc[-1] / vol_ma.iloc[-1] if not vol_ma.empty and vol_ma.iloc[-1] > 0 else 1.0

        # Combined momentum sentiment
        if price_momentum_7d > 0.05 and vol_momentum > 1.3:  # Strong price up + high volume
            pv_momentum_sentiment = 0.6
        elif price_momentum_7d < -0.05 and vol_momentum > 1.3:  # Strong price down + high volume
            pv_momentum_sentiment = -0.6
        elif abs(price_momentum_7d) > 0.02 and vol_momentum > 1.1:
            pv_momentum_sentiment = 0.3 if price_momentum_7d > 0 else -0.3
        else:
            pv_momentum_sentiment = 0.0

        return {
            'price_momentum_7d_pct': float(price_momentum_7d * 100),
            'volume_momentum_ratio': float(vol_momentum),
            'pv_momentum_sentiment': float(pv_momentum_sentiment)
        }

    def calculate_buying_pressure_proxy(self, btc_data: pd.DataFrame) -> Dict:
        """Calculate buying pressure using close vs high/low"""

        # Williams %R style calculation for buying pressure
        high = btc_data['High']
        low = btc_data['Low']
        close = btc_data['Close']

        # Where closes are in the daily range (closer to high = more buying pressure)
        daily_position = (close - low) / (high - low)
        daily_position = daily_position.fillna(0.5)  # Fill NaN with neutral

        # Average position over recent period
        avg_position = daily_position.rolling(window=14).mean().iloc[-1] if len(daily_position) >= 14 else 0.5

        # Buying pressure sentiment
        if avg_position > 0.7:
            buying_pressure_sentiment = 0.4  # Strong buying pressure
        elif avg_position > 0.6:
            buying_pressure_sentiment = 0.2  # Moderate buying
        elif avg_position < 0.3:
            buying_pressure_sentiment = -0.4  # Strong selling pressure
        elif avg_position < 0.4:
            buying_pressure_sentiment = -0.2  # Moderate selling
        else:
            buying_pressure_sentiment = 0.0  # Neutral

        return {
            'avg_daily_position': float(avg_position),
            'buying_pressure_sentiment': float(buying_pressure_sentiment),
            'pressure_regime': 'strong_buying' if avg_position > 0.7 else 'buying' if avg_position > 0.6 else 'selling' if avg_position < 0.4 else 'neutral'
        }

    def calculate_orderflow_composite(self, orderflow_analyses: Dict) -> Dict:
        """Calculate composite orderflow sentiment"""

        weights = self.config['orderflow_weights']

        volume_delta = orderflow_analyses['volume_delta']['volume_delta_sentiment']
        pv_momentum = orderflow_analyses['pv_momentum']['pv_momentum_sentiment']
        buying_pressure = orderflow_analyses['buying_pressure']['buying_pressure_sentiment']

        composite_score = (
                volume_delta * weights['volume_delta_proxy'] +
                pv_momentum * weights['price_volume_momentum'] +
                buying_pressure * weights['buying_pressure_proxy']
        )

        confidence = 0.7  # Moderate confidence for proxy data

        return {
            'composite_score': float(np.clip(composite_score, -1.0, 1.0)),
            'confidence': float(confidence),
            'component_scores': {
                'volume_delta_proxy': float(volume_delta),
                'price_volume_momentum': float(pv_momentum),
                'buying_pressure_proxy': float(buying_pressure)
            }
        }

    async def analyze_btc_orderflow(self, backtest_date: str = None) -> Dict:
        """Main Bitcoin orderflow analysis with historical support"""
        print(f"₿ Analyzing Bitcoin Orderflow for {backtest_date or 'current'}...")
        start_time = datetime.now()

        try:
            btc_data = await self.fetch_bitcoin_data(backtest_date)

            orderflow_analyses = {}
            orderflow_analyses['volume_delta'] = self.calculate_volume_delta_proxy(btc_data)
            orderflow_analyses['pv_momentum'] = self.calculate_price_volume_momentum(btc_data)
            orderflow_analyses['buying_pressure'] = self.calculate_buying_pressure_proxy(btc_data)

            sentiment_analysis = self.calculate_orderflow_composite(orderflow_analyses)
            execution_time = (datetime.now() - start_time).total_seconds()

            result = {
                'component_sentiment': sentiment_analysis['composite_score'],
                'component_confidence': sentiment_analysis['confidence'],
                'component_weight': 0.35,
                'weighted_contribution': sentiment_analysis['composite_score'] * 0.35,

                'orderflow_analysis': orderflow_analyses,

                'market_context': {
                    'current_price': float(btc_data['Close'].iloc[-1]),
                    'data_points': len(btc_data),
                    'analysis_method': 'volume_proxy_orderflow',
                    'backtest_date': backtest_date or 'real_time'
                },

                'component_scores': sentiment_analysis['component_scores'],
                'execution_time_seconds': execution_time,
                'kpi_name': 'Bitcoin_Orderflow_CVD',
                'analysis_timestamp': datetime.now().isoformat()
            }

            print(f"✅ Bitcoin Orderflow Analysis completed: {result['component_sentiment']:.3f}")
            return result

        except Exception as e:
            print(f"❌ Bitcoin orderflow analysis failed: {e}")
            return {
                'component_sentiment': 0.0,
                'component_confidence': 0.4,
                'component_weight': 0.35 * 0.5,
                'error': str(e),
                'kpi_name': 'Bitcoin_Orderflow_CVD',
                'analysis_timestamp': datetime.now().isoformat()
            }


# Test function
async def test_btc_orderflow_analyzer():
    analyzer = BitcoinOrderflowAnalyzer()
    test_dates = ["2023-01-31", "2023-06-30", "2023-12-31"]

    print("🧪 Testing Bitcoin Orderflow Analyzer")
    print("=" * 38)

    for date in test_dates:
        try:
            result = await analyzer.analyze_btc_orderflow(date)
            print(f"\n📅 {date}:")
            print(f"   Sentiment: {result.get('component_sentiment', 0):.3f}")
            print(f"   Confidence: {result.get('component_confidence', 0):.1%}")
        except Exception as e:
            print(f"❌ {date} failed: {e}")


if __name__ == "__main__":
    asyncio.run(test_btc_orderflow_analyzer())