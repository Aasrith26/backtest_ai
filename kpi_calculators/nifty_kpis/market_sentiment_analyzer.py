# market_sentiment_analyzer.py
# HISTORICAL VERSION for backtesting - Market Sentiment (VIX) Analysis
# Modified: Added backtest_date parameter for historical analysis

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import asyncio
from typing import Dict, Optional
import warnings

warnings.filterwarnings('ignore')


class MarketSentimentAnalyzer:
    """
    HISTORICAL VERSION - Market Sentiment Analysis via VIX
    - Modified for backtesting with historical date constraints
    - VIX-based fear/greed analysis for Nifty 50
    - 20% weight in NIFTY composite sentiment
    """

    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        self.cache = {}
        print("Market Sentiment Analyzer (HISTORICAL) initialized")

    def _default_config(self) -> Dict:
        return {
            'lookback_days': 60,  # 2 months for sentiment trends
            'vix_tickers': ['^VIX', '^NSEBANK', '^GSPC'],  # VIX and fallbacks
            'sentiment_thresholds': {
                'extreme_fear': 35,  # VIX > 35
                'fear': 25,  # VIX 25-35
                'neutral': 20,  # VIX 15-25
                'greed': 15,  # VIX 10-15
                'extreme_greed': 10  # VIX < 10
            },
            'sentiment_weights': {
                'vix_level': 0.50,  # Current VIX level
                'vix_trend': 0.30,  # VIX trend direction
                'vix_volatility': 0.20  # VIX volatility regime
            }
        }

    # ===== KEY MODIFICATION: Added backtest_date parameter =====
    async def fetch_vix_data(self, backtest_date: str = None) -> pd.DataFrame:
        """
        Fetch VIX data for sentiment analysis
        MODIFIED: Added historical date constraint
        """
        print(f"😨 Fetching VIX sentiment data for {backtest_date or 'current'}")

        # Try multiple VIX sources
        for ticker in self.config['vix_tickers']:
            try:
                print(f"  📊 Trying {ticker}...")

                vix_ticker = yf.Ticker(ticker)

                # HISTORICAL MODIFICATION
                if backtest_date:
                    end_date = pd.to_datetime(backtest_date)
                    start_date = end_date - pd.Timedelta(days=self.config['lookback_days'])
                    hist = vix_ticker.history(
                        start=start_date.strftime('%Y-%m-%d'),
                        end=end_date.strftime('%Y-%m-%d'),
                        interval="1d"
                    )
                    print(
                        f"    📅 Historical range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
                else:
                    hist = vix_ticker.history(period=f"{self.config['lookback_days']}d", interval="1d")

                if not hist.empty and len(hist) >= 20:
                    print(f"    ✅ Successfully fetched {len(hist)} days from {ticker}")
                    return hist
                else:
                    print(f"    ⚠️ Insufficient data from {ticker}: {len(hist)} days")

            except Exception as e:
                print(f"    ❌ Failed to fetch from {ticker}: {e}")
                continue

        # If VIX fails, create proxy from market data
        print("  🔄 Creating VIX proxy from market volatility...")
        return await self._create_vix_proxy(backtest_date)

    async def _create_vix_proxy(self, backtest_date: str = None) -> pd.DataFrame:
        """Create VIX proxy from market volatility if VIX unavailable"""

        try:
            # Use S&P 500 or Nifty volatility as proxy
            market_ticker = yf.Ticker("^GSPC")

            if backtest_date:
                end_date = pd.to_datetime(backtest_date)
                start_date = end_date - pd.Timedelta(days=self.config['lookback_days'])
                market_data = market_ticker.history(
                    start=start_date.strftime('%Y-%m-%d'),
                    end=end_date.strftime('%Y-%m-%d'),
                    interval="1d"
                )
            else:
                market_data = market_ticker.history(period=f"{self.config['lookback_days']}d", interval="1d")

            if market_data.empty:
                raise ValueError("No market data for VIX proxy")

            # Calculate rolling volatility as VIX proxy
            returns = market_data['Close'].pct_change().dropna()
            rolling_vol = returns.rolling(window=20).std() * np.sqrt(252) * 100  # Annualized volatility %

            # Create fake VIX DataFrame
            vix_proxy = pd.DataFrame(index=market_data.index)
            vix_proxy['Close'] = rolling_vol
            vix_proxy['High'] = rolling_vol * 1.1
            vix_proxy['Low'] = rolling_vol * 0.9
            vix_proxy['Open'] = rolling_vol.shift(1).fillna(rolling_vol)

            print(f"    ✅ Created VIX proxy with {len(vix_proxy)} points")
            return vix_proxy.dropna()

        except Exception as e:
            print(f"    ❌ VIX proxy creation failed: {e}")
            # Return minimal fake data
            fake_vix = pd.DataFrame({
                'Close': [20.0],
                'Open': [20.0],
                'High': [21.0],
                'Low': [19.0]
            }, index=[pd.Timestamp.now()])
            return fake_vix

    def analyze_vix_level_sentiment(self, vix_data: pd.DataFrame) -> Dict:
        """Analyze current VIX level for sentiment"""

        current_vix = vix_data['Close'].iloc[-1]
        thresholds = self.config['sentiment_thresholds']

        # Classify VIX level
        if current_vix >= thresholds['extreme_fear']:
            level_sentiment = 0.6  # Extreme fear often means market bottom
            regime = 'extreme_fear_contrarian'
        elif current_vix >= thresholds['fear']:
            level_sentiment = 0.3  # Fear suggests oversold conditions
            regime = 'fear_cautious_positive'
        elif current_vix >= thresholds['neutral']:
            level_sentiment = 0.0  # Normal market conditions
            regime = 'neutral_balanced'
        elif current_vix >= thresholds['greed']:
            level_sentiment = -0.2  # Low fear suggests complacency risk
            regime = 'greed_cautious_negative'
        else:
            level_sentiment = -0.5  # Extreme greed often precedes corrections
            regime = 'extreme_greed_warning'

        return {
            'current_vix': float(current_vix),
            'level_sentiment': float(level_sentiment),
            'regime': regime,
            'interpretation': self._interpret_vix_level(current_vix)
        }

    def analyze_vix_trend_sentiment(self, vix_data: pd.DataFrame) -> Dict:
        """Analyze VIX trend for sentiment"""

        vix_closes = vix_data['Close']

        # Short-term trend (5 days)
        short_trend = (vix_closes.iloc[-1] - vix_closes.iloc[-6]) / vix_closes.iloc[-6] if len(vix_closes) >= 6 else 0

        # Medium-term trend (20 days)
        medium_trend = (vix_closes.iloc[-1] - vix_closes.iloc[-21]) / vix_closes.iloc[-21] if len(
            vix_closes) >= 21 else 0

        # VIX trend sentiment (inverse relationship with market)
        # Rising VIX = fear increasing = negative for markets initially, but can be contrarian positive
        # Falling VIX = fear decreasing = positive for markets

        trend_sentiment = 0.0

        if short_trend > 0.1:  # VIX rising >10%
            if vix_closes.iloc[-1] > 30:
                trend_sentiment = 0.3  # Rising VIX at high levels = contrarian positive
                trend_interpretation = "rising_fear_contrarian_opportunity"
            else:
                trend_sentiment = -0.4  # Rising VIX at normal levels = negative
                trend_interpretation = "rising_fear_negative"
        elif short_trend < -0.1:  # VIX falling >10%
            trend_sentiment = 0.5  # Falling VIX = positive for markets
            trend_interpretation = "falling_fear_positive"
        else:
            trend_sentiment = 0.0  # Stable VIX
            trend_interpretation = "stable_sentiment"

        return {
            'short_term_trend_pct': float(short_trend * 100),
            'medium_term_trend_pct': float(medium_trend * 100),
            'trend_sentiment': float(trend_sentiment),
            'trend_interpretation': trend_interpretation
        }

    def analyze_vix_volatility_regime(self, vix_data: pd.DataFrame) -> Dict:
        """Analyze VIX volatility regime"""

        vix_returns = vix_data['Close'].pct_change().dropna()

        if len(vix_returns) < 10:
            return {'volatility_sentiment': 0.0, 'regime': 'insufficient_data'}

        # VIX volatility
        vix_volatility = vix_returns.std()

        # High VIX volatility = unstable sentiment = negative
        # Low VIX volatility = stable sentiment = positive

        if vix_volatility > 0.15:  # High VIX volatility
            volatility_sentiment = -0.3
            regime = 'unstable_sentiment'
        elif vix_volatility < 0.05:  # Low VIX volatility
            volatility_sentiment = 0.2
            regime = 'stable_sentiment'
        else:
            volatility_sentiment = 0.0
            regime = 'normal_sentiment_volatility'

        return {
            'vix_volatility': float(vix_volatility),
            'volatility_sentiment': float(volatility_sentiment),
            'regime': regime
        }

    def _interpret_vix_level(self, vix_level: float) -> str:
        """Interpret VIX level in plain language"""

        if vix_level >= 35:
            return "🔴 EXTREME FEAR - Potential contrarian buying opportunity"
        elif vix_level >= 25:
            return "🟠 HIGH FEAR - Elevated uncertainty, cautious optimism"
        elif vix_level >= 20:
            return "🟡 NEUTRAL - Normal market conditions"
        elif vix_level >= 15:
            return "🟢 LOW FEAR - Positive sentiment, monitor complacency"
        else:
            return "🔴 EXTREME COMPLACENCY - High correction risk"

    def calculate_market_sentiment_composite(self, vix_analyses: Dict) -> Dict:
        """Calculate composite market sentiment from VIX analysis"""

        weights = self.config['sentiment_weights']

        # Extract component scores
        level_sentiment = vix_analyses['level_analysis']['level_sentiment']
        trend_sentiment = vix_analyses['trend_analysis']['trend_sentiment']
        volatility_sentiment = vix_analyses['volatility_analysis']['volatility_sentiment']

        # Weighted composite
        composite_score = (
                level_sentiment * weights['vix_level'] +
                trend_sentiment * weights['vix_trend'] +
                volatility_sentiment * weights['vix_volatility']
        )

        # Confidence calculation
        current_vix = vix_analyses['level_analysis']['current_vix']

        # Higher confidence when VIX is in clear regimes
        if current_vix > 30 or current_vix < 15:
            confidence = 0.8  # Clear fear or greed regime
        elif current_vix > 25 or current_vix < 18:
            confidence = 0.7  # Moderate regime
        else:
            confidence = 0.6  # Neutral regime

        return {
            'composite_score': float(np.clip(composite_score, -1.0, 1.0)),
            'confidence': float(confidence),
            'component_scores': {
                'vix_level_sentiment': float(level_sentiment),
                'vix_trend_sentiment': float(trend_sentiment),
                'volatility_regime_sentiment': float(volatility_sentiment)
            }
        }

    # ===== MAIN MODIFIED FUNCTION =====
    async def analyze_market_sentiment(self, backtest_date: str = None) -> Dict:
        """
        Main market sentiment analysis with historical support
        """
        print(f"😨 Analyzing Market Sentiment (VIX) for {backtest_date or 'current'}...")
        start_time = datetime.now()

        try:
            # Fetch VIX data with date constraint
            vix_data = await self.fetch_vix_data(backtest_date)

            # Analyze VIX components
            vix_analyses = {}

            # VIX Level Analysis
            vix_analyses['level_analysis'] = self.analyze_vix_level_sentiment(vix_data)

            # VIX Trend Analysis
            vix_analyses['trend_analysis'] = self.analyze_vix_trend_sentiment(vix_data)

            # VIX Volatility Analysis
            vix_analyses['volatility_analysis'] = self.analyze_vix_volatility_regime(vix_data)

            # Calculate composite sentiment
            sentiment_analysis = self.calculate_market_sentiment_composite(vix_analyses)

            execution_time = (datetime.now() - start_time).total_seconds()

            # Build comprehensive result
            result = {
                'component_sentiment': sentiment_analysis['composite_score'],
                'component_confidence': sentiment_analysis['confidence'],
                'component_weight': 0.20,  # 20% weight in NIFTY composite
                'weighted_contribution': sentiment_analysis['composite_score'] * 0.20,

                'vix_analysis': {
                    'current_vix_level': vix_analyses['level_analysis']['current_vix'],
                    'vix_regime': vix_analyses['level_analysis']['regime'],
                    'vix_trend_pct': vix_analyses['trend_analysis']['short_term_trend_pct'],
                    'sentiment_interpretation': vix_analyses['level_analysis']['interpretation']
                },

                'market_context': {
                    'data_points': len(vix_data),
                    'lookback_period_days': self.config['lookback_days'],
                    'data_source': 'VIX_or_proxy',
                    'backtest_date': backtest_date or 'real_time'
                },

                'component_scores': sentiment_analysis['component_scores'],

                'execution_time_seconds': execution_time,
                'kpi_name': 'Market_Sentiment_VIX',
                'analysis_timestamp': datetime.now().isoformat()
            }

            print(f"✅ Market Sentiment Analysis completed: {result['component_sentiment']:.3f}")
            print(
                f"😨 VIX Level: {vix_analyses['level_analysis']['current_vix']:.1f} ({vix_analyses['level_analysis']['regime']})")

            return result

        except Exception as e:
            print(f"❌ Market sentiment analysis failed: {e}")
            return self._create_error_result(f"VIX analysis exception: {e}")

    def _create_error_result(self, error_message: str) -> Dict:
        """Create error result with neutral sentiment"""
        return {
            'component_sentiment': 0.0,
            'component_confidence': 0.5,
            'component_weight': 0.20 * 0.5,  # Reduced weight for error
            'error': error_message,
            'kpi_name': 'Market_Sentiment_VIX',
            'analysis_timestamp': datetime.now().isoformat()
        }


# Test function
async def test_market_sentiment_analyzer():
    """Test the market sentiment analyzer with historical dates"""
    analyzer = MarketSentimentAnalyzer()

    test_dates = [
        "2023-02-28",  # Feb 2023
        "2023-08-31",  # Aug 2023
        "2023-11-30"  # Nov 2023
    ]

    print("🧪 Testing Market Sentiment (VIX) Analyzer")
    print("=" * 45)

    for date in test_dates:
        try:
            result = await analyzer.analyze_market_sentiment(date)
            print(f"\n📅 {date}:")
            print(f"   Sentiment: {result.get('component_sentiment', 0):.3f}")
            print(f"   Confidence: {result.get('component_confidence', 0):.1%}")
            vix_info = result.get('vix_analysis', {})
            print(f"   VIX Level: {vix_info.get('current_vix_level', 0):.1f}")
            print(f"   Regime: {vix_info.get('vix_regime', 'unknown')}")
        except Exception as e:
            print(f"❌ {date} failed: {e}")


if __name__ == "__main__":
    asyncio.run(test_market_sentiment_analyzer())