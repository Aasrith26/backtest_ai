# btc_micro_momentum.py
# HISTORICAL VERSION for backtesting - Bitcoin Micro Momentum Analysis
# Modified: Added backtest_date parameter for historical analysis

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import asyncio
from typing import Dict, Optional
import warnings

warnings.filterwarnings('ignore')


class BitcoinMicroMomentumAnalyzer:
    """
    HISTORICAL VERSION - Bitcoin Micro Momentum Analysis
    - Modified for backtesting with historical date constraints
    - Short-term momentum and volatility analysis for Bitcoin
    - 35% weight in Bitcoin composite sentiment
    """

    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        self.cache = {}
        print("Bitcoin Micro Momentum Analyzer (HISTORICAL) initialized")

    def _default_config(self) -> Dict:
        return {
            'lookback_days': 30,  # 1 month for micro momentum
            'bitcoin_tickers': ['BTC-USD', 'GBTC', '^CME_BTC1!'],  # Bitcoin, Grayscale, CME futures
            'momentum_weights': {
                'short_term_momentum': 0.40,  # 1-7 day momentum
                'intraday_volatility': 0.25,  # Daily volatility patterns
                'volume_momentum': 0.20,  # Volume-price relationships
                'trend_persistence': 0.15  # Trend continuation signals
            },
            'momentum_periods': [1, 3, 7, 14],  # Days for momentum calculation
            'volatility_lookback': 20  # Days for volatility calculation
        }

    # ===== KEY MODIFICATION: Added backtest_date parameter =====
    async def fetch_bitcoin_data(self, backtest_date: str = None) -> pd.DataFrame:
        """
        Fetch Bitcoin price data with historical date constraint
        MODIFIED: Added historical date constraint
        """
        print(f"₿ Fetching Bitcoin price data for {backtest_date or 'current'}")

        # Try multiple Bitcoin data sources
        for ticker in self.config['bitcoin_tickers']:
            try:
                print(f"  📊 Trying {ticker}...")

                btc_ticker = yf.Ticker(ticker)

                # HISTORICAL MODIFICATION
                if backtest_date:
                    end_date = pd.to_datetime(backtest_date)
                    start_date = end_date - pd.Timedelta(days=self.config['lookback_days'])
                    hist = btc_ticker.history(
                        start=start_date.strftime('%Y-%m-%d'),
                        end=end_date.strftime('%Y-%m-%d'),
                        interval="1d"  # Daily data (cannot get historical 1-minute for backtesting)
                    )
                    print(
                        f"    📅 Historical range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
                else:
                    hist = btc_ticker.history(period=f"{self.config['lookback_days']}d", interval="1d")

                if not hist.empty and len(hist) >= 10:
                    print(f"    ✅ Successfully fetched {len(hist)} days from {ticker}")
                    return hist
                else:
                    print(f"    ⚠️ Insufficient data from {ticker}: {len(hist)} days")

            except Exception as e:
                print(f"    ❌ Failed to fetch from {ticker}: {e}")
                continue

        raise ValueError(f"Unable to fetch Bitcoin data for {backtest_date or 'current date'}")

    def calculate_short_term_momentum(self, btc_data: pd.DataFrame) -> Dict:
        """Calculate short-term momentum across multiple periods"""

        closes = btc_data['Close']
        current_price = closes.iloc[-1]

        momentum_scores = {}

        # Calculate momentum over different short periods
        for period in self.config['momentum_periods']:
            if len(closes) >= period + 1:
                past_price = closes.iloc[-(period + 1)]
                momentum_pct = (current_price - past_price) / past_price
                momentum_scores[f'{period}d_momentum'] = float(momentum_pct)
            else:
                momentum_scores[f'{period}d_momentum'] = 0.0

        # Weighted momentum score (emphasize shorter periods for "micro" momentum)
        momentum_1d = momentum_scores.get('1d_momentum', 0.0)
        momentum_3d = momentum_scores.get('3d_momentum', 0.0)
        momentum_7d = momentum_scores.get('7d_momentum', 0.0)
        momentum_14d = momentum_scores.get('14d_momentum', 0.0)

        # Weight shorter periods more heavily for micro momentum
        composite_momentum = (
                momentum_1d * 0.40 +  # Highest weight on 1-day
                momentum_3d * 0.30 +  # High weight on 3-day
                momentum_7d * 0.20 +  # Moderate weight on 1-week
                momentum_14d * 0.10  # Lower weight on 2-week
        )

        # Scale to sentiment (-1 to 1 range)
        # Bitcoin momentum can be extreme, so use tanh for scaling
        momentum_sentiment = np.tanh(composite_momentum * 10)

        return {
            'individual_momentums': momentum_scores,
            'composite_momentum_pct': float(composite_momentum * 100),
            'momentum_sentiment': float(momentum_sentiment),
            'trend_strength': 'strong' if abs(composite_momentum) > 0.05 else 'moderate' if abs(
                composite_momentum) > 0.02 else 'weak',
            'trend_direction': 'bullish' if composite_momentum > 0.01 else 'bearish' if composite_momentum < -0.01 else 'neutral'
        }

    def calculate_intraday_volatility_pattern(self, btc_data: pd.DataFrame) -> Dict:
        """Calculate intraday volatility patterns"""

        # Since we can't get intraday data historically, use daily high-low ranges as proxy
        if len(btc_data) < 5:
            return {'volatility_sentiment': 0.0, 'pattern': 'insufficient_data'}

        # Daily range analysis (High - Low) / Close
        daily_ranges = (btc_data['High'] - btc_data['Low']) / btc_data['Close']

        # Current volatility vs historical
        current_range = daily_ranges.iloc[-1]
        avg_range = daily_ranges.rolling(window=self.config['volatility_lookback']).mean().iloc[-1]

        volatility_ratio = current_range / avg_range if avg_range > 0 else 1.0

        # Volatility trend (expanding or contracting)
        recent_vol = daily_ranges.tail(5).mean()
        older_vol = daily_ranges.tail(15).head(10).mean() if len(daily_ranges) >= 15 else recent_vol

        vol_trend = (recent_vol - older_vol) / older_vol if older_vol > 0 else 0.0

        # Volatility sentiment for Bitcoin
        # Moderate volatility expansion with upward price = bullish momentum
        # Extreme volatility = uncertainty = bearish
        # Very low volatility = accumulation = mildly bullish

        if volatility_ratio > 2.0:  # Extreme volatility spike
            volatility_sentiment = -0.4  # Uncertainty
        elif volatility_ratio > 1.5:  # High volatility
            # Check price direction
            price_change = (btc_data['Close'].iloc[-1] - btc_data['Close'].iloc[-2]) / btc_data['Close'].iloc[-2]
            volatility_sentiment = 0.3 if price_change > 0 else -0.3  # Direction matters
        elif volatility_ratio < 0.5:  # Very low volatility
            volatility_sentiment = 0.2  # Potential accumulation
        else:  # Normal volatility
            volatility_sentiment = 0.0

        return {
            'current_daily_range_pct': float(current_range * 100),
            'volatility_ratio': float(volatility_ratio),
            'volatility_trend': float(vol_trend),
            'volatility_sentiment': float(volatility_sentiment),
            'pattern': 'expanding' if vol_trend > 0.1 else 'contracting' if vol_trend < -0.1 else 'stable'
        }

    def calculate_volume_momentum(self, btc_data: pd.DataFrame) -> Dict:
        """Calculate volume momentum patterns"""

        if 'Volume' not in btc_data.columns or btc_data['Volume'].sum() == 0:
            return {
                'volume_sentiment': 0.0,
                'volume_trend': 'unavailable'
            }

        volume = btc_data['Volume']
        closes = btc_data['Close']

        # Volume moving averages
        vol_ma_10 = volume.rolling(window=10).mean()
        current_volume = volume.iloc[-1]
        avg_volume = vol_ma_10.iloc[-1] if not vol_ma_10.empty else current_volume

        volume_ratio = current_volume / avg_volume if avg_volume > 0 else 1.0

        # Price-volume relationship
        price_change = (closes.iloc[-1] - closes.iloc[-2]) / closes.iloc[-2] if len(closes) >= 2 else 0

        # Volume sentiment
        if volume_ratio > 2.0 and price_change > 0.02:  # High volume + strong up move
            volume_sentiment = 0.6
        elif volume_ratio > 2.0 and price_change < -0.02:  # High volume + strong down move
            volume_sentiment = -0.6
        elif volume_ratio > 1.3:  # Elevated volume
            volume_sentiment = 0.2 if price_change > 0 else -0.2
        else:  # Normal volume
            volume_sentiment = 0.0

        # Volume trend
        vol_trend = 'high' if volume_ratio > 1.5 else 'normal' if volume_ratio > 0.8 else 'low'

        return {
            'current_volume_ratio': float(volume_ratio),
            'volume_sentiment': float(volume_sentiment),
            'volume_trend': vol_trend,
            'price_volume_alignment': 'positive' if (price_change > 0 and volume_ratio > 1.2) else 'negative' if (
                        price_change < 0 and volume_ratio > 1.2) else 'neutral'
        }

    def calculate_trend_persistence(self, btc_data: pd.DataFrame) -> Dict:
        """Calculate trend persistence signals"""

        closes = btc_data['Close']

        if len(closes) < 10:
            return {'persistence_sentiment': 0.0, 'trend_quality': 'insufficient_data'}

        # Simple trend persistence: consecutive positive/negative days
        daily_changes = closes.pct_change().dropna()

        # Count recent consecutive moves
        recent_changes = daily_changes.tail(7)  # Last week

        consecutive_positive = 0
        consecutive_negative = 0

        # Count consecutive moves from the end
        for change in reversed(recent_changes):
            if change > 0.01:  # >1% positive day
                consecutive_positive += 1
                break
            elif change < -0.01:  # >1% negative day
                consecutive_negative += 1
                break
            else:
                break

        # Continue counting
        for change in reversed(recent_changes[:-1]):
            if consecutive_positive > 0 and change > 0:
                consecutive_positive += 1
            elif consecutive_negative > 0 and change < 0:
                consecutive_negative += 1
            else:
                break

        # Persistence sentiment
        if consecutive_positive >= 3:
            persistence_sentiment = 0.4  # Strong upward persistence
            trend_quality = 'strong_upward_persistence'
        elif consecutive_negative >= 3:
            persistence_sentiment = -0.4  # Strong downward persistence
            trend_quality = 'strong_downward_persistence'
        elif consecutive_positive >= 2:
            persistence_sentiment = 0.2  # Moderate upward persistence
            trend_quality = 'moderate_upward_persistence'
        elif consecutive_negative >= 2:
            persistence_sentiment = -0.2  # Moderate downward persistence
            trend_quality = 'moderate_downward_persistence'
        else:
            persistence_sentiment = 0.0  # No clear persistence
            trend_quality = 'no_clear_persistence'

        return {
            'consecutive_positive_days': consecutive_positive,
            'consecutive_negative_days': consecutive_negative,
            'persistence_sentiment': float(persistence_sentiment),
            'trend_quality': trend_quality
        }

    def calculate_bitcoin_micro_momentum_composite(self, momentum_analyses: Dict) -> Dict:
        """Calculate composite Bitcoin micro momentum sentiment"""

        weights = self.config['momentum_weights']

        # Extract component scores
        short_momentum = momentum_analyses['short_term_momentum']['momentum_sentiment']
        volatility_sentiment = momentum_analyses['volatility_analysis']['volatility_sentiment']
        volume_momentum = momentum_analyses['volume_analysis']['volume_sentiment']
        persistence_sentiment = momentum_analyses['trend_persistence']['persistence_sentiment']

        # Weighted composite
        composite_score = (
                short_momentum * weights['short_term_momentum'] +
                volatility_sentiment * weights['intraday_volatility'] +
                volume_momentum * weights['volume_momentum'] +
                persistence_sentiment * weights['trend_persistence']
        )

        # Confidence calculation
        signals = [short_momentum, volatility_sentiment, volume_momentum, persistence_sentiment]
        positive_signals = sum(1 for s in signals if s > 0.1)
        negative_signals = sum(1 for s in signals if s < -0.1)
        total_signals = len(signals)

        if positive_signals >= total_signals * 0.75:
            confidence = 0.85
        elif negative_signals >= total_signals * 0.75:
            confidence = 0.85
        elif positive_signals >= total_signals * 0.5:
            confidence = 0.75
        elif negative_signals >= total_signals * 0.5:
            confidence = 0.75
        else:
            confidence = 0.65

        return {
            'composite_score': float(np.clip(composite_score, -1.0, 1.0)),
            'confidence': float(confidence),
            'component_scores': {
                'short_term_momentum': float(short_momentum),
                'volatility_pattern': float(volatility_sentiment),
                'volume_momentum': float(volume_momentum),
                'trend_persistence': float(persistence_sentiment)
            }
        }

    # ===== MAIN MODIFIED FUNCTION =====
    async def analyze_btc_micro_momentum(self, backtest_date: str = None) -> Dict:
        """
        Main Bitcoin micro momentum analysis with historical support
        """
        print(f"₿ Analyzing Bitcoin Micro Momentum for {backtest_date or 'current'}...")
        start_time = datetime.now()

        try:
            # Fetch Bitcoin data with date constraint
            btc_data = await self.fetch_bitcoin_data(backtest_date)

            # Calculate momentum components
            momentum_analyses = {}

            # Short-term Momentum Analysis
            momentum_analyses['short_term_momentum'] = self.calculate_short_term_momentum(btc_data)

            # Intraday Volatility Analysis
            momentum_analyses['volatility_analysis'] = self.calculate_intraday_volatility_pattern(btc_data)

            # Volume Momentum Analysis
            momentum_analyses['volume_analysis'] = self.calculate_volume_momentum(btc_data)

            # Trend Persistence Analysis
            momentum_analyses['trend_persistence'] = self.calculate_trend_persistence(btc_data)

            # Calculate composite sentiment
            sentiment_analysis = self.calculate_bitcoin_micro_momentum_composite(momentum_analyses)

            execution_time = (datetime.now() - start_time).total_seconds()

            # Build comprehensive result
            result = {
                'component_sentiment': sentiment_analysis['composite_score'],
                'component_confidence': sentiment_analysis['confidence'],
                'component_weight': 0.35,  # 35% weight in Bitcoin composite
                'weighted_contribution': sentiment_analysis['composite_score'] * 0.35,

                'micro_momentum_analysis': {
                    'short_term_momentum': momentum_analyses['short_term_momentum'],
                    'volatility_analysis': momentum_analyses['volatility_analysis'],
                    'volume_analysis': momentum_analyses['volume_analysis'],
                    'trend_persistence': momentum_analyses['trend_persistence']
                },

                'market_context': {
                    'current_price': float(btc_data['Close'].iloc[-1]),
                    'daily_change_pct': float(
                        (btc_data['Close'].iloc[-1] - btc_data['Close'].iloc[-2]) / btc_data['Close'].iloc[
                            -2] * 100) if len(btc_data) >= 2 else 0.0,
                    'data_points': len(btc_data),
                    'lookback_period_days': self.config['lookback_days'],
                    'note': 'Daily data proxy for micro momentum (intraday not available historically)',
                    'backtest_date': backtest_date or 'real_time'
                },

                'component_scores': sentiment_analysis['component_scores'],
                'momentum_summary': self._create_momentum_summary(momentum_analyses),

                'execution_time_seconds': execution_time,
                'kpi_name': 'Bitcoin_Micro_Momentum',
                'analysis_timestamp': datetime.now().isoformat()
            }

            print(f"✅ Bitcoin Micro Momentum Analysis completed: {result['component_sentiment']:.3f}")
            print(f"₿ {result['momentum_summary']}")

            return result

        except Exception as e:
            print(f"❌ Bitcoin micro momentum analysis failed: {e}")
            return self._create_error_result(f"BTC momentum exception: {e}")

    def _create_momentum_summary(self, momentum_analyses: Dict) -> str:
        """Create human-readable momentum summary"""

        short_momentum = momentum_analyses.get('short_term_momentum', {})
        volatility = momentum_analyses.get('volatility_analysis', {})
        persistence = momentum_analyses.get('trend_persistence', {})

        trend_direction = short_momentum.get('trend_direction', 'neutral')
        trend_strength = short_momentum.get('trend_strength', 'weak')
        vol_pattern = volatility.get('pattern', 'unknown')
        trend_quality = persistence.get('trend_quality', 'unknown')

        if trend_direction == 'bullish' and trend_strength == 'strong':
            if 'upward_persistence' in trend_quality:
                return "🟢 Strong bullish micro momentum with trend persistence"
            else:
                return "🟢 Strong bullish micro momentum"
        elif trend_direction == 'bearish' and trend_strength == 'strong':
            if 'downward_persistence' in trend_quality:
                return "🔴 Strong bearish micro momentum with trend persistence"
            else:
                return "🔴 Strong bearish micro momentum"
        elif 'expanding' in vol_pattern and trend_direction == 'bullish':
            return "🟡 Bullish momentum with expanding volatility"
        elif 'expanding' in vol_pattern and trend_direction == 'bearish':
            return "🟡 Bearish momentum with expanding volatility"
        else:
            return "🟡 Mixed micro momentum signals"

    def _create_error_result(self, error_message: str) -> Dict:
        """Create error result with neutral sentiment"""
        return {
            'component_sentiment': 0.0,
            'component_confidence': 0.5,
            'component_weight': 0.35 * 0.5,
            'error': error_message,
            'kpi_name': 'Bitcoin_Micro_Momentum',
            'analysis_timestamp': datetime.now().isoformat()
        }


# Test function
async def test_btc_micro_momentum_analyzer():
    """Test the Bitcoin micro momentum analyzer with historical dates"""
    analyzer = BitcoinMicroMomentumAnalyzer()

    test_dates = [
        "2023-01-31",  # Jan 2023
        "2023-06-30",  # Jun 2023
        "2023-12-31"  # Dec 2023
    ]

    print("🧪 Testing Bitcoin Micro Momentum Analyzer")
    print("=" * 44)

    for date in test_dates:
        try:
            result = await analyzer.analyze_btc_micro_momentum(date)
            print(f"\n📅 {date}:")
            print(f"   Sentiment: {result.get('component_sentiment', 0):.3f}")
            print(f"   Confidence: {result.get('component_confidence', 0):.1%}")
            print(f"   Summary: {result.get('momentum_summary', 'N/A')}")
            context = result.get('market_context', {})
            print(f"   BTC Price: ${context.get('current_price', 0):,.2f}")
        except Exception as e:
            print(f"❌ {date} failed: {e}")


if __name__ == "__main__":
    asyncio.run(test_btc_micro_momentum_analyzer())