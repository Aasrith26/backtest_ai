# gold_momentum_analyzer.py
# HISTORICAL VERSION for backtesting - Gold Technical Momentum Analysis
# Modified: Added backtest_date parameter for historical analysis

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import asyncio
from typing import Dict, Optional
import warnings

warnings.filterwarnings('ignore')


class GoldMomentumAnalyzer:
    """
    HISTORICAL VERSION - Gold Technical Momentum Analysis
    - Modified for backtesting with historical date constraints
    - Technical analysis and momentum indicators for gold
    - 25% weight in Gold composite sentiment
    """

    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        self.cache = {}
        print("Gold Momentum Analyzer (HISTORICAL) initialized")

    def _default_config(self) -> Dict:
        return {
            'lookback_days': 120,  # 4 months for gold momentum
            'gold_tickers': ['GC=F', 'GOLD', '^XAU'],  # Gold futures, SPDR Gold, Gold index
            'momentum_weights': {
                'price_momentum': 0.35,  # Price trend analysis
                'rsi_momentum': 0.25,  # RSI momentum
                'macd_signal': 0.20,  # MACD trend
                'volume_confirmation': 0.20  # Volume analysis
            },
            'technical_params': {
                'rsi_period': 14,
                'macd_fast': 12,
                'macd_slow': 26,
                'macd_signal': 9,
                'momentum_periods': [10, 20, 50]
            }
        }

    # ===== KEY MODIFICATION: Added backtest_date parameter =====
    async def fetch_gold_data(self, backtest_date: str = None) -> pd.DataFrame:
        """
        Fetch gold price data with historical date constraint
        MODIFIED: Added historical date constraint
        """
        print(f"🥇 Fetching gold price data for {backtest_date or 'current'}")

        # Try multiple gold data sources
        for ticker in self.config['gold_tickers']:
            try:
                print(f"  📊 Trying {ticker}...")

                gold_ticker = yf.Ticker(ticker)

                # HISTORICAL MODIFICATION
                if backtest_date:
                    end_date = pd.to_datetime(backtest_date)
                    start_date = end_date - pd.Timedelta(days=self.config['lookback_days'])
                    hist = gold_ticker.history(
                        start=start_date.strftime('%Y-%m-%d'),
                        end=end_date.strftime('%Y-%m-%d'),
                        interval="1d"
                    )
                    print(
                        f"    📅 Historical range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
                else:
                    hist = gold_ticker.history(period=f"{self.config['lookback_days']}d", interval="1d")

                if not hist.empty and len(hist) >= 50:
                    print(f"    ✅ Successfully fetched {len(hist)} days from {ticker}")
                    return hist
                else:
                    print(f"    ⚠️ Insufficient data from {ticker}: {len(hist)} days")

            except Exception as e:
                print(f"    ❌ Failed to fetch from {ticker}: {e}")
                continue

        raise ValueError(f"Unable to fetch gold data for {backtest_date or 'current date'}")

    def calculate_price_momentum(self, gold_data: pd.DataFrame) -> Dict:
        """Calculate price momentum across multiple timeframes"""

        closes = gold_data['Close']
        current_price = closes.iloc[-1]

        momentum_scores = {}

        # Calculate momentum over different periods
        for period in self.config['technical_params']['momentum_periods']:
            if len(closes) >= period + 1:
                past_price = closes.iloc[-(period + 1)]
                momentum_pct = (current_price - past_price) / past_price
                momentum_scores[f'{period}d_momentum'] = float(momentum_pct)
            else:
                momentum_scores[f'{period}d_momentum'] = 0.0

        # Weighted momentum score
        # Give more weight to medium-term momentum (20-day)
        momentum_10d = momentum_scores.get('10d_momentum', 0.0)
        momentum_20d = momentum_scores.get('20d_momentum', 0.0)
        momentum_50d = momentum_scores.get('50d_momentum', 0.0)

        composite_momentum = (
                momentum_10d * 0.25 +
                momentum_20d * 0.50 +  # Primary momentum
                momentum_50d * 0.25
        )

        # Scale to -1 to 1 range
        momentum_sentiment = np.tanh(composite_momentum * 20)  # Tanh scaling

        return {
            'individual_momentums': momentum_scores,
            'composite_momentum_pct': float(composite_momentum * 100),
            'momentum_sentiment': float(momentum_sentiment),
            'trend_strength': 'strong' if abs(composite_momentum) > 0.05 else 'moderate' if abs(
                composite_momentum) > 0.02 else 'weak',
            'trend_direction': 'bullish' if composite_momentum > 0.01 else 'bearish' if composite_momentum < -0.01 else 'neutral'
        }

    def calculate_rsi_analysis(self, gold_data: pd.DataFrame) -> Dict:
        """Calculate RSI momentum analysis"""

        period = self.config['technical_params']['rsi_period']
        closes = gold_data['Close']

        # Calculate RSI
        delta = closes.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))

        current_rsi = rsi.iloc[-1] if not rsi.empty else 50.0

        # RSI momentum sentiment
        if current_rsi >= 70:
            rsi_sentiment = -0.3  # Overbought but momentum
        elif current_rsi >= 60:
            rsi_sentiment = 0.5  # Strong bullish momentum
        elif current_rsi >= 40:
            rsi_sentiment = 0.0  # Neutral
        elif current_rsi >= 30:
            rsi_sentiment = -0.5  # Bearish momentum
        else:
            rsi_sentiment = 0.3  # Oversold bounce potential

        # RSI trend
        rsi_trend = 'rising' if len(rsi) >= 5 and rsi.iloc[-1] > rsi.iloc[-5] else 'falling'

        return {
            'current_rsi': float(current_rsi),
            'rsi_sentiment': float(rsi_sentiment),
            'rsi_level': 'overbought' if current_rsi > 70 else 'oversold' if current_rsi < 30 else 'normal',
            'rsi_trend': rsi_trend
        }

    def calculate_macd_analysis(self, gold_data: pd.DataFrame) -> Dict:
        """Calculate MACD signal analysis"""

        params = self.config['technical_params']
        closes = gold_data['Close']

        # Calculate MACD
        ema_fast = closes.ewm(span=params['macd_fast']).mean()
        ema_slow = closes.ewm(span=params['macd_slow']).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=params['macd_signal']).mean()
        histogram = macd_line - signal_line

        current_macd = macd_line.iloc[-1] if not macd_line.empty else 0.0
        current_signal = signal_line.iloc[-1] if not signal_line.empty else 0.0
        current_histogram = histogram.iloc[-1] if not histogram.empty else 0.0

        # MACD sentiment
        if current_macd > current_signal and current_histogram > 0:
            macd_sentiment = 0.6  # Strong bullish
        elif current_macd > current_signal:
            macd_sentiment = 0.3  # Bullish
        elif current_macd < current_signal and current_histogram < 0:
            macd_sentiment = -0.6  # Strong bearish
        elif current_macd < current_signal:
            macd_sentiment = -0.3  # Bearish
        else:
            macd_sentiment = 0.0  # Neutral

        # Recent crossover detection
        crossover_status = 'none'
        if len(macd_line) >= 3 and len(signal_line) >= 3:
            if macd_line.iloc[-1] > signal_line.iloc[-1] and macd_line.iloc[-2] <= signal_line.iloc[-2]:
                crossover_status = 'bullish_crossover'
            elif macd_line.iloc[-1] < signal_line.iloc[-1] and macd_line.iloc[-2] >= signal_line.iloc[-2]:
                crossover_status = 'bearish_crossover'

        return {
            'macd_line': float(current_macd),
            'signal_line': float(current_signal),
            'histogram': float(current_histogram),
            'macd_sentiment': float(macd_sentiment),
            'crossover_status': crossover_status,
            'signal_strength': 'strong' if abs(current_macd - current_signal) > abs(current_macd) * 0.1 else 'moderate'
        }

    def calculate_volume_confirmation(self, gold_data: pd.DataFrame) -> Dict:
        """Calculate volume confirmation for momentum"""

        if 'Volume' not in gold_data.columns or gold_data['Volume'].sum() == 0:
            return {
                'volume_sentiment': 0.0,
                'volume_trend': 'unavailable',
                'price_volume_relationship': 'unknown'
            }

        volume = gold_data['Volume']
        closes = gold_data['Close']

        # Volume moving average
        vol_ma_20 = volume.rolling(window=20).mean()
        current_volume = volume.iloc[-1]
        avg_volume = vol_ma_20.iloc[-1] if not vol_ma_20.empty else current_volume

        volume_ratio = current_volume / avg_volume if avg_volume > 0 else 1.0

        # Price-volume relationship
        price_change = (closes.iloc[-1] - closes.iloc[-2]) / closes.iloc[-2] if len(closes) >= 2 else 0
        volume_change = (current_volume - volume.iloc[-2]) / volume.iloc[-2] if len(volume) >= 2 else 0

        # Volume sentiment
        if volume_ratio > 1.5 and price_change > 0:
            volume_sentiment = 0.5  # High volume up move = bullish
        elif volume_ratio > 1.5 and price_change < 0:
            volume_sentiment = -0.5  # High volume down move = bearish
        elif volume_ratio > 1.2:
            volume_sentiment = 0.2 if price_change > 0 else -0.2
        else:
            volume_sentiment = 0.0  # Normal volume

        return {
            'current_volume': float(current_volume),
            'volume_ratio': float(volume_ratio),
            'volume_sentiment': float(volume_sentiment),
            'volume_trend': 'high' if volume_ratio > 1.3 else 'normal' if volume_ratio > 0.8 else 'low',
            'price_volume_relationship': 'positive' if (price_change > 0 and volume_change > 0) or (
                        price_change < 0 and volume_change < 0) else 'negative'
        }

    def calculate_gold_momentum_composite(self, momentum_analyses: Dict) -> Dict:
        """Calculate composite gold momentum sentiment"""

        weights = self.config['momentum_weights']

        # Extract component scores
        price_momentum = momentum_analyses['price_momentum']['momentum_sentiment']
        rsi_momentum = momentum_analyses['rsi_analysis']['rsi_sentiment']
        macd_signal = momentum_analyses['macd_analysis']['macd_sentiment']
        volume_confirmation = momentum_analyses['volume_analysis']['volume_sentiment']

        # Weighted composite
        composite_score = (
                price_momentum * weights['price_momentum'] +
                rsi_momentum * weights['rsi_momentum'] +
                macd_signal * weights['macd_signal'] +
                volume_confirmation * weights['volume_confirmation']
        )

        # Confidence calculation
        # Higher confidence when signals align
        signals = [price_momentum, rsi_momentum, macd_signal, volume_confirmation]
        positive_signals = sum(1 for s in signals if s > 0.1)
        negative_signals = sum(1 for s in signals if s < -0.1)
        total_signals = len(signals)

        if positive_signals >= total_signals * 0.75:
            confidence = 0.85  # Strong bullish consensus
        elif negative_signals >= total_signals * 0.75:
            confidence = 0.85  # Strong bearish consensus
        elif positive_signals >= total_signals * 0.5:
            confidence = 0.75  # Moderate bullish
        elif negative_signals >= total_signals * 0.5:
            confidence = 0.75  # Moderate bearish
        else:
            confidence = 0.65  # Mixed signals

        return {
            'composite_score': float(np.clip(composite_score, -1.0, 1.0)),
            'confidence': float(confidence),
            'component_scores': {
                'price_momentum': float(price_momentum),
                'rsi_momentum': float(rsi_momentum),
                'macd_signal': float(macd_signal),
                'volume_confirmation': float(volume_confirmation)
            }
        }

    # ===== MAIN MODIFIED FUNCTION =====
    async def analyze_gold_momentum(self, backtest_date: str = None) -> Dict:
        """
        Main gold momentum analysis with historical support
        """
        print(f"🥇 Analyzing Gold Momentum for {backtest_date or 'current'}...")
        start_time = datetime.now()

        try:
            # Fetch gold data with date constraint
            gold_data = await self.fetch_gold_data(backtest_date)

            # Calculate momentum components
            momentum_analyses = {}

            # Price Momentum Analysis
            momentum_analyses['price_momentum'] = self.calculate_price_momentum(gold_data)

            # RSI Analysis
            momentum_analyses['rsi_analysis'] = self.calculate_rsi_analysis(gold_data)

            # MACD Analysis
            momentum_analyses['macd_analysis'] = self.calculate_macd_analysis(gold_data)

            # Volume Confirmation
            momentum_analyses['volume_analysis'] = self.calculate_volume_confirmation(gold_data)

            # Calculate composite sentiment
            sentiment_analysis = self.calculate_gold_momentum_composite(momentum_analyses)

            execution_time = (datetime.now() - start_time).total_seconds()

            # Build comprehensive result
            result = {
                'component_sentiment': sentiment_analysis['composite_score'],
                'component_confidence': sentiment_analysis['confidence'],
                'component_weight': 0.25,  # 25% weight in Gold composite
                'weighted_contribution': sentiment_analysis['composite_score'] * 0.25,

                'momentum_analysis': {
                    'price_momentum': momentum_analyses['price_momentum'],
                    'rsi_analysis': momentum_analyses['rsi_analysis'],
                    'macd_analysis': momentum_analyses['macd_analysis'],
                    'volume_analysis': momentum_analyses['volume_analysis']
                },

                'market_context': {
                    'current_price': float(gold_data['Close'].iloc[-1]),
                    'daily_change_pct': float(
                        (gold_data['Close'].iloc[-1] - gold_data['Close'].iloc[-2]) / gold_data['Close'].iloc[
                            -2] * 100) if len(gold_data) >= 2 else 0.0,
                    'data_points': len(gold_data),
                    'lookback_period_days': self.config['lookback_days'],
                    'backtest_date': backtest_date or 'real_time'
                },

                'component_scores': sentiment_analysis['component_scores'],
                'momentum_summary': self._create_momentum_summary(momentum_analyses),

                'execution_time_seconds': execution_time,
                'kpi_name': 'Gold_Technical_Momentum',
                'analysis_timestamp': datetime.now().isoformat()
            }

            print(f"✅ Gold Momentum Analysis completed: {result['component_sentiment']:.3f}")
            print(f"🥇 {result['momentum_summary']}")

            return result

        except Exception as e:
            print(f"❌ Gold momentum analysis failed: {e}")
            return self._create_error_result(f"Gold momentum exception: {e}")

    def _create_momentum_summary(self, momentum_analyses: Dict) -> str:
        """Create human-readable momentum summary"""

        price_momentum = momentum_analyses.get('price_momentum', {})
        rsi_analysis = momentum_analyses.get('rsi_analysis', {})
        macd_analysis = momentum_analyses.get('macd_analysis', {})

        trend_direction = price_momentum.get('trend_direction', 'neutral')
        trend_strength = price_momentum.get('trend_strength', 'weak')
        rsi_level = rsi_analysis.get('rsi_level', 'normal')
        crossover = macd_analysis.get('crossover_status', 'none')

        if trend_direction == 'bullish' and trend_strength == 'strong':
            if crossover == 'bullish_crossover':
                return "🟢 Strong bullish momentum with MACD confirmation"
            elif rsi_level == 'overbought':
                return "🟡 Strong bullish momentum but RSI overbought"
            else:
                return "🟢 Strong bullish momentum across indicators"
        elif trend_direction == 'bearish' and trend_strength == 'strong':
            if crossover == 'bearish_crossover':
                return "🔴 Strong bearish momentum with MACD confirmation"
            elif rsi_level == 'oversold':
                return "🟡 Strong bearish momentum but RSI oversold"
            else:
                return "🔴 Strong bearish momentum across indicators"
        elif crossover == 'bullish_crossover':
            return "🟢 MACD bullish crossover signal"
        elif crossover == 'bearish_crossover':
            return "🔴 MACD bearish crossover signal"
        else:
            return "🟡 Mixed momentum signals"

    def _create_error_result(self, error_message: str) -> Dict:
        """Create error result with neutral sentiment"""
        return {
            'component_sentiment': 0.0,
            'component_confidence': 0.5,
            'component_weight': 0.25 * 0.5,  # Reduced weight for error
            'error': error_message,
            'kpi_name': 'Gold_Technical_Momentum',
            'analysis_timestamp': datetime.now().isoformat()
        }


# Test function
async def test_gold_momentum_analyzer():
    """Test the gold momentum analyzer with historical dates"""
    analyzer = GoldMomentumAnalyzer()

    test_dates = [
        "2023-02-28",  # Feb 2023
        "2023-06-30",  # Jun 2023
        "2023-10-31"  # Oct 2023
    ]

    print("🧪 Testing Gold Momentum Analyzer")
    print("=" * 35)

    for date in test_dates:
        try:
            result = await analyzer.analyze_gold_momentum(date)
            print(f"\n📅 {date}:")
            print(f"   Sentiment: {result.get('component_sentiment', 0):.3f}")
            print(f"   Confidence: {result.get('component_confidence', 0):.1%}")
            print(f"   Summary: {result.get('momentum_summary', 'N/A')}")
            context = result.get('market_context', {})
            print(f"   Gold Price: ${context.get('current_price', 0):.2f}")
        except Exception as e:
            print(f"❌ {date} failed: {e}")


if __name__ == "__main__":
    asyncio.run(test_gold_momentum_analyzer())