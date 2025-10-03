# nifty_technical_analyzer.py
# HISTORICAL VERSION for backtesting - Nifty 50 Technical Analysis Sentiment Analyzer
# Modified: Added backtest_date parameter to all data fetching functions

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import warnings
import asyncio
from typing import Dict, List, Optional, Tuple
import json
import hashlib
from dataclasses import dataclass

warnings.filterwarnings('ignore')


@dataclass
class CachedTechData:
    data: any
    timestamp: datetime
    ttl_minutes: int = 15

    def is_expired(self) -> bool:
        return datetime.now() > self.timestamp + timedelta(minutes=self.ttl_minutes)


class NiftyTechnicalAnalyzer:
    """
    HISTORICAL VERSION - Nifty 50 Technical Analysis Sentiment Analyzer
    - Modified for backtesting with historical date constraints
    - 30% weight in composite sentiment
    """

    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        self.cache = {}
        self.nifty_tickers = ["^NSEI", "NIFTY50.NS", "^NSEBANK"]
        print("Nifty 50 Technical Analysis Analyzer (HISTORICAL) initialized")

    def _default_config(self) -> Dict:
        return {
            'lookback_days': 100,
            'cache_ttl_minutes': 15,
            'confidence_threshold': 0.75,
            'technical_weights': {
                'trend_mas': 0.25,
                'momentum_rsi': 0.20,
                'trend_macd': 0.20,
                'volume_trend': 0.15,
                'bollinger': 0.10,
                'support_resistance': 0.10
            },
            'rsi_periods': [14, 21],
            'ma_periods': [20, 50, 200],
            'macd_params': {'fast': 12, 'slow': 26, 'signal': 9}
        }

    def _get_cache_key(self, source: str, params: str = "", backtest_date: str = None) -> str:
        cache_suffix = f"_{backtest_date}" if backtest_date else ""
        return hashlib.md5(f"tech_{source}_{params}{cache_suffix}".encode()).hexdigest()

    def _get_cached_data(self, cache_key: str) -> Optional[any]:
        if cache_key in self.cache:
            cached = self.cache[cache_key]
            if not cached.is_expired():
                return cached.data
            else:
                del self.cache[cache_key]
        return None

    def _cache_data(self, cache_key: str, data: any, ttl_minutes: int = None):
        ttl = ttl_minutes or self.config['cache_ttl_minutes']
        self.cache[cache_key] = CachedTechData(data, datetime.now(), ttl)

    # ===== KEY MODIFICATION: Added backtest_date parameter =====
    async def fetch_nifty_data(self, backtest_date: str = None) -> pd.DataFrame:
        """Fetch Nifty 50 price data with historical date constraint"""
        cache_key = self._get_cache_key("nifty_price_data", backtest_date=backtest_date)
        cached_result = self._get_cached_data(cache_key)

        if cached_result is not None:
            print(f"📊 Using cached Nifty data for {backtest_date or 'current'}")
            return cached_result

        print(f"📊 Fetching Nifty 50 data for {backtest_date or 'current'}...")

        for ticker in self.nifty_tickers:
            try:
                nifty = yf.Ticker(ticker)

                # HISTORICAL MODIFICATION
                if backtest_date:
                    end_date = pd.to_datetime(backtest_date)
                    start_date = end_date - pd.Timedelta(days=self.config['lookback_days'])
                    hist = nifty.history(
                        start=start_date.strftime('%Y-%m-%d'),
                        end=end_date.strftime('%Y-%m-%d'),
                        interval="1d"
                    )
                else:
                    hist = nifty.history(period=f"{self.config['lookback_days']}d", interval="1d")

                if not hist.empty and len(hist) >= 50:
                    print(f"✅ Fetched {len(hist)} days of data from {ticker}")
                    self._cache_data(cache_key, hist)
                    return hist

            except Exception as e:
                print(f"Failed to fetch from {ticker}: {e}")
                continue

        raise ValueError(f"Unable to fetch Nifty 50 data for {backtest_date or 'current date'}")

    def calculate_technical_indicators(self, df: pd.DataFrame) -> Dict:
        """Calculate comprehensive technical indicators"""
        indicators = {}

        # Moving Averages
        indicators['moving_averages'] = self._calculate_moving_averages(df)

        # RSI Analysis
        indicators['rsi_analysis'] = self._calculate_rsi_analysis(df)

        # MACD Analysis
        indicators['macd_analysis'] = self._calculate_macd_analysis(df)

        # Volume Analysis
        indicators['volume_analysis'] = self._calculate_volume_analysis(df)

        # Bollinger Bands
        indicators['bollinger_bands'] = self._calculate_bollinger_bands(df)

        # Support/Resistance
        indicators['support_resistance'] = self._calculate_support_resistance(df)

        return indicators

    def _calculate_moving_averages(self, df: pd.DataFrame) -> Dict:
        """Calculate moving averages and trend analysis"""
        ma_data = {}
        current_price = df['Close'].iloc[-1]

        for period in self.config['ma_periods']:
            ma = df['Close'].rolling(window=period).mean()
            ma_data[f'ma_{period}'] = {
                'value': float(ma.iloc[-1]),
                'price_vs_ma_pct': float((current_price - ma.iloc[-1]) / ma.iloc[-1] * 100),
                'trend': 'above' if current_price > ma.iloc[-1] else 'below'
            }

        above_count = sum(1 for key, data in ma_data.items() if data['trend'] == 'above')
        ma_trend_score = (above_count / len(self.config['ma_periods']) - 0.5) * 2

        return {
            'individual_mas': ma_data,
            'trend_score': float(ma_trend_score),
            'overall_trend': 'bullish' if ma_trend_score > 0.2 else 'bearish' if ma_trend_score < -0.2 else 'neutral'
        }

    def _calculate_rsi_analysis(self, df: pd.DataFrame) -> Dict:
        """Calculate RSI analysis"""
        period = 14
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))

        current_rsi = rsi.iloc[-1]

        return {
            'rsi_value': float(current_rsi),
            'rsi_level': self._classify_rsi_level(current_rsi),
            'rsi_signal': self._get_rsi_signal(current_rsi)
        }

    def _calculate_macd_analysis(self, df: pd.DataFrame) -> Dict:
        """Calculate MACD analysis"""
        params = self.config['macd_params']

        ema_fast = df['Close'].ewm(span=params['fast']).mean()
        ema_slow = df['Close'].ewm(span=params['slow']).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=params['signal']).mean()

        current_macd = macd_line.iloc[-1]
        current_signal = signal_line.iloc[-1]

        return {
            'macd_line': float(current_macd),
            'signal_line': float(current_signal),
            'crossover_status': 'bullish' if current_macd > current_signal else 'bearish'
        }

    def _calculate_volume_analysis(self, df: pd.DataFrame) -> Dict:
        """Analyze volume patterns"""
        volume = df['Volume']
        vol_ma_20 = volume.rolling(window=20).mean()

        current_volume = volume.iloc[-1]
        avg_volume = vol_ma_20.iloc[-1]
        volume_ratio = current_volume / avg_volume

        return {
            'current_volume': float(current_volume),
            'volume_ratio': float(volume_ratio),
            'volume_trend': 'high' if volume_ratio > 1.5 else 'normal' if volume_ratio > 0.8 else 'low'
        }

    def _calculate_bollinger_bands(self, df: pd.DataFrame) -> Dict:
        """Calculate Bollinger Bands"""
        period = 20
        std_dev = 2

        ma = df['Close'].rolling(window=period).mean()
        std = df['Close'].rolling(window=period).std()

        upper_band = ma + (std * std_dev)
        lower_band = ma - (std * std_dev)

        current_price = df['Close'].iloc[-1]
        bb_position = (current_price - lower_band.iloc[-1]) / (upper_band.iloc[-1] - lower_band.iloc[-1])

        return {
            'bb_position': float(bb_position),
            'price_position': 'above_upper' if current_price > upper_band.iloc[-1] else 'below_lower' if current_price <
                                                                                                         lower_band.iloc[
                                                                                                             -1] else 'within_bands'
        }

    def _calculate_support_resistance(self, df: pd.DataFrame) -> Dict:
        """Calculate support and resistance levels"""
        high_prices = df['High'].tail(50)
        low_prices = df['Low'].tail(50)
        current_price = df['Close'].iloc[-1]

        resistance_levels = []
        support_levels = []

        # Simple S/R calculation
        for i in range(2, len(high_prices) - 2):
            if (high_prices.iloc[i] > high_prices.iloc[i - 1] and
                    high_prices.iloc[i] > high_prices.iloc[i + 1]):
                resistance_levels.append(high_prices.iloc[i])

        for i in range(2, len(low_prices) - 2):
            if (low_prices.iloc[i] < low_prices.iloc[i - 1] and
                    low_prices.iloc[i] < low_prices.iloc[i + 1]):
                support_levels.append(low_prices.iloc[i])

        nearest_resistance = next((r for r in sorted(resistance_levels, reverse=True) if r > current_price), None)
        nearest_support = next((s for s in sorted(support_levels, reverse=True) if s < current_price), None)

        return {
            'nearest_resistance': float(nearest_resistance) if nearest_resistance else None,
            'nearest_support': float(nearest_support) if nearest_support else None
        }

    def _classify_rsi_level(self, rsi_value: float) -> str:
        if rsi_value >= 70:
            return "overbought"
        elif rsi_value <= 30:
            return "oversold"
        else:
            return "neutral"

    def _get_rsi_signal(self, rsi_value: float) -> str:
        if rsi_value >= 70:
            return "sell_signal"
        elif rsi_value <= 30:
            return "buy_signal"
        else:
            return "neutral"

    def calculate_composite_sentiment(self, indicators: Dict) -> Dict:
        """Calculate composite technical sentiment"""
        scores = {}
        weights = self.config['technical_weights']

        # MA Score
        ma_score = max(-1.0, min(1.0, indicators['moving_averages']['trend_score']))
        scores['trend_mas'] = ma_score

        # RSI Score
        rsi_value = indicators['rsi_analysis']['rsi_value']
        if rsi_value >= 70:
            rsi_score = -0.5
        elif rsi_value >= 60:
            rsi_score = 0.5
        elif rsi_value <= 30:
            rsi_score = 0.5
        elif rsi_value <= 40:
            rsi_score = -0.5
        else:
            rsi_score = 0.0
        scores['momentum_rsi'] = rsi_score

        # MACD Score
        macd_status = indicators['macd_analysis']['crossover_status']
        macd_score = 0.4 if macd_status == 'bullish' else -0.4
        scores['trend_macd'] = macd_score

        # Volume Score
        vol_trend = indicators['volume_analysis']['volume_trend']
        if vol_trend == 'high':
            vol_score = 0.3
        elif vol_trend == 'low':
            vol_score = -0.3
        else:
            vol_score = 0.0
        scores['volume_trend'] = vol_score

        # Bollinger Score
        bb_position = indicators['bollinger_bands']['bb_position']
        bb_score = (bb_position - 0.5) * 0.4
        scores['bollinger'] = bb_score

        # S/R Score
        sr_score = 0.0  # Simplified
        scores['support_resistance'] = sr_score

        # Calculate weighted composite
        composite_score = sum(scores[key] * weights[key] for key in scores.keys())

        # Calculate confidence
        signal_consistency = self._calculate_signal_consistency(scores)

        return {
            'composite_score': float(composite_score),
            'signal_consistency': float(signal_consistency),
            'individual_scores': scores
        }

    def _calculate_signal_consistency(self, scores: Dict) -> float:
        """Calculate signal consistency for confidence"""
        score_values = list(scores.values())

        positive_signals = sum(1 for score in score_values if score > 0.1)
        negative_signals = sum(1 for score in score_values if score < -0.1)
        total_signals = len(score_values)

        if positive_signals >= total_signals * 0.7:
            return 0.9
        elif negative_signals >= total_signals * 0.7:
            return 0.9
        elif positive_signals >= total_signals * 0.5:
            return 0.7
        elif negative_signals >= total_signals * 0.5:
            return 0.7
        else:
            return 0.5

    # ===== MAIN MODIFIED FUNCTION =====
    async def analyze_technical_sentiment(self, backtest_date: str = None) -> Dict:
        """
        Main analysis function with historical date support
        """
        print(f"📈 Analyzing Nifty 50 Technical Sentiment for {backtest_date or 'current'}...")
        start_time = datetime.now()

        try:
            # Fetch data with date constraint
            nifty_data = await self.fetch_nifty_data(backtest_date)

            if nifty_data.empty:
                return self._create_error_result("No Nifty 50 data available")

            # Calculate indicators
            indicators = self.calculate_technical_indicators(nifty_data)

            # Calculate sentiment
            sentiment_analysis = self.calculate_composite_sentiment(indicators)

            execution_time = (datetime.now() - start_time).total_seconds()

            # Build result
            result = {
                'component_sentiment': sentiment_analysis['composite_score'],
                'component_confidence': sentiment_analysis['signal_consistency'],
                'component_weight': 0.30,
                'weighted_contribution': sentiment_analysis['composite_score'] * 0.30,

                'sub_indicators': indicators,
                'market_context': {
                    'current_price': float(nifty_data['Close'].iloc[-1]),
                    'daily_change_pct': float(
                        (nifty_data['Close'].iloc[-1] - nifty_data['Close'].iloc[-2]) / nifty_data['Close'].iloc[
                            -2] * 100),
                    'data_points': len(nifty_data),
                    'backtest_date': backtest_date or 'real_time'
                },

                'execution_time_seconds': execution_time,
                'kpi_name': 'Technical_Analysis',
                'analysis_timestamp': datetime.now().isoformat()
            }

            print(f"✅ Technical Analysis completed: {result['component_sentiment']:.3f}")
            return result

        except Exception as e:
            print(f"❌ Technical analysis failed: {e}")
            return self._create_error_result(f"Analysis exception: {e}")

    def _create_error_result(self, error_message: str) -> Dict:
        return {
            'component_sentiment': 0.0,
            'component_confidence': 0.4,
            'component_weight': 0.30 * 0.5,
            'error': error_message,
            'analysis_timestamp': datetime.now().isoformat()
        }