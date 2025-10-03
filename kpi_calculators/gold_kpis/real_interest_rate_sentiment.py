# real_interest_rate_sentiment.py
# HISTORICAL VERSION for backtesting - Real Interest Rates Impact on Gold
# Modified: Added backtest_date parameter for historical analysis

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import asyncio
from typing import Dict, Optional
import warnings

warnings.filterwarnings('ignore')


class RealRateSentimentScorer:
    """
    HISTORICAL VERSION - Real Interest Rates Sentiment Analysis for Gold
    - Modified for backtesting with historical date constraints
    - Real interest rates are primary driver of gold prices
    - 25% weight in Gold composite sentiment
    """

    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        self.cache = {}
        print("Real Interest Rate Sentiment Scorer (HISTORICAL) initialized")

    def _default_config(self) -> Dict:
        return {
            'lookback_days': 730,  # 2 years for rates analysis
            'rate_data_sources': {
                'treasury_10y': '^TNX',  # US 10Y Treasury
                'treasury_5y': '^FVX',  # US 5Y Treasury
                'treasury_2y': '^IRX',  # US 2Y Treasury
                'tips_10y': 'DFII',  # 10Y TIPS (real rates proxy)
                'breakeven_inflation': None  # Will calculate from nominal - TIPS
            },
            'real_rate_weights': {
                'current_real_rate_level': 0.40,  # Current real rate level
                'real_rate_trend': 0.35,  # Direction of real rates
                'inflation_expectations': 0.25  # Inflation expectations trend
            },
            'rate_thresholds': {
                'very_negative': -3.0,  # Very negative real rates = very bullish gold
                'negative': -1.0,  # Negative real rates = bullish gold
                'neutral': 1.0,  # Low positive real rates = neutral
                'positive': 2.5,  # Positive real rates = bearish gold
                'very_positive': 4.0  # Very positive real rates = very bearish gold
            }
        }

    # ===== KEY MODIFICATION: Added backtest_date parameter =====
    async def fetch_rate_data(self, backtest_date: str = None) -> Dict[str, pd.DataFrame]:
        """
        Fetch interest rate data for real rates calculation
        MODIFIED: Added historical date constraint
        """
        print(f"📈 Fetching interest rate data for {backtest_date or 'current'}")

        rate_data = {}

        # Date range setup
        if backtest_date:
            end_date = pd.to_datetime(backtest_date)
            start_date = end_date - pd.Timedelta(days=self.config['lookback_days'])
            print(f"  📅 Historical range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")

        for rate_name, ticker in self.config['rate_data_sources'].items():
            if ticker is None:  # Skip calculated fields
                continue

            try:
                print(f"  📊 Fetching {rate_name} ({ticker})...")

                rate_ticker = yf.Ticker(ticker)

                # HISTORICAL MODIFICATION
                if backtest_date:
                    hist = rate_ticker.history(
                        start=start_date.strftime('%Y-%m-%d'),
                        end=end_date.strftime('%Y-%m-%d'),
                        interval="1d"
                    )
                else:
                    hist = rate_ticker.history(period=f"{self.config['lookback_days']}d", interval="1d")

                if not hist.empty:
                    rate_data[rate_name] = hist
                    print(f"    ✅ {rate_name}: {len(hist)} days")
                else:
                    print(f"    ⚠️ {rate_name}: No data")

            except Exception as e:
                print(f"    ❌ {rate_name}: {e}")
                continue

        print(f"✅ Fetched {len(rate_data)} rate datasets")
        return rate_data

    def calculate_real_interest_rates(self, rate_data: Dict[str, pd.DataFrame]) -> Dict:
        """Calculate real interest rates from nominal rates and inflation expectations"""

        # Primary method: Use TIPS if available
        if 'tips_10y' in rate_data and not rate_data['tips_10y'].empty:
            tips_data = rate_data['tips_10y']['Close']
            current_real_rate = tips_data.iloc[-1]

            # TIPS trend over last 3 months
            real_rate_trend = (current_real_rate - tips_data.iloc[-63]) if len(tips_data) >= 63 else 0

            print(f"  📊 Using TIPS data for real rates: {current_real_rate:.2f}%")

            return {
                'current_real_rate': float(current_real_rate),
                'real_rate_trend_3m': float(real_rate_trend),
                'calculation_method': 'TIPS_direct',
                'data_quality': 'high'
            }

        # Fallback method: Estimate from nominal rates and assumed inflation
        elif 'treasury_10y' in rate_data and not rate_data['treasury_10y'].empty:
            nominal_10y = rate_data['treasury_10y']['Close']
            current_nominal = nominal_10y.iloc[-1]

            # Estimate inflation expectations (simplified approach)
            # Use historical inflation proxy or assume based on rate levels
            if current_nominal > 4.0:
                estimated_inflation = 2.5  # Higher inflation expectations
            elif current_nominal > 2.0:
                estimated_inflation = 2.0  # Normal inflation expectations
            else:
                estimated_inflation = 1.5  # Lower inflation expectations

            # Calculate real rate
            estimated_real_rate = current_nominal - estimated_inflation

            # Real rate trend
            past_nominal = nominal_10y.iloc[-63] if len(nominal_10y) >= 63 else current_nominal
            real_rate_trend = estimated_real_rate - (past_nominal - estimated_inflation)

            print(
                f"  📊 Estimated real rates from nominal: {estimated_real_rate:.2f}% (Nominal: {current_nominal:.2f}%, Est. Inflation: {estimated_inflation:.2f}%)")

            return {
                'current_real_rate': float(estimated_real_rate),
                'real_rate_trend_3m': float(real_rate_trend),
                'nominal_rate': float(current_nominal),
                'estimated_inflation': float(estimated_inflation),
                'calculation_method': 'nominal_minus_inflation_estimate',
                'data_quality': 'medium'
            }

        else:
            # No rate data available - return neutral
            print(f"  ⚠️ No rate data available for real rates calculation")
            return {
                'current_real_rate': 0.0,
                'real_rate_trend_3m': 0.0,
                'calculation_method': 'no_data',
                'data_quality': 'low'
            }

    def analyze_real_rate_level_sentiment(self, real_rate_data: Dict) -> Dict:
        """Analyze current real rate level impact on gold"""

        current_real_rate = real_rate_data['current_real_rate']
        thresholds = self.config['rate_thresholds']

        # Real rate level sentiment for gold
        # Lower/negative real rates = more bullish for gold (no opportunity cost)
        # Higher/positive real rates = more bearish for gold (opportunity cost)

        if current_real_rate <= thresholds['very_negative']:
            level_sentiment = 0.8  # Very bullish for gold
            level_description = 'very_negative_very_bullish'
        elif current_real_rate <= thresholds['negative']:
            level_sentiment = 0.6  # Bullish for gold
            level_description = 'negative_bullish'
        elif current_real_rate <= thresholds['neutral']:
            level_sentiment = 0.2  # Mildly bullish for gold
            level_description = 'low_positive_mildly_bullish'
        elif current_real_rate <= thresholds['positive']:
            level_sentiment = -0.3  # Bearish for gold
            level_description = 'positive_bearish'
        else:
            level_sentiment = -0.7  # Very bearish for gold
            level_description = 'very_positive_very_bearish'

        return {
            'current_real_rate_pct': float(current_real_rate),
            'level_sentiment': float(level_sentiment),
            'level_description': level_description,
            'interpretation': self._interpret_real_rate_level(current_real_rate)
        }

    def analyze_real_rate_trend_sentiment(self, real_rate_data: Dict) -> Dict:
        """Analyze real rate trend impact on gold"""

        real_rate_trend = real_rate_data['real_rate_trend_3m']

        # Real rate trend sentiment
        # Falling real rates = bullish for gold
        # Rising real rates = bearish for gold

        if real_rate_trend < -0.5:  # Falling significantly
            trend_sentiment = 0.6
            trend_description = 'falling_significantly_bullish'
        elif real_rate_trend < -0.2:  # Falling moderately
            trend_sentiment = 0.3
            trend_description = 'falling_moderately_bullish'
        elif real_rate_trend > 0.5:  # Rising significantly
            trend_sentiment = -0.6
            trend_description = 'rising_significantly_bearish'
        elif real_rate_trend > 0.2:  # Rising moderately
            trend_sentiment = -0.3
            trend_description = 'rising_moderately_bearish'
        else:  # Stable
            trend_sentiment = 0.0
            trend_description = 'stable_neutral'

        return {
            'real_rate_trend_3m': float(real_rate_trend),
            'trend_sentiment': float(trend_sentiment),
            'trend_description': trend_description
        }

    def analyze_inflation_expectations(self, rate_data: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze inflation expectations impact"""

        # Try to extract inflation expectations from yield curve shape
        if 'treasury_2y' in rate_data and 'treasury_10y' in rate_data:
            y2 = rate_data['treasury_2y']['Close'].iloc[-1]
            y10 = rate_data['treasury_10y']['Close'].iloc[-1]

            yield_curve_spread = y10 - y2

            # Yield curve interpretation for inflation expectations
            if yield_curve_spread > 2.0:
                inflation_sentiment = 0.4  # Steep curve suggests growth/inflation = bullish gold
                inflation_description = 'rising_inflation_expectations'
            elif yield_curve_spread > 0.5:
                inflation_sentiment = 0.2  # Normal curve
                inflation_description = 'stable_inflation_expectations'
            elif yield_curve_spread < -0.5:
                inflation_sentiment = -0.3  # Inverted curve = disinflation fears = bearish gold initially
                inflation_description = 'falling_inflation_expectations'
            else:
                inflation_sentiment = 0.0  # Flat curve
                inflation_description = 'uncertain_inflation_expectations'

            return {
                'yield_curve_spread': float(yield_curve_spread),
                'inflation_sentiment': float(inflation_sentiment),
                'inflation_description': inflation_description
            }

        else:
            return {
                'inflation_sentiment': 0.0,
                'inflation_description': 'insufficient_data'
            }

    def _interpret_real_rate_level(self, real_rate: float) -> str:
        """Interpret real rate level in plain language"""

        if real_rate <= -2.0:
            return f"🟢 VERY BULLISH for Gold - Deeply negative real rates ({real_rate:.1f}%)"
        elif real_rate <= -1.0:
            return f"🟢 BULLISH for Gold - Negative real rates ({real_rate:.1f}%)"
        elif real_rate <= 1.0:
            return f"🟡 NEUTRAL for Gold - Low positive real rates ({real_rate:.1f}%)"
        elif real_rate <= 2.5:
            return f"🔴 BEARISH for Gold - Positive real rates ({real_rate:.1f}%)"
        else:
            return f"🔴 VERY BEARISH for Gold - High positive real rates ({real_rate:.1f}%)"

    def calculate_real_rates_sentiment_composite(self, rate_analyses: Dict) -> Dict:
        """Calculate composite real rates sentiment"""

        weights = self.config['real_rate_weights']

        # Extract component scores
        level_sentiment = rate_analyses['level_analysis']['level_sentiment']
        trend_sentiment = rate_analyses['trend_analysis']['trend_sentiment']
        inflation_sentiment = rate_analyses['inflation_analysis']['inflation_sentiment']

        # Weighted composite
        composite_score = (
                level_sentiment * weights['current_real_rate_level'] +
                trend_sentiment * weights['real_rate_trend'] +
                inflation_sentiment * weights['inflation_expectations']
        )

        # Confidence based on data quality
        data_quality = rate_analyses.get('real_rate_data', {}).get('data_quality', 'low')

        if data_quality == 'high':
            confidence = 0.85  # TIPS data available
        elif data_quality == 'medium':
            confidence = 0.75  # Estimated from nominal rates
        else:
            confidence = 0.50  # Limited data

        return {
            'composite_score': float(np.clip(composite_score, -1.0, 1.0)),
            'confidence': float(confidence),
            'component_scores': {
                'real_rate_level': float(level_sentiment),
                'real_rate_trend': float(trend_sentiment),
                'inflation_expectations': float(inflation_sentiment)
            }
        }

    # ===== MAIN MODIFIED FUNCTION =====
    async def analyze_real_rates_sentiment(self, backtest_date: str = None) -> Dict:
        """
        Main real interest rates sentiment analysis with historical support
        """
        print(f"📈 Analyzing Real Interest Rates Sentiment for Gold - {backtest_date or 'current'}...")
        start_time = datetime.now()

        try:
            # Fetch rate data with date constraint
            rate_data = await self.fetch_rate_data(backtest_date)

            # Calculate real interest rates
            real_rate_data = self.calculate_real_interest_rates(rate_data)

            # Analyze components
            rate_analyses = {}
            rate_analyses['real_rate_data'] = real_rate_data

            # Real Rate Level Analysis
            rate_analyses['level_analysis'] = self.analyze_real_rate_level_sentiment(real_rate_data)

            # Real Rate Trend Analysis
            rate_analyses['trend_analysis'] = self.analyze_real_rate_trend_sentiment(real_rate_data)

            # Inflation Expectations Analysis
            rate_analyses['inflation_analysis'] = self.analyze_inflation_expectations(rate_data)

            # Calculate composite sentiment
            sentiment_analysis = self.calculate_real_rates_sentiment_composite(rate_analyses)

            execution_time = (datetime.now() - start_time).total_seconds()

            # Build comprehensive result
            result = {
                'component_sentiment': sentiment_analysis['composite_score'],
                'component_confidence': sentiment_analysis['confidence'],
                'component_weight': 0.25,  # 25% weight in Gold composite
                'weighted_contribution': sentiment_analysis['composite_score'] * 0.25,

                'real_rates_analysis': {
                    'current_real_rate_pct': real_rate_data['current_real_rate'],
                    'real_rate_trend_3m': real_rate_data.get('real_rate_trend_3m', 0.0),
                    'calculation_method': real_rate_data['calculation_method'],
                    'data_quality': real_rate_data['data_quality']
                },

                'market_context': {
                    'rate_data_sources': len(rate_data),
                    'lookback_period_days': self.config['lookback_days'],
                    'primary_interpretation': rate_analyses['level_analysis']['interpretation'],
                    'backtest_date': backtest_date or 'real_time'
                },

                'component_scores': sentiment_analysis['component_scores'],

                'execution_time_seconds': execution_time,
                'kpi_name': 'Real_Interest_Rates',
                'analysis_timestamp': datetime.now().isoformat()
            }

            print(f"✅ Real Rates Analysis completed: {result['component_sentiment']:.3f}")
            print(f"📈 Current Real Rate: {real_rate_data['current_real_rate']:.2f}%")
            print(f"💡 {rate_analyses['level_analysis']['interpretation']}")

            return result

        except Exception as e:
            print(f"❌ Real rates analysis failed: {e}")
            return self._create_error_result(f"Real rates exception: {e}")

    def _create_error_result(self, error_message: str) -> Dict:
        """Create error result with neutral sentiment"""
        return {
            'component_sentiment': 0.0,
            'component_confidence': 0.4,
            'component_weight': 0.25 * 0.5,  # Reduced weight for error
            'error': error_message,
            'kpi_name': 'Real_Interest_Rates',
            'analysis_timestamp': datetime.now().isoformat()
        }


# Test function
async def test_real_rates_analyzer():
    """Test the real interest rates analyzer with historical dates"""
    analyzer = RealRateSentimentScorer()

    test_dates = [
        "2023-01-31",  # Jan 2023
        "2023-05-31",  # May 2023
        "2023-09-30"  # Sep 2023
    ]

    print("🧪 Testing Real Interest Rates Analyzer")
    print("=" * 42)

    for date in test_dates:
        try:
            result = await analyzer.analyze_real_rates_sentiment(date)
            print(f"\n📅 {date}:")
            print(f"   Sentiment: {result.get('component_sentiment', 0):.3f}")
            print(f"   Confidence: {result.get('component_confidence', 0):.1%}")
            rates_analysis = result.get('real_rates_analysis', {})
            print(f"   Real Rate: {rates_analysis.get('current_real_rate_pct', 0):.2f}%")
            print(f"   Method: {rates_analysis.get('calculation_method', 'unknown')}")
        except Exception as e:
            print(f"❌ {date} failed: {e}")


if __name__ == "__main__":
    asyncio.run(test_real_rates_analyzer())