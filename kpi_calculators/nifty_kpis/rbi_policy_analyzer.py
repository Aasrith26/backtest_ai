# rbi_policy_analyzer.py
# HISTORICAL VERSION for backtesting - RBI Policy Impact Analysis
# Modified: Added backtest_date parameter for historical analysis

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import asyncio
from typing import Dict, Optional, List
import warnings

warnings.filterwarnings('ignore')


class RBIInterestRatesAnalyzer:
    """
    HISTORICAL VERSION - RBI Policy Impact Analysis for Nifty 50
    - Modified for backtesting with historical date constraints
    - Interest rate and monetary policy impact analysis
    - 10% weight in NIFTY composite sentiment
    """

    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        self.cache = {}
        print("RBI Policy Analyzer (HISTORICAL) initialized")

    def _default_config(self) -> Dict:
        return {
            'lookback_days': 180,  # 6 months for policy cycles
            'rate_proxies': {
                'us_10y': '^TNX',  # US 10Y Treasury (global rates proxy)
                'us_2y': '^IRX',  # US 2Y Treasury
                'india_bond_etf': 'ILTB',  # iShares Core 10+ Year USD Bond ETF
                'bank_nifty': '^NSEBANK'  # Bank Nifty (rate sensitive)
            },
            'policy_weights': {
                'rate_environment': 0.40,  # Interest rate direction
                'yield_curve_shape': 0.25,  # Yield curve analysis
                'banking_sector': 0.35  # Bank performance proxy
            },
            'rate_sensitivity': {
                'high_impact_threshold': 0.25,  # 25 bps rate change
                'moderate_impact_threshold': 0.15  # 15 bps rate change
            }
        }

    # ===== KEY MODIFICATION: Added backtest_date parameter =====
    async def fetch_rate_related_data(self, backtest_date: str = None) -> Dict[str, pd.DataFrame]:
        """
        Fetch interest rate and banking data for policy analysis
        MODIFIED: Added historical date constraint
        """
        print(f"🏦 Fetching RBI policy-related data for {backtest_date or 'current'}")

        rate_data = {}

        # Date range setup
        if backtest_date:
            end_date = pd.to_datetime(backtest_date)
            start_date = end_date - pd.Timedelta(days=self.config['lookback_days'])
            print(f"  📅 Historical range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")

        for data_name, ticker in self.config['rate_proxies'].items():
            try:
                print(f"  📊 Fetching {data_name} ({ticker})...")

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
                    rate_data[data_name] = hist
                    print(f"    ✅ {data_name}: {len(hist)} days")
                else:
                    print(f"    ⚠️ {data_name}: No data")

            except Exception as e:
                print(f"    ❌ {data_name}: {e}")
                continue

        print(f"✅ Fetched {len(rate_data)} rate-related datasets")
        return rate_data

    def analyze_rate_environment(self, rate_data: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze interest rate environment impact"""

        # Use US 10Y as primary rate proxy (RBI often follows Fed trends)
        if 'us_10y' not in rate_data:
            return {'rate_sentiment': 0.0, 'trend': 'unknown', 'reason': 'no_rate_data'}

        us_10y = rate_data['us_10y']['Close']

        # Recent rate changes
        current_rate = us_10y.iloc[-1]

        # Rate changes over different periods
        rate_change_1m = (current_rate - us_10y.iloc[-21]) if len(us_10y) >= 21 else 0  # 1 month
        rate_change_3m = (current_rate - us_10y.iloc[-63]) if len(us_10y) >= 63 else 0  # 3 months

        # Rate sentiment for equities
        # Rising rates typically negative for equities (higher discount rates)
        # Falling rates typically positive for equities

        rate_sentiment = 0.0
        trend_description = ""

        if rate_change_1m > self.config['rate_sensitivity']['high_impact_threshold']:
            rate_sentiment = -0.6  # Sharp rate rise = negative for equities
            trend_description = "rising_rates_negative"
        elif rate_change_1m > self.config['rate_sensitivity']['moderate_impact_threshold']:
            rate_sentiment = -0.3  # Moderate rate rise = mildly negative
            trend_description = "moderate_rate_rise"
        elif rate_change_1m < -self.config['rate_sensitivity']['high_impact_threshold']:
            rate_sentiment = 0.6  # Sharp rate fall = positive for equities
            trend_description = "falling_rates_positive"
        elif rate_change_1m < -self.config['rate_sensitivity']['moderate_impact_threshold']:
            rate_sentiment = 0.3  # Moderate rate fall = mildly positive
            trend_description = "moderate_rate_fall"
        else:
            rate_sentiment = 0.0  # Stable rates
            trend_description = "stable_rates"

        return {
            'current_rate_level': float(current_rate),
            'rate_change_1m': float(rate_change_1m),
            'rate_change_3m': float(rate_change_3m),
            'rate_sentiment': float(rate_sentiment),
            'trend': trend_description,
            'rate_level_assessment': 'high' if current_rate > 4.0 else 'moderate' if current_rate > 2.0 else 'low'
        }

    def analyze_yield_curve_shape(self, rate_data: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze yield curve shape implications"""

        # Compare 2Y vs 10Y yields if available
        if 'us_2y' not in rate_data or 'us_10y' not in rate_data:
            return {'curve_sentiment': 0.0, 'shape': 'unknown'}

        us_2y = rate_data['us_2y']['Close'].iloc[-1]
        us_10y = rate_data['us_10y']['Close'].iloc[-1]

        # Yield curve spread (10Y - 2Y)
        curve_spread = us_10y - us_2y

        # Yield curve interpretation
        if curve_spread > 2.0:
            curve_sentiment = 0.3  # Steep curve = economic growth expected = positive
            curve_shape = "steep_positive"
        elif curve_spread > 0.5:
            curve_sentiment = 0.1  # Normal curve = stable conditions
            curve_shape = "normal"
        elif curve_spread > -0.5:
            curve_sentiment = -0.2  # Flat curve = economic uncertainty
            curve_shape = "flat_cautious"
        else:
            curve_sentiment = -0.5  # Inverted curve = recession signal = negative
            curve_shape = "inverted_negative"

        return {
            'curve_spread': float(curve_spread),
            'curve_sentiment': float(curve_sentiment),
            'shape': curve_shape,
            'us_2y_rate': float(us_2y),
            'us_10y_rate': float(us_10y)
        }

    def analyze_banking_sector_response(self, rate_data: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze banking sector performance as RBI policy proxy"""

        if 'bank_nifty' not in rate_data:
            return {'banking_sentiment': 0.0, 'performance': 'unknown'}

        bank_nifty = rate_data['bank_nifty']['Close']

        # Banking sector performance (rate-sensitive sector)
        recent_performance = (bank_nifty.iloc[-1] - bank_nifty.iloc[-21]) / bank_nifty.iloc[-21] if len(
            bank_nifty) >= 21 else 0

        # Banking sector volatility
        bank_returns = bank_nifty.pct_change().dropna()
        bank_volatility = bank_returns.std() * np.sqrt(252) if len(bank_returns) > 10 else 0.2

        # Banking sentiment interpretation
        # Strong banking performance suggests favorable rate environment
        # Weak banking performance suggests unfavorable rate environment

        if recent_performance > 0.05:  # >5% banking outperformance
            banking_sentiment = 0.4
            performance_description = "banking_outperforming"
        elif recent_performance > 0.02:  # >2% banking performance
            banking_sentiment = 0.2
            performance_description = "banking_moderate_positive"
        elif recent_performance < -0.05:  # <-5% banking underperformance
            banking_sentiment = -0.4
            performance_description = "banking_underperforming"
        elif recent_performance < -0.02:  # <-2% banking performance
            banking_sentiment = -0.2
            performance_description = "banking_moderate_negative"
        else:
            banking_sentiment = 0.0
            performance_description = "banking_neutral"

        # Adjust for volatility (high volatility reduces confidence)
        volatility_adjustment = max(0.5, min(1.0, 1 - (bank_volatility - 0.2) * 2))
        banking_sentiment *= volatility_adjustment

        return {
            'recent_performance_pct': float(recent_performance * 100),
            'banking_sentiment': float(banking_sentiment),
            'performance': performance_description,
            'volatility': float(bank_volatility),
            'volatility_adjustment': float(volatility_adjustment)
        }

    def calculate_rbi_policy_sentiment(self, policy_analyses: Dict) -> Dict:
        """Calculate composite RBI policy sentiment"""

        weights = self.config['policy_weights']

        # Extract component scores
        rate_sentiment = policy_analyses.get('rate_environment', {}).get('rate_sentiment', 0.0)
        curve_sentiment = policy_analyses.get('yield_curve', {}).get('curve_sentiment', 0.0)
        banking_sentiment = policy_analyses.get('banking_sector', {}).get('banking_sentiment', 0.0)

        # Weighted composite
        composite_score = (
                rate_sentiment * weights['rate_environment'] +
                curve_sentiment * weights['yield_curve_shape'] +
                banking_sentiment * weights['banking_sector']
        )

        # Confidence calculation
        available_components = sum(1 for analysis in policy_analyses.values() if analysis)
        total_components = len(weights)
        data_completeness = available_components / total_components

        # Base confidence adjusted for RBI policy complexity
        base_confidence = 0.6 * data_completeness  # Lower base confidence for policy analysis

        return {
            'composite_score': float(np.clip(composite_score, -1.0, 1.0)),
            'confidence': float(base_confidence),
            'component_scores': {
                'rate_environment': float(rate_sentiment),
                'yield_curve_shape': float(curve_sentiment),
                'banking_sector_response': float(banking_sentiment)
            },
            'data_completeness': float(data_completeness)
        }

    # ===== MAIN MODIFIED FUNCTION =====
    async def analyze_rbi_policy_sentiment(self, backtest_date: str = None) -> Dict:
        """
        Main RBI policy sentiment analysis with historical support
        """
        print(f"🏦 Analyzing RBI Policy Sentiment for {backtest_date or 'current'}...")
        start_time = datetime.now()

        try:
            # Fetch rate-related data with date constraint
            rate_data = await self.fetch_rate_related_data(backtest_date)

            # Analyze policy components
            policy_analyses = {}

            # Rate Environment Analysis
            policy_analyses['rate_environment'] = self.analyze_rate_environment(rate_data)

            # Yield Curve Analysis
            policy_analyses['yield_curve'] = self.analyze_yield_curve_shape(rate_data)

            # Banking Sector Analysis
            policy_analyses['banking_sector'] = self.analyze_banking_sector_response(rate_data)

            # Calculate composite sentiment
            sentiment_analysis = self.calculate_rbi_policy_sentiment(policy_analyses)

            execution_time = (datetime.now() - start_time).total_seconds()

            # Build comprehensive result
            result = {
                'component_sentiment': sentiment_analysis['composite_score'],
                'component_confidence': sentiment_analysis['confidence'],
                'component_weight': 0.10,  # 10% weight in NIFTY composite
                'weighted_contribution': sentiment_analysis['composite_score'] * 0.10,

                'policy_analysis': {
                    'rate_environment': policy_analyses.get('rate_environment', {}),
                    'yield_curve_analysis': policy_analyses.get('yield_curve', {}),
                    'banking_sector_response': policy_analyses.get('banking_sector', {})
                },

                'market_context': {
                    'data_sources': len(rate_data),
                    'lookback_period_days': self.config['lookback_days'],
                    'data_completeness': sentiment_analysis['data_completeness'],
                    'analysis_method': 'proxy_based',
                    'backtest_date': backtest_date or 'real_time'
                },

                'component_scores': sentiment_analysis['component_scores'],
                'policy_summary': self._create_policy_summary(policy_analyses),

                'execution_time_seconds': execution_time,
                'kpi_name': 'RBI_Policy_Impact',
                'analysis_timestamp': datetime.now().isoformat()
            }

            print(f"✅ RBI Policy Analysis completed: {result['component_sentiment']:.3f}")
            print(f"🏦 {result['policy_summary']}")

            return result

        except Exception as e:
            print(f"❌ RBI policy analysis failed: {e}")
            return self._create_error_result(f"RBI policy exception: {e}")

    def _create_policy_summary(self, policy_analyses: Dict) -> str:
        """Create human-readable policy summary"""

        rate_env = policy_analyses.get('rate_environment', {})
        curve = policy_analyses.get('yield_curve', {})
        banking = policy_analyses.get('banking_sector', {})

        # Rate environment summary
        rate_trend = rate_env.get('trend', 'unknown')
        curve_shape = curve.get('shape', 'unknown')
        banking_performance = banking.get('performance', 'unknown')

        if rate_trend == 'rising_rates_negative':
            summary = "🔴 Rising rate environment negative for equities"
        elif rate_trend == 'falling_rates_positive':
            summary = "🟢 Falling rate environment positive for equities"
        elif curve_shape == 'inverted_negative':
            summary = "🔴 Inverted yield curve signals economic concern"
        elif banking_performance == 'banking_outperforming':
            summary = "🟢 Banking sector strength suggests favorable policy"
        elif banking_performance == 'banking_underperforming':
            summary = "🔴 Banking sector weakness suggests policy headwinds"
        else:
            summary = "🟡 Neutral RBI policy environment"

        return summary

    def _create_error_result(self, error_message: str) -> Dict:
        """Create error result with neutral sentiment"""
        return {
            'component_sentiment': 0.0,
            'component_confidence': 0.3,  # Low confidence for policy analysis
            'component_weight': 0.10 * 0.5,  # Reduced weight for error
            'error': error_message,
            'kpi_name': 'RBI_Policy_Impact',
            'analysis_timestamp': datetime.now().isoformat()
        }


# Test function
async def test_rbi_policy_analyzer():
    """Test the RBI policy analyzer with historical dates"""
    analyzer = RBIInterestRatesAnalyzer()

    test_dates = [
        "2023-04-30",  # Apr 2023
        "2023-07-31",  # Jul 2023
        "2023-12-31"  # Dec 2023
    ]

    print("🧪 Testing RBI Policy Impact Analyzer")
    print("=" * 42)

    for date in test_dates:
        try:
            result = await analyzer.analyze_rbi_policy_sentiment(date)
            print(f"\n📅 {date}:")
            print(f"   Sentiment: {result.get('component_sentiment', 0):.3f}")
            print(f"   Confidence: {result.get('component_confidence', 0):.1%}")
            print(f"   Summary: {result.get('policy_summary', 'N/A')}")
            print(f"   Data Sources: {result.get('market_context', {}).get('data_sources', 0)}")
        except Exception as e:
            print(f"❌ {date} failed: {e}")


if __name__ == "__main__":
    asyncio.run(test_rbi_policy_analyzer())