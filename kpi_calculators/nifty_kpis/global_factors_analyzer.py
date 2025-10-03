# global_factors_analyzer.py
# HISTORICAL VERSION for backtesting - Global Factors Impact Analysis
# Modified: Added backtest_date parameter for historical analysis

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import asyncio
from typing import Dict, Optional, List
import warnings

warnings.filterwarnings('ignore')


class GlobalFactorsAnalyzer:
    """
    HISTORICAL VERSION - Global Factors Impact Analysis for Nifty 50
    - Modified for backtesting with historical date constraints
    - US markets, DXY, crude oil impact analysis
    - 5% weight in NIFTY composite sentiment (lower weight due to complexity)
    """

    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        self.cache = {}
        print("Global Factors Analyzer (HISTORICAL) initialized")

    def _default_config(self) -> Dict:
        return {
            'lookback_days': 60,  # 2 months for global correlation
            'global_tickers': {
                'us_market': '^GSPC',  # S&P 500
                'us_tech': '^IXIC',  # NASDAQ
                'dollar_index': 'DX-Y.NYB',  # DXY
                'crude_oil': 'CL=F',  # Crude Oil Futures
                'vix': '^VIX',  # VIX Fear Index
                'treasury_10y': '^TNX'  # 10Y Treasury
            },
            'factor_weights': {
                'us_market_correlation': 0.35,
                'dollar_strength': 0.25,
                'oil_price_impact': 0.20,
                'global_risk_sentiment': 0.20
            },
            'correlation_threshold': 0.3
        }

    # ===== KEY MODIFICATION: Added backtest_date parameter =====
    async def fetch_global_data(self, backtest_date: str = None) -> Dict[str, pd.DataFrame]:
        """
        Fetch global market data for factor analysis
        MODIFIED: Added historical date constraint
        """
        print(f"🌍 Fetching global factors data for {backtest_date or 'current'}")

        global_data = {}

        # Date range setup
        if backtest_date:
            end_date = pd.to_datetime(backtest_date)
            start_date = end_date - pd.Timedelta(days=self.config['lookback_days'])
            print(f"  📅 Historical range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")

        for factor_name, ticker in self.config['global_tickers'].items():
            try:
                print(f"  📊 Fetching {factor_name} ({ticker})...")

                factor_ticker = yf.Ticker(ticker)

                # HISTORICAL MODIFICATION
                if backtest_date:
                    hist = factor_ticker.history(
                        start=start_date.strftime('%Y-%m-%d'),
                        end=end_date.strftime('%Y-%m-%d'),
                        interval="1d"
                    )
                else:
                    hist = factor_ticker.history(period=f"{self.config['lookback_days']}d", interval="1d")

                if not hist.empty:
                    global_data[factor_name] = hist
                    print(f"    ✅ {factor_name}: {len(hist)} days")
                else:
                    print(f"    ⚠️ {factor_name}: No data")

            except Exception as e:
                print(f"    ❌ {factor_name}: {e}")
                continue

        # Also fetch Nifty data for correlation analysis
        try:
            nifty = yf.Ticker("^NSEI")

            if backtest_date:
                nifty_hist = nifty.history(
                    start=start_date.strftime('%Y-%m-%d'),
                    end=end_date.strftime('%Y-%m-%d'),
                    interval="1d"
                )
            else:
                nifty_hist = nifty.history(period=f"{self.config['lookback_days']}d", interval="1d")

            if not nifty_hist.empty:
                global_data['nifty_50'] = nifty_hist
                print(f"  ✅ Nifty 50: {len(nifty_hist)} days")

        except Exception as e:
            print(f"  ❌ Nifty 50: {e}")

        print(f"✅ Fetched {len(global_data)} global datasets")
        return global_data

    def analyze_us_market_correlation(self, global_data: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze correlation with US markets"""

        if 'nifty_50' not in global_data or 'us_market' not in global_data:
            return {'correlation': 0.0, 'strength': 'insufficient_data'}

        # Calculate returns
        nifty_returns = global_data['nifty_50']['Close'].pct_change().dropna()
        sp500_returns = global_data['us_market']['Close'].pct_change().dropna()

        # Align data
        common_dates = nifty_returns.index.intersection(sp500_returns.index)
        if len(common_dates) < 10:
            return {'correlation': 0.0, 'strength': 'insufficient_overlap'}

        nifty_aligned = nifty_returns.loc[common_dates]
        sp500_aligned = sp500_returns.loc[common_dates]

        # Calculate correlation
        correlation = nifty_aligned.corr(sp500_aligned)

        # Recent momentum alignment
        recent_nifty = nifty_returns.tail(5).mean()
        recent_sp500 = sp500_returns.tail(5).mean()
        momentum_alignment = 1.0 if (recent_nifty > 0) == (recent_sp500 > 0) else -0.5

        return {
            'correlation': float(correlation) if not np.isnan(correlation) else 0.0,
            'recent_momentum_alignment': float(momentum_alignment),
            'strength': 'strong' if abs(correlation) > 0.5 else 'moderate' if abs(correlation) > 0.3 else 'weak',
            'common_periods': len(common_dates)
        }

    def analyze_dollar_strength_impact(self, global_data: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze USD strength impact on Nifty"""

        if 'dollar_index' not in global_data:
            return {'impact_score': 0.0, 'trend': 'unknown'}

        # DXY analysis
        dxy_data = global_data['dollar_index']
        dxy_returns = dxy_data['Close'].pct_change().dropna()

        # Recent DXY trend
        recent_dxy_change = (dxy_data['Close'].iloc[-1] - dxy_data['Close'].iloc[-10]) / dxy_data['Close'].iloc[-10]

        # Strong USD typically negative for emerging markets like India
        if recent_dxy_change > 0.02:  # >2% USD strength
            impact_score = -0.6
            trend = 'strong_dollar_negative'
        elif recent_dxy_change < -0.02:  # USD weakness
            impact_score = 0.6
            trend = 'weak_dollar_positive'
        else:
            impact_score = -recent_dxy_change * 10  # Linear scaling
            trend = 'neutral'

        return {
            'impact_score': float(np.clip(impact_score, -1.0, 1.0)),
            'dxy_change_pct': float(recent_dxy_change * 100),
            'trend': trend,
            'volatility': float(dxy_returns.std() * np.sqrt(252)) if len(dxy_returns) > 5 else 0.2
        }

    def analyze_oil_price_impact(self, global_data: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze crude oil price impact"""

        if 'crude_oil' not in global_data:
            return {'impact_score': 0.0, 'trend': 'unknown'}

        oil_data = global_data['crude_oil']
        oil_returns = oil_data['Close'].pct_change().dropna()

        # Recent oil price change
        recent_oil_change = (oil_data['Close'].iloc[-1] - oil_data['Close'].iloc[-20]) / oil_data['Close'].iloc[-20]

        # High oil prices typically negative for India (oil importer)
        if recent_oil_change > 0.1:  # >10% oil price increase
            impact_score = -0.5
            trend = 'high_oil_negative'
        elif recent_oil_change < -0.1:  # Oil price decline
            impact_score = 0.5
            trend = 'low_oil_positive'
        else:
            impact_score = -recent_oil_change * 2  # Moderate scaling
            trend = 'neutral'

        return {
            'impact_score': float(np.clip(impact_score, -1.0, 1.0)),
            'oil_change_pct': float(recent_oil_change * 100),
            'trend': trend,
            'current_level': float(oil_data['Close'].iloc[-1])
        }

    def analyze_global_risk_sentiment(self, global_data: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze global risk sentiment via VIX"""

        if 'vix' not in global_data:
            return {'risk_score': 0.0, 'regime': 'unknown'}

        vix_data = global_data['vix']
        current_vix = vix_data['Close'].iloc[-1]

        # VIX interpretation for global sentiment
        if current_vix > 30:
            risk_score = -0.7  # High fear, negative for equities
            regime = 'high_fear'
        elif current_vix > 20:
            risk_score = -0.3  # Elevated uncertainty
            regime = 'elevated_uncertainty'
        elif current_vix < 15:
            risk_score = 0.4  # Low fear, positive for risk assets
            regime = 'complacency'
        else:
            risk_score = 0.1  # Normal regime
            regime = 'normal'

        # VIX trend
        vix_trend = (current_vix - vix_data['Close'].iloc[-5]) / vix_data['Close'].iloc[-5]

        return {
            'risk_score': float(risk_score),
            'current_vix': float(current_vix),
            'vix_trend': float(vix_trend),
            'regime': regime
        }

    def calculate_global_factors_sentiment(self, factor_analyses: Dict) -> Dict:
        """Calculate composite global factors sentiment"""

        weights = self.config['factor_weights']

        # Extract component scores
        us_correlation_score = factor_analyses.get('us_market', {}).get('recent_momentum_alignment', 0.0)
        dollar_score = factor_analyses.get('dollar_strength', {}).get('impact_score', 0.0)
        oil_score = factor_analyses.get('oil_impact', {}).get('impact_score', 0.0)
        risk_score = factor_analyses.get('global_risk', {}).get('risk_score', 0.0)

        # Weighted composite
        composite_score = (
                us_correlation_score * weights['us_market_correlation'] +
                dollar_score * weights['dollar_strength'] +
                oil_score * weights['oil_price_impact'] +
                risk_score * weights['global_risk_sentiment']
        )

        # Confidence calculation
        available_factors = sum(1 for analysis in factor_analyses.values() if analysis)
        total_factors = len(self.config['factor_weights'])
        data_completeness = available_factors / total_factors

        base_confidence = 0.7 * data_completeness

        return {
            'composite_score': float(np.clip(composite_score, -1.0, 1.0)),
            'confidence': float(base_confidence),
            'component_scores': {
                'us_market_alignment': float(us_correlation_score),
                'dollar_strength_impact': float(dollar_score),
                'oil_price_impact': float(oil_score),
                'global_risk_sentiment': float(risk_score)
            },
            'data_completeness': float(data_completeness)
        }

    # ===== MAIN MODIFIED FUNCTION =====
    async def analyze_global_factors_sentiment(self, backtest_date: str = None) -> Dict:
        """
        Main global factors sentiment analysis with historical support
        """
        print(f"🌍 Analyzing Global Factors Sentiment for {backtest_date or 'current'}...")
        start_time = datetime.now()

        try:
            # Fetch global data with date constraint
            global_data = await self.fetch_global_data(backtest_date)

            # Analyze individual factors
            factor_analyses = {}

            # US Market Correlation
            factor_analyses['us_market'] = self.analyze_us_market_correlation(global_data)

            # Dollar Strength Impact
            factor_analyses['dollar_strength'] = self.analyze_dollar_strength_impact(global_data)

            # Oil Price Impact
            factor_analyses['oil_impact'] = self.analyze_oil_price_impact(global_data)

            # Global Risk Sentiment
            factor_analyses['global_risk'] = self.analyze_global_risk_sentiment(global_data)

            # Calculate composite sentiment
            sentiment_analysis = self.calculate_global_factors_sentiment(factor_analyses)

            execution_time = (datetime.now() - start_time).total_seconds()

            # Build comprehensive result
            result = {
                'component_sentiment': sentiment_analysis['composite_score'],
                'component_confidence': sentiment_analysis['confidence'],
                'component_weight': 0.05,  # 5% weight in NIFTY composite
                'weighted_contribution': sentiment_analysis['composite_score'] * 0.05,

                'factor_analysis': {
                    'us_market_correlation': factor_analyses['us_market'],
                    'dollar_strength_impact': factor_analyses['dollar_strength'],
                    'oil_price_impact': factor_analyses['oil_impact'],
                    'global_risk_sentiment': factor_analyses['global_risk']
                },

                'market_context': {
                    'data_sources': len(global_data),
                    'lookback_period_days': self.config['lookback_days'],
                    'data_completeness': sentiment_analysis['data_completeness'],
                    'backtest_date': backtest_date or 'real_time'
                },

                'component_scores': sentiment_analysis['component_scores'],

                'execution_time_seconds': execution_time,
                'kpi_name': 'Global_Factors',
                'analysis_timestamp': datetime.now().isoformat()
            }

            print(f"✅ Global Factors Analysis completed: {result['component_sentiment']:.3f}")
            print(f"🌍 Data completeness: {sentiment_analysis['data_completeness']:.1%}")

            return result

        except Exception as e:
            print(f"❌ Global factors analysis failed: {e}")
            return self._create_error_result(f"Global factors exception: {e}")

    def _create_error_result(self, error_message: str) -> Dict:
        """Create error result with neutral sentiment"""
        return {
            'component_sentiment': 0.0,
            'component_confidence': 0.3,  # Lower confidence for global factors
            'component_weight': 0.05 * 0.5,  # Reduced weight for error
            'error': error_message,
            'kpi_name': 'Global_Factors',
            'analysis_timestamp': datetime.now().isoformat()
        }


# Test function
async def test_global_factors_analyzer():
    """Test the global factors analyzer with historical dates"""
    analyzer = GlobalFactorsAnalyzer()

    test_dates = [
        "2023-03-31",  # Q1
        "2023-09-30",  # Q3
        "2023-12-31"  # Q4
    ]

    print("🧪 Testing Global Factors Analyzer")
    print("=" * 40)

    for date in test_dates:
        try:
            result = await analyzer.analyze_global_factors_sentiment(date)
            print(f"\n📅 {date}:")
            print(f"   Sentiment: {result.get('component_sentiment', 0):.3f}")
            print(f"   Confidence: {result.get('component_confidence', 0):.1%}")
            print(f"   Data Sources: {result.get('market_context', {}).get('data_sources', 0)}")
        except Exception as e:
            print(f"❌ {date} failed: {e}")


if __name__ == "__main__":
    asyncio.run(test_global_factors_analyzer())