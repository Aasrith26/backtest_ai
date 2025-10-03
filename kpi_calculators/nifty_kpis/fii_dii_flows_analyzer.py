# fii_dii_flows_analyzer.py
# HISTORICAL VERSION for backtesting - FII/DII Flows Analysis
# Modified: Added backtest_date parameter for historical analysis

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import asyncio
from typing import Dict, Optional
import warnings

warnings.filterwarnings('ignore')


class FIIDIIFlowsAnalyzer:
    """
    HISTORICAL VERSION - FII/DII Flows Analysis for Nifty 50
    - Modified for backtesting with historical date constraints
    - Institutional money flows sentiment analysis
    - 35% weight in NIFTY composite sentiment
    """

    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        self.cache = {}
        print("FII/DII Flows Analyzer (HISTORICAL) initialized")

    def _default_config(self) -> Dict:
        return {
            'lookback_days': 90,  # 3 months for flow analysis
            'flow_estimation_method': 'price_volume_proxy',  # Proxy method for historical
            'confidence_threshold': 0.65,
            'flow_weights': {
                'price_momentum': 0.40,  # Price-based flow proxy
                'volume_analysis': 0.30,  # Volume pattern analysis
                'volatility_regime': 0.30  # Volatility-based inference
            }
        }

    # ===== KEY MODIFICATION: Added backtest_date parameter =====
    async def fetch_market_data_for_flows(self, backtest_date: str = None) -> pd.DataFrame:
        """
        Fetch market data for FII/DII flow estimation
        MODIFIED: Added historical date constraint
        """
        print(f"📊 Fetching market data for flow analysis: {backtest_date or 'current'}")

        try:
            nifty = yf.Ticker("^NSEI")

            # HISTORICAL MODIFICATION
            if backtest_date:
                end_date = pd.to_datetime(backtest_date)
                start_date = end_date - pd.Timedelta(days=self.config['lookback_days'])
                hist = nifty.history(
                    start=start_date.strftime('%Y-%m-%d'),
                    end=end_date.strftime('%Y-%m-%d'),
                    interval="1d"
                )
                print(f"  📅 Historical range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
            else:
                hist = nifty.history(period=f"{self.config['lookback_days']}d", interval="1d")

            if hist.empty:
                raise ValueError("No market data available")

            print(f"✅ Fetched {len(hist)} days of market data")
            return hist

        except Exception as e:
            print(f"❌ Failed to fetch market data: {e}")
            raise

    def _estimate_flows_from_market(self, market_data: pd.DataFrame, backtest_date: str = None) -> Dict:
        """
        Estimate FII/DII flows using price and volume patterns
        MODIFIED: Added backtest_date parameter for context
        """
        print(f"📈 Estimating institutional flows for {backtest_date or 'current'}")

        # Price momentum analysis (proxy for FII flows)
        returns = market_data['Close'].pct_change()
        volume = market_data['Volume']

        # 1. Price Momentum Score (FII proxy)
        # FII typically drives momentum in large moves
        recent_returns = returns.tail(20)  # Last 20 days
        momentum_score = recent_returns.mean() * np.sqrt(20)  # Annualized momentum

        # Strong positive momentum suggests FII buying
        if momentum_score > 0.02:  # >2% annualized momentum
            price_momentum_sentiment = min(1.0, momentum_score * 25)  # Scale to -1,1
        elif momentum_score < -0.02:
            price_momentum_sentiment = max(-1.0, momentum_score * 25)
        else:
            price_momentum_sentiment = momentum_score * 10  # Neutral scaling

        # 2. Volume Analysis (institutional activity proxy)
        volume_ma_20 = volume.rolling(window=20).mean()
        current_volume_ratio = volume.iloc[-1] / volume_ma_20.iloc[-1] if not volume_ma_20.empty else 1.0

        # High volume with positive returns = institutional buying
        # High volume with negative returns = institutional selling
        last_return = returns.iloc[-1]

        if current_volume_ratio > 1.5 and last_return > 0:
            volume_sentiment = 0.6  # Strong institutional buying
        elif current_volume_ratio > 1.5 and last_return < 0:
            volume_sentiment = -0.6  # Strong institutional selling
        elif current_volume_ratio > 1.2:
            volume_sentiment = 0.3 if last_return > 0 else -0.3
        else:
            volume_sentiment = 0.0  # Normal activity

        # 3. Volatility Regime Analysis
        volatility = returns.rolling(window=20).std() * np.sqrt(252)  # Annualized volatility
        current_vol = volatility.iloc[-1] if not volatility.empty else 0.2
        vol_ma = volatility.rolling(window=60).mean().iloc[-1] if len(volatility) >= 60 else 0.2

        # Low volatility often indicates steady institutional accumulation
        # High volatility suggests institutional uncertainty or rotation
        vol_ratio = current_vol / vol_ma if vol_ma > 0 else 1.0

        if vol_ratio < 0.8:  # Low volatility regime
            volatility_sentiment = 0.3  # Favorable for accumulation
        elif vol_ratio > 1.5:  # High volatility regime
            volatility_sentiment = -0.3  # Unfavorable for accumulation
        else:
            volatility_sentiment = 0.0  # Normal regime

        # Calculate DII proxy (typically counter-cyclical to FII)
        # DII tends to buy when FII sells and vice versa
        fii_proxy = (price_momentum_sentiment + volume_sentiment) / 2
        dii_proxy = -fii_proxy * 0.6  # DII partially offsets FII flows

        flow_estimates = {
            'price_momentum_score': float(price_momentum_sentiment),
            'volume_sentiment': float(volume_sentiment),
            'volatility_sentiment': float(volatility_sentiment),
            'fii_flow_proxy': float(fii_proxy),
            'dii_flow_proxy': float(dii_proxy),
            'net_institutional_flow': float(fii_proxy + dii_proxy),
            'current_volume_ratio': float(current_volume_ratio),
            'volatility_ratio': float(vol_ratio),
            'momentum_strength': float(abs(momentum_score)),
            'data_quality': 'proxy_estimation'
        }

        print(f"📊 Flow estimates - FII: {fii_proxy:.3f}, DII: {dii_proxy:.3f}, Net: {fii_proxy + dii_proxy:.3f}")

        return flow_estimates

    def calculate_flow_sentiment(self, flow_estimates: Dict) -> Dict:
        """Calculate composite sentiment from flow estimates"""

        weights = self.config['flow_weights']

        # Individual component scores
        price_momentum_score = flow_estimates['price_momentum_score']
        volume_score = flow_estimates['volume_sentiment']
        volatility_score = flow_estimates['volatility_sentiment']

        # Weighted composite
        composite_score = (
                price_momentum_score * weights['price_momentum'] +
                volume_score * weights['volume_analysis'] +
                volatility_score * weights['volatility_regime']
        )

        # Confidence calculation
        # Higher confidence when signals are consistent
        signals = [price_momentum_score, volume_score, volatility_score]
        positive_signals = sum(1 for s in signals if s > 0.1)
        negative_signals = sum(1 for s in signals if s < -0.1)
        total_signals = len(signals)

        if positive_signals >= total_signals * 0.7:
            confidence = 0.8  # High confidence bullish
        elif negative_signals >= total_signals * 0.7:
            confidence = 0.8  # High confidence bearish
        elif positive_signals >= total_signals * 0.5:
            confidence = 0.7  # Moderate bullish
        elif negative_signals >= total_signals * 0.5:
            confidence = 0.7  # Moderate bearish
        else:
            confidence = 0.6  # Mixed signals

        # Adjust confidence for proxy method
        confidence *= 0.85  # Slightly lower confidence for proxy estimation

        return {
            'composite_score': float(np.clip(composite_score, -1.0, 1.0)),
            'confidence': float(confidence),
            'component_scores': {
                'price_momentum': float(price_momentum_score),
                'volume_analysis': float(volume_score),
                'volatility_regime': float(volatility_score)
            },
            'flow_interpretation': self._interpret_flows(composite_score, flow_estimates)
        }

    def _interpret_flows(self, composite_score: float, flow_estimates: Dict) -> str:
        """Interpret the flow sentiment score"""

        fii_proxy = flow_estimates['fii_flow_proxy']
        net_flow = flow_estimates['net_institutional_flow']

        if composite_score > 0.5:
            return "🟢 STRONG INSTITUTIONAL BUYING - Sustained inflows likely"
        elif composite_score > 0.2:
            return "🟢 INSTITUTIONAL BUYING - Net positive flows"
        elif composite_score > 0.05:
            return "🟡 MILD INSTITUTIONAL BUYING - Gradual accumulation"
        elif composite_score > -0.05:
            return "⚪ NEUTRAL INSTITUTIONAL FLOWS - Balanced activity"
        elif composite_score > -0.2:
            return "🟡 MILD INSTITUTIONAL SELLING - Some profit-taking"
        elif composite_score > -0.5:
            return "🔴 INSTITUTIONAL SELLING - Net negative flows"
        else:
            return "🔴 HEAVY INSTITUTIONAL SELLING - Strong outflows"

    # ===== MAIN MODIFIED FUNCTION =====
    async def analyze_fii_dii_sentiment(self, backtest_date: str = None) -> Dict:
        """
        Main FII/DII sentiment analysis with historical support
        """
        print(f"💰 Analyzing FII/DII Flows Sentiment for {backtest_date or 'current'}...")
        start_time = datetime.now()

        try:
            # Fetch market data with date constraint
            market_data = await self.fetch_market_data_for_flows(backtest_date)

            # Estimate flows using proxy method
            flow_estimates = self._estimate_flows_from_market(market_data, backtest_date)

            # Calculate sentiment
            sentiment_analysis = self.calculate_flow_sentiment(flow_estimates)

            execution_time = (datetime.now() - start_time).total_seconds()

            # Build comprehensive result
            result = {
                'component_sentiment': sentiment_analysis['composite_score'],
                'component_confidence': sentiment_analysis['confidence'],
                'component_weight': 0.35,  # 35% weight in NIFTY composite
                'weighted_contribution': sentiment_analysis['composite_score'] * 0.35,

                'flow_analysis': {
                    'fii_flow_proxy': flow_estimates['fii_flow_proxy'],
                    'dii_flow_proxy': flow_estimates['dii_flow_proxy'],
                    'net_institutional_flow': flow_estimates['net_institutional_flow'],
                    'volume_activity': flow_estimates['current_volume_ratio'],
                    'volatility_regime': flow_estimates['volatility_ratio']
                },

                'market_context': {
                    'analysis_method': 'price_volume_proxy',
                    'data_points': len(market_data),
                    'lookback_period_days': self.config['lookback_days'],
                    'backtest_date': backtest_date or 'real_time'
                },

                'interpretation': sentiment_analysis['flow_interpretation'],
                'component_scores': sentiment_analysis['component_scores'],

                'execution_time_seconds': execution_time,
                'kpi_name': 'FII_DII_Flows',
                'analysis_timestamp': datetime.now().isoformat(),
                'data_quality_note': 'Historical proxy estimation - not real FII/DII data'
            }

            print(f"✅ FII/DII Analysis completed: {result['component_sentiment']:.3f}")
            print(f"💡 {sentiment_analysis['flow_interpretation']}")

            return result

        except Exception as e:
            print(f"❌ FII/DII analysis failed: {e}")
            return self._create_error_result(f"Flow analysis exception: {e}")

    def _create_error_result(self, error_message: str) -> Dict:
        """Create error result with neutral sentiment"""
        return {
            'component_sentiment': 0.0,
            'component_confidence': 0.4,
            'component_weight': 0.35 * 0.5,  # Reduced weight for error
            'error': error_message,
            'kpi_name': 'FII_DII_Flows',
            'analysis_timestamp': datetime.now().isoformat()
        }


# Test function
async def test_fii_dii_analyzer():
    """Test the FII/DII analyzer with historical dates"""
    analyzer = FIIDIIFlowsAnalyzer()

    test_dates = [
        "2023-01-31",
        "2023-06-30",
        "2023-12-31"
    ]

    print("🧪 Testing FII/DII Flows Analyzer")
    print("=" * 40)

    for date in test_dates:
        try:
            result = await analyzer.analyze_fii_dii_sentiment(date)
            print(f"\n📅 {date}:")
            print(f"   Sentiment: {result.get('component_sentiment', 0):.3f}")
            print(f"   Confidence: {result.get('component_confidence', 0):.1%}")
            print(f"   Net Flow Proxy: {result.get('flow_analysis', {}).get('net_institutional_flow', 0):.3f}")
        except Exception as e:
            print(f"❌ {date} failed: {e}")


if __name__ == "__main__":
    asyncio.run(test_fii_dii_analyzer())