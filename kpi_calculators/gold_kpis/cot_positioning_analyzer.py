# cot_positioning_analyzer.py
# HISTORICAL VERSION for backtesting - COT Positioning Analysis for Gold
# Modified: Added backtest_date parameter for historical analysis

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import asyncio
from typing import Dict, Optional
import warnings

warnings.filterwarnings('ignore')


class ProfessionalPositioningAnalyzer:
    """
    HISTORICAL VERSION - COT Professional Positioning Analysis for Gold
    - Modified for backtesting with historical date constraints
    - Analyzes professional trader positioning sentiment
    - 15% weight in Gold composite sentiment
    """

    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        self.cache = {}
        print("Professional Positioning (COT) Analyzer (HISTORICAL) initialized")

    def _default_config(self) -> Dict:
        return {
            'lookback_days': 180,  # 6 months for positioning trends
            'positioning_proxies': {
                'gold_futures': 'GC=F',  # Gold futures for volume analysis
                'gold_etf': 'GLD',  # SPDR Gold ETF
                'miners_etf': 'GDX',  # Gold miners ETF
                'dollar_index': 'DX-Y.NYB'  # Dollar index (inverse correlation)
            },
            'positioning_weights': {
                'volume_momentum': 0.40,  # Trading volume patterns
                'price_momentum': 0.30,  # Price momentum as positioning proxy
                'dollar_correlation': 0.30  # USD positioning proxy
            }
        }

    # ===== KEY MODIFICATION: Added backtest_date parameter =====
    async def fetch_positioning_proxy_data(self, backtest_date: str = None) -> Dict[str, pd.DataFrame]:
        """
        Fetch positioning proxy data since real COT data requires CFTC API
        MODIFIED: Added historical date constraint
        """
        print(f"📊 Fetching positioning proxy data for {backtest_date or 'current'}")

        proxy_data = {}

        # Date range setup
        if backtest_date:
            end_date = pd.to_datetime(backtest_date)
            start_date = end_date - pd.Timedelta(days=self.config['lookback_days'])
            print(f"  📅 Historical range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")

        for proxy_name, ticker in self.config['positioning_proxies'].items():
            try:
                print(f"  📊 Fetching {proxy_name} ({ticker})...")

                proxy_ticker = yf.Ticker(ticker)

                # HISTORICAL MODIFICATION
                if backtest_date:
                    hist = proxy_ticker.history(
                        start=start_date.strftime('%Y-%m-%d'),
                        end=end_date.strftime('%Y-%m-%d'),
                        interval="1d"
                    )
                else:
                    hist = proxy_ticker.history(period=f"{self.config['lookback_days']}d", interval="1d")

                if not hist.empty:
                    proxy_data[proxy_name] = hist
                    print(f"    ✅ {proxy_name}: {len(hist)} days")
                else:
                    print(f"    ⚠️ {proxy_name}: No data")

            except Exception as e:
                print(f"    ❌ {proxy_name}: {e}")
                continue

        print(f"✅ Fetched {len(proxy_data)} positioning proxy datasets")
        return proxy_data

    def analyze_volume_momentum_positioning(self, proxy_data: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze volume patterns as professional positioning proxy"""

        if 'gold_futures' not in proxy_data:
            return {'volume_sentiment': 0.0, 'trend': 'no_data'}

        gold_data = proxy_data['gold_futures']

        if 'Volume' not in gold_data.columns or gold_data['Volume'].sum() == 0:
            return {'volume_sentiment': 0.0, 'trend': 'no_volume_data'}

        volume = gold_data['Volume']
        prices = gold_data['Close']

        # Volume moving averages
        vol_ma_20 = volume.rolling(window=20).mean()
        vol_ma_50 = volume.rolling(window=50).mean()

        current_vol = volume.iloc[-1]
        avg_vol_20 = vol_ma_20.iloc[-1] if not vol_ma_20.empty else current_vol
        avg_vol_50 = vol_ma_50.iloc[-1] if not vol_ma_50.empty else current_vol

        # Volume trend analysis
        volume_ratio_20 = current_vol / avg_vol_20 if avg_vol_20 > 0 else 1.0
        volume_trend = (avg_vol_20 - avg_vol_50) / avg_vol_50 if avg_vol_50 > 0 else 0.0

        # Price-volume relationship (professional positioning proxy)
        price_change_20d = (prices.iloc[-1] - prices.iloc[-21]) / prices.iloc[-21] if len(prices) >= 21 else 0

        # Volume sentiment logic:
        # High volume + rising prices = professional accumulation = bullish
        # High volume + falling prices = professional distribution = bearish
        # Rising volume trend with price strength = bullish positioning

        if volume_ratio_20 > 1.3 and price_change_20d > 0.02:
            volume_sentiment = 0.6  # Strong professional buying
        elif volume_ratio_20 > 1.3 and price_change_20d < -0.02:
            volume_sentiment = -0.6  # Strong professional selling
        elif volume_trend > 0.2 and price_change_20d > 0:
            volume_sentiment = 0.3  # Moderate professional interest
        elif volume_trend < -0.2:
            volume_sentiment = -0.2  # Declining professional interest
        else:
            volume_sentiment = 0.0  # Neutral positioning

        return {
            'current_volume_ratio': float(volume_ratio_20),
            'volume_trend': float(volume_trend),
            'volume_sentiment': float(volume_sentiment),
            'price_volume_alignment': 'positive' if (price_change_20d > 0 and volume_trend > 0) else 'negative'
        }

    def analyze_price_momentum_positioning(self, proxy_data: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze price momentum across gold instruments"""

        momentum_signals = []

        # Gold futures momentum
        if 'gold_futures' in proxy_data:
            gf_data = proxy_data['gold_futures']['Close']
            gf_momentum = (gf_data.iloc[-1] - gf_data.iloc[-21]) / gf_data.iloc[-21] if len(gf_data) >= 21 else 0
            momentum_signals.append(gf_momentum)

        # Gold ETF momentum
        if 'gold_etf' in proxy_data:
            etf_data = proxy_data['gold_etf']['Close']
            etf_momentum = (etf_data.iloc[-1] - etf_data.iloc[-21]) / etf_data.iloc[-21] if len(etf_data) >= 21 else 0
            momentum_signals.append(etf_momentum)

        # Miners momentum (leveraged gold play)
        if 'miners_etf' in proxy_data:
            miners_data = proxy_data['miners_etf']['Close']
            miners_momentum = (miners_data.iloc[-1] - miners_data.iloc[-21]) / miners_data.iloc[-21] if len(
                miners_data) >= 21 else 0
            momentum_signals.append(miners_momentum * 0.5)  # Scale down miners impact

        if not momentum_signals:
            return {'momentum_sentiment': 0.0, 'trend': 'no_data'}

        # Average momentum across instruments
        avg_momentum = np.mean(momentum_signals)

        # Convert to sentiment (-1 to 1 scale)
        momentum_sentiment = np.tanh(avg_momentum * 15)  # Scale factor

        return {
            'average_momentum_pct': float(avg_momentum * 100),
            'momentum_sentiment': float(momentum_sentiment),
            'instruments_analyzed': len(momentum_signals),
            'trend_strength': 'strong' if abs(avg_momentum) > 0.05 else 'moderate' if abs(
                avg_momentum) > 0.02 else 'weak'
        }

    def analyze_dollar_correlation_positioning(self, proxy_data: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze USD positioning as gold sentiment proxy"""

        if 'dollar_index' not in proxy_data or 'gold_futures' not in proxy_data:
            return {'correlation_sentiment': 0.0, 'relationship': 'insufficient_data'}

        dxy_data = proxy_data['dollar_index']['Close']
        gold_data = proxy_data['gold_futures']['Close']

        # Align data and calculate returns
        common_dates = dxy_data.index.intersection(gold_data.index)
        if len(common_dates) < 30:
            return {'correlation_sentiment': 0.0, 'relationship': 'insufficient_overlap'}

        dxy_aligned = dxy_data.loc[common_dates]
        gold_aligned = gold_data.loc[common_dates]

        dxy_returns = dxy_aligned.pct_change().dropna()
        gold_returns = gold_aligned.pct_change().dropna()

        # Calculate correlation
        common_returns = dxy_returns.index.intersection(gold_returns.index)
        if len(common_returns) < 20:
            return {'correlation_sentiment': 0.0, 'relationship': 'insufficient_data'}

        correlation = dxy_returns.loc[common_returns].corr(gold_returns.loc[common_returns])

        # Recent USD trend analysis
        recent_dxy_change = (dxy_data.iloc[-1] - dxy_data.iloc[-21]) / dxy_data.iloc[-21] if len(dxy_data) >= 21 else 0

        # USD positioning sentiment for gold
        # Weakening USD typically bullish for gold
        # Strengthening USD typically bearish for gold

        if recent_dxy_change < -0.02:  # USD weakening >2%
            correlation_sentiment = 0.5  # Bullish for gold
        elif recent_dxy_change > 0.02:  # USD strengthening >2%
            correlation_sentiment = -0.5  # Bearish for gold
        else:
            correlation_sentiment = -recent_dxy_change * 10  # Linear relationship

        return {
            'gold_usd_correlation': float(correlation) if not np.isnan(correlation) else 0.0,
            'recent_usd_change_pct': float(recent_dxy_change * 100),
            'correlation_sentiment': float(np.clip(correlation_sentiment, -1.0, 1.0)),
            'relationship': 'inverse' if correlation < -0.3 else 'positive' if correlation > 0.3 else 'weak'
        }

    def calculate_positioning_sentiment_composite(self, positioning_analyses: Dict) -> Dict:
        """Calculate composite positioning sentiment"""

        weights = self.config['positioning_weights']

        # Extract component scores
        volume_sentiment = positioning_analyses['volume_analysis']['volume_sentiment']
        momentum_sentiment = positioning_analyses['momentum_analysis']['momentum_sentiment']
        correlation_sentiment = positioning_analyses['correlation_analysis']['correlation_sentiment']

        # Weighted composite
        composite_score = (
                volume_sentiment * weights['volume_momentum'] +
                momentum_sentiment * weights['price_momentum'] +
                correlation_sentiment * weights['dollar_correlation']
        )

        # Confidence calculation
        available_signals = sum(1 for analysis in positioning_analyses.values()
                                if 'sentiment' in str(analysis) and analysis.get('volume_sentiment',
                                                                                 analysis.get('momentum_sentiment',
                                                                                              analysis.get(
                                                                                                  'correlation_sentiment',
                                                                                                  0))) != 0)

        confidence = min(0.8, 0.5 + (available_signals * 0.1))  # Max 0.8 for proxy data

        return {
            'composite_score': float(np.clip(composite_score, -1.0, 1.0)),
            'confidence': float(confidence),
            'component_scores': {
                'volume_positioning': float(volume_sentiment),
                'momentum_positioning': float(momentum_sentiment),
                'dollar_correlation': float(correlation_sentiment)
            }
        }

    # ===== MAIN MODIFIED FUNCTION =====
    async def analyze_professional_positioning(self, backtest_date: str = None) -> Dict:
        """
        Main professional positioning analysis with historical support
        """
        print(f"📊 Analyzing Professional Positioning for Gold - {backtest_date or 'current'}...")
        start_time = datetime.now()

        try:
            # Fetch positioning proxy data with date constraint
            proxy_data = await self.fetch_positioning_proxy_data(backtest_date)

            # Analyze positioning components
            positioning_analyses = {}

            # Volume Momentum Positioning
            positioning_analyses['volume_analysis'] = self.analyze_volume_momentum_positioning(proxy_data)

            # Price Momentum Positioning
            positioning_analyses['momentum_analysis'] = self.analyze_price_momentum_positioning(proxy_data)

            # Dollar Correlation Positioning
            positioning_analyses['correlation_analysis'] = self.analyze_dollar_correlation_positioning(proxy_data)

            # Calculate composite sentiment
            sentiment_analysis = self.calculate_positioning_sentiment_composite(positioning_analyses)

            execution_time = (datetime.now() - start_time).total_seconds()

            # Build comprehensive result
            result = {
                'sentiment': sentiment_analysis['composite_score'],
                'confidence': sentiment_analysis['confidence'],
                'component_weight': 0.15,  # 15% weight in Gold composite
                'weighted_contribution': sentiment_analysis['composite_score'] * 0.15,

                'positioning_analysis': {
                    'volume_positioning': positioning_analyses['volume_analysis'],
                    'momentum_positioning': positioning_analyses['momentum_analysis'],
                    'dollar_correlation': positioning_analyses['correlation_analysis']
                },

                'market_context': {
                    'data_sources': len(proxy_data),
                    'lookback_period_days': self.config['lookback_days'],
                    'analysis_method': 'volume_momentum_proxy',
                    'data_note': 'Professional positioning estimated from volume and momentum patterns',
                    'backtest_date': backtest_date or 'real_time'
                },

                'component_scores': sentiment_analysis['component_scores'],

                'execution_time_seconds': execution_time,
                'kpi_name': 'Professional_Positioning_COT',
                'analysis_timestamp': datetime.now().isoformat()
            }

            print(f"✅ Professional Positioning Analysis completed: {result['sentiment']:.3f}")
            print(f"📊 Confidence: {result['confidence']:.1%}")

            return result

        except Exception as e:
            print(f"❌ Professional positioning analysis failed: {e}")
            return self._create_error_result(f"Positioning analysis exception: {e}")

    def _create_error_result(self, error_message: str) -> Dict:
        """Create error result with neutral sentiment"""
        return {
            'sentiment': 0.0,
            'confidence': 0.4,
            'component_weight': 0.15 * 0.5,  # Reduced weight for error
            'error': error_message,
            'kpi_name': 'Professional_Positioning_COT',
            'analysis_timestamp': datetime.now().isoformat()
        }


# Test function
async def test_positioning_analyzer():
    """Test the positioning analyzer with historical dates"""
    analyzer = ProfessionalPositioningAnalyzer()

    test_dates = [
        "2023-03-31",  # Q1 2023
        "2023-08-31",  # Q3 2023
        "2023-12-31"  # Q4 2023
    ]

    print("🧪 Testing Professional Positioning Analyzer")
    print("=" * 45)

    for date in test_dates:
        try:
            result = await analyzer.analyze_professional_positioning(date)
            print(f"\n📅 {date}:")
            print(f"   Sentiment: {result.get('sentiment', 0):.3f}")
            print(f"   Confidence: {result.get('confidence', 0):.1%}")
            print(f"   Data Sources: {result.get('market_context', {}).get('data_sources', 0)}")
        except Exception as e:
            print(f"❌ {date} failed: {e}")


if __name__ == "__main__":
    asyncio.run(test_positioning_analyzer())