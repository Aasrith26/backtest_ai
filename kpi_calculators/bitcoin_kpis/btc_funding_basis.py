# btc_funding_basis.py
# HISTORICAL VERSION for backtesting - Bitcoin Funding/Basis Analysis
# Modified: Added backtest_date parameter for historical analysis

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import asyncio
from typing import Dict, Optional
import warnings

warnings.filterwarnings('ignore')


class BitcoinFundingBasisAnalyzer:
    """
    HISTORICAL VERSION - Bitcoin Funding/Basis Analysis
    - Modified for backtesting with historical date constraints
    - Analyzes futures funding rates and basis as sentiment indicator
    - 30% weight in Bitcoin composite sentiment
    """

    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        self.cache = {}
        print("Bitcoin Funding/Basis Analyzer (HISTORICAL) initialized")
        print("⚠️ Using price-based proxy for funding rates (real funding data unavailable historically)")

    def _default_config(self) -> Dict:
        return {
            'lookback_days': 60,  # 2 months for funding analysis
            'bitcoin_instruments': {
                'spot': 'BTC-USD',  # Spot Bitcoin
                'grayscale': 'GBTC',  # Grayscale Bitcoin Trust
                'futures_proxy': 'MSTR'  # MicroStrategy as futures proxy
            },
            'funding_weights': {
                'basis_analysis': 0.50,  # Price basis between instruments
                'volatility_funding': 0.30,  # Volatility-implied funding
                'momentum_funding': 0.20  # Momentum-based funding proxy
            },
            'basis_thresholds': {
                'high_contango': 0.05,  # >5% premium indicates expensive funding
                'moderate_contango': 0.02,  # 2-5% premium
                'fair_value': 0.005,  # <0.5% premium/discount
                'backwardation': -0.02  # <-2% discount indicates cheap funding
            }
        }

    # ===== KEY MODIFICATION: Added backtest_date parameter =====
    async def fetch_bitcoin_instruments_data(self, backtest_date: str = None) -> Dict[str, pd.DataFrame]:
        """
        Fetch Bitcoin instrument data for basis analysis
        MODIFIED: Added historical date constraint
        """
        print(f"₿ Fetching Bitcoin instruments data for {backtest_date or 'current'}")

        instruments_data = {}

        # Date range setup
        if backtest_date:
            end_date = pd.to_datetime(backtest_date)
            start_date = end_date - pd.Timedelta(days=self.config['lookback_days'])
            print(f"  📅 Historical range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")

        for instrument_name, ticker in self.config['bitcoin_instruments'].items():
            try:
                print(f"  📊 Fetching {instrument_name} ({ticker})...")

                instrument_ticker = yf.Ticker(ticker)

                # HISTORICAL MODIFICATION
                if backtest_date:
                    hist = instrument_ticker.history(
                        start=start_date.strftime('%Y-%m-%d'),
                        end=end_date.strftime('%Y-%m-%d'),
                        interval="1d"
                    )
                else:
                    hist = instrument_ticker.history(period=f"{self.config['lookback_days']}d", interval="1d")

                if not hist.empty:
                    instruments_data[instrument_name] = hist
                    print(f"    ✅ {instrument_name}: {len(hist)} days")
                else:
                    print(f"    ⚠️ {instrument_name}: No data")

            except Exception as e:
                print(f"    ❌ {instrument_name}: {e}")
                continue

        print(f"✅ Fetched {len(instruments_data)} instrument datasets")
        return instruments_data

    def analyze_basis_between_instruments(self, instruments_data: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze basis/premium between Bitcoin instruments"""

        if 'spot' not in instruments_data:
            return {'basis_sentiment': 0.0, 'basis_regime': 'no_spot_data'}

        spot_data = instruments_data['spot']['Close']
        basis_analyses = {}

        # Analyze basis vs each other instrument
        for instrument_name, instrument_data in instruments_data.items():
            if instrument_name == 'spot':
                continue

            instrument_closes = instrument_data['Close']

            # Align data
            common_dates = spot_data.index.intersection(instrument_closes.index)
            if len(common_dates) < 10:
                continue

            spot_aligned = spot_data.loc[common_dates]
            instrument_aligned = instrument_closes.loc[common_dates]

            # Calculate basis (instrument premium/discount to spot)
            # For GBTC: basis = (GBTC_equivalent - BTC_spot) / BTC_spot
            # For GBTC, need to adjust for BTC per share (approximately 0.00091 BTC per GBTC share in 2023)
            if instrument_name == 'grayscale':
                btc_per_share = 0.00091  # Approximate 2023 ratio
                gbtc_btc_equivalent = instrument_aligned / btc_per_share
                basis = (gbtc_btc_equivalent - spot_aligned) / spot_aligned
            else:
                # For other instruments, assume direct comparison
                basis = (instrument_aligned - spot_aligned) / spot_aligned

            current_basis = basis.iloc[-1] if not basis.empty else 0.0
            avg_basis = basis.rolling(window=20).mean().iloc[-1] if len(basis) >= 20 else current_basis

            basis_analyses[instrument_name] = {
                'current_basis_pct': float(current_basis * 100),
                'average_basis_pct': float(avg_basis * 100),
                'basis_trend': 'widening' if current_basis > avg_basis * 1.1 else 'narrowing' if current_basis < avg_basis * 0.9 else 'stable'
            }

        # Composite basis sentiment
        if basis_analyses:
            # Use primary basis (GBTC if available, else first available)
            primary_instrument = 'grayscale' if 'grayscale' in basis_analyses else list(basis_analyses.keys())[0]
            primary_basis = basis_analyses[primary_instrument]['current_basis_pct'] / 100

            thresholds = self.config['basis_thresholds']

            if primary_basis > thresholds['high_contango']:
                basis_sentiment = -0.6  # Expensive funding = bearish
                basis_regime = 'high_contango_expensive_funding'
            elif primary_basis > thresholds['moderate_contango']:
                basis_sentiment = -0.3  # Moderate premium = mildly bearish
                basis_regime = 'moderate_contango'
            elif primary_basis < thresholds['backwardation']:
                basis_sentiment = 0.6  # Cheap funding/discount = bullish
                basis_regime = 'backwardation_cheap_funding'
            elif abs(primary_basis) < thresholds['fair_value']:
                basis_sentiment = 0.1  # Fair value = slightly bullish (normal market)
                basis_regime = 'fair_value'
            else:
                basis_sentiment = 0.0  # Neutral
                basis_regime = 'neutral'

        else:
            basis_sentiment = 0.0
            basis_regime = 'insufficient_data'

        return {
            'basis_sentiment': float(basis_sentiment),
            'basis_regime': basis_regime,
            'basis_analyses': basis_analyses,
            'primary_instrument': primary_instrument if basis_analyses else None
        }

    def analyze_volatility_implied_funding(self, instruments_data: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze volatility as proxy for funding stress"""

        if 'spot' not in instruments_data:
            return {'vol_funding_sentiment': 0.0, 'vol_regime': 'no_data'}

        spot_data = instruments_data['spot']['Close']

        # Calculate volatility
        returns = spot_data.pct_change().dropna()

        if len(returns) < 20:
            return {'vol_funding_sentiment': 0.0, 'vol_regime': 'insufficient_data'}

        # Rolling volatility
        vol_20d = returns.rolling(window=20).std() * np.sqrt(365)
        current_vol = vol_20d.iloc[-1] if not vol_20d.empty else 0.5

        # Historical volatility context
        vol_percentile = (vol_20d <= current_vol).mean() if len(vol_20d) > 40 else 0.5

        # Volatility-funding relationship
        # Very high volatility = funding stress = bearish for continuation
        # Very low volatility = stable funding = bullish for accumulation
        # Moderate volatility = normal market

        if current_vol > 1.0:  # >100% annualized volatility
            vol_funding_sentiment = -0.4  # High funding stress
            vol_regime = 'high_volatility_funding_stress'
        elif current_vol > 0.6:  # >60% volatility
            vol_funding_sentiment = -0.2  # Moderate stress
            vol_regime = 'elevated_volatility'
        elif current_vol < 0.3:  # <30% volatility
            vol_funding_sentiment = 0.3  # Stable conditions
            vol_regime = 'low_volatility_stable_funding'
        else:
            vol_funding_sentiment = 0.0  # Normal
            vol_regime = 'normal_volatility'

        # Adjust for percentile
        if vol_percentile > 0.9:  # Extreme high volatility historically
            vol_funding_sentiment -= 0.2
        elif vol_percentile < 0.1:  # Extreme low volatility historically
            vol_funding_sentiment += 0.2

        vol_funding_sentiment = np.clip(vol_funding_sentiment, -1.0, 1.0)

        return {
            'current_volatility_pct': float(current_vol * 100),
            'volatility_percentile': float(vol_percentile),
            'vol_funding_sentiment': float(vol_funding_sentiment),
            'vol_regime': vol_regime
        }

    def analyze_momentum_funding_proxy(self, instruments_data: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze momentum patterns as funding proxy"""

        if 'spot' not in instruments_data:
            return {'momentum_funding_sentiment': 0.0, 'momentum_regime': 'no_data'}

        spot_data = instruments_data['spot']['Close']

        # Momentum analysis
        if len(spot_data) < 14:
            return {'momentum_funding_sentiment': 0.0, 'momentum_regime': 'insufficient_data'}

        # Multiple timeframe momentum
        momentum_7d = (spot_data.iloc[-1] - spot_data.iloc[-8]) / spot_data.iloc[-8] if len(spot_data) >= 8 else 0
        momentum_14d = (spot_data.iloc[-1] - spot_data.iloc[-15]) / spot_data.iloc[-15] if len(spot_data) >= 15 else 0

        # Weighted momentum
        composite_momentum = momentum_7d * 0.6 + momentum_14d * 0.4

        # Momentum-funding relationship
        # Strong positive momentum = funding rates likely elevated = eventually bearish
        # Strong negative momentum = funding rates likely depressed = eventually bullish
        # Moderate momentum = normal funding = neutral

        if composite_momentum > 0.15:  # >15% strong upward momentum
            momentum_funding_sentiment = -0.2  # Eventually bearish (expensive funding)
            momentum_regime = 'strong_upward_momentum_funding_warning'
        elif composite_momentum > 0.05:  # >5% moderate upward momentum
            momentum_funding_sentiment = 0.2  # Currently positive
            momentum_regime = 'moderate_upward_momentum'
        elif composite_momentum < -0.15:  # <-15% strong downward momentum
            momentum_funding_sentiment = 0.3  # Cheap funding opportunity
            momentum_regime = 'strong_downward_momentum_cheap_funding'
        elif composite_momentum < -0.05:  # <-5% moderate downward momentum
            momentum_funding_sentiment = -0.1  # Currently negative
            momentum_regime = 'moderate_downward_momentum'
        else:
            momentum_funding_sentiment = 0.0  # Neutral
            momentum_regime = 'neutral_momentum'

        return {
            'momentum_7d_pct': float(momentum_7d * 100),
            'momentum_14d_pct': float(momentum_14d * 100),
            'composite_momentum_pct': float(composite_momentum * 100),
            'momentum_funding_sentiment': float(momentum_funding_sentiment),
            'momentum_regime': momentum_regime
        }

    def calculate_funding_basis_composite(self, funding_analyses: Dict) -> Dict:
        """Calculate composite funding/basis sentiment"""

        weights = self.config['funding_weights']

        # Extract component scores
        basis_sentiment = funding_analyses['basis_analysis']['basis_sentiment']
        vol_funding_sentiment = funding_analyses['volatility_funding']['vol_funding_sentiment']
        momentum_funding_sentiment = funding_analyses['momentum_funding']['momentum_funding_sentiment']

        # Weighted composite
        composite_score = (
                basis_sentiment * weights['basis_analysis'] +
                vol_funding_sentiment * weights['volatility_funding'] +
                momentum_funding_sentiment * weights['momentum_funding']
        )

        # Confidence calculation
        available_components = sum(1 for analysis in funding_analyses.values()
                                   if 'sentiment' in str(analysis))

        total_components = len(funding_analyses)
        confidence = 0.6 + (available_components / total_components * 0.2)  # Proxy data = lower confidence

        return {
            'composite_score': float(np.clip(composite_score, -1.0, 1.0)),
            'confidence': float(confidence),
            'component_scores': {
                'basis_analysis': float(basis_sentiment),
                'volatility_funding': float(vol_funding_sentiment),
                'momentum_funding': float(momentum_funding_sentiment)
            }
        }

    # ===== MAIN MODIFIED FUNCTION =====
    async def analyze_btc_funding_basis(self, backtest_date: str = None) -> Dict:
        """
        Main Bitcoin funding/basis analysis with historical support
        """
        print(f"₿ Analyzing Bitcoin Funding/Basis for {backtest_date or 'current'}...")
        start_time = datetime.now()

        try:
            # Fetch instruments data with date constraint
            instruments_data = await self.fetch_bitcoin_instruments_data(backtest_date)

            # Analyze funding/basis components
            funding_analyses = {}

            # Basis Analysis
            funding_analyses['basis_analysis'] = self.analyze_basis_between_instruments(instruments_data)

            # Volatility Funding Analysis
            funding_analyses['volatility_funding'] = self.analyze_volatility_implied_funding(instruments_data)

            # Momentum Funding Analysis
            funding_analyses['momentum_funding'] = self.analyze_momentum_funding_proxy(instruments_data)

            # Calculate composite sentiment
            sentiment_analysis = self.calculate_funding_basis_composite(funding_analyses)

            execution_time = (datetime.now() - start_time).total_seconds()

            # Build comprehensive result
            result = {
                'component_sentiment': sentiment_analysis['composite_score'],
                'component_confidence': sentiment_analysis['confidence'],
                'component_weight': 0.30,  # 30% weight in Bitcoin composite
                'weighted_contribution': sentiment_analysis['composite_score'] * 0.30,

                'funding_basis_analysis': {
                    'basis_analysis': funding_analyses['basis_analysis'],
                    'volatility_funding': funding_analyses['volatility_funding'],
                    'momentum_funding': funding_analyses['momentum_funding']
                },

                'market_context': {
                    'instruments_analyzed': len(instruments_data),
                    'lookback_period_days': self.config['lookback_days'],
                    'analysis_method': 'price_basis_proxy',
                    'funding_summary': self._create_funding_summary(funding_analyses),
                    'backtest_date': backtest_date or 'real_time'
                },

                'component_scores': sentiment_analysis['component_scores'],

                'execution_time_seconds': execution_time,
                'kpi_name': 'Bitcoin_Funding_Basis',
                'analysis_timestamp': datetime.now().isoformat()
            }

            print(f"✅ Bitcoin Funding/Basis Analysis completed: {result['component_sentiment']:.3f}")
            print(f"₿ {result['market_context']['funding_summary']}")

            return result

        except Exception as e:
            print(f"❌ Bitcoin funding/basis analysis failed: {e}")
            return self._create_error_result(f"BTC funding/basis exception: {e}")

    def _create_funding_summary(self, funding_analyses: Dict) -> str:
        """Create human-readable funding summary"""

        basis_analysis = funding_analyses.get('basis_analysis', {})
        vol_funding = funding_analyses.get('volatility_funding', {})
        momentum_funding = funding_analyses.get('momentum_funding', {})

        basis_regime = basis_analysis.get('basis_regime', 'unknown')
        vol_regime = vol_funding.get('vol_regime', 'unknown')
        momentum_regime = momentum_funding.get('momentum_regime', 'unknown')

        if 'expensive_funding' in basis_regime and 'funding_stress' in vol_regime:
            return "🔴 Expensive funding conditions - high basis, elevated volatility"
        elif 'cheap_funding' in basis_regime or 'cheap_funding' in momentum_regime:
            return "🟢 Cheap funding conditions - attractive entry opportunity"
        elif 'high_volatility' in vol_regime:
            return "🟡 Funding stress from volatility - monitor for stability"
        elif 'fair_value' in basis_regime:
            return "🟡 Normal funding conditions - basis near fair value"
        else:
            return "🟡 Mixed funding signals"

    def _create_error_result(self, error_message: str) -> Dict:
        """Create error result with neutral sentiment"""
        return {
            'component_sentiment': 0.0,
            'component_confidence': 0.4,
            'component_weight': 0.30 * 0.5,
            'error': error_message,
            'kpi_name': 'Bitcoin_Funding_Basis',
            'analysis_timestamp': datetime.now().isoformat()
        }


# Test function
async def test_btc_funding_basis_analyzer():
    """Test the Bitcoin funding/basis analyzer with historical dates"""
    analyzer = BitcoinFundingBasisAnalyzer()

    test_dates = [
        "2023-03-31",  # Q1 2023
        "2023-09-30",  # Q3 2023
        "2023-12-31"  # Q4 2023
    ]

    print("🧪 Testing Bitcoin Funding/Basis Analyzer")
    print("=" * 42)

    for date in test_dates:
        try:
            result = await analyzer.analyze_btc_funding_basis(date)
            print(f"\n📅 {date}:")
            print(f"   Sentiment: {result.get('component_sentiment', 0):.3f}")
            print(f"   Confidence: {result.get('component_confidence', 0):.1%}")
            print(f"   Summary: {result.get('market_context', {}).get('funding_summary', 'N/A')}")
            print(f"   Instruments: {result.get('market_context', {}).get('instruments_analyzed', 0)}")
        except Exception as e:
            print(f"❌ {date} failed: {e}")


if __name__ == "__main__":
    asyncio.run(test_btc_funding_basis_analyzer())