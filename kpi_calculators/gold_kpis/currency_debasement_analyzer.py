# currency_debasement_analyzer.py
# HISTORICAL VERSION for backtesting - Currency Debasement Analysis for Gold
# Modified: Added backtest_date parameter for historical analysis

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import asyncio
from typing import Dict, Optional
import warnings

warnings.filterwarnings('ignore')


class CurrencyDebasementAnalyzer:
    """
    HISTORICAL VERSION - Currency Debasement Analysis for Gold
    - Modified for backtesting with historical date constraints
    - Analyzes USD debasement trends as gold sentiment driver
    - 25% weight in Gold composite sentiment
    """

    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        self.cache = {}
        print("Currency Debasement Analyzer (HISTORICAL) initialized")

    def _default_config(self) -> Dict:
        return {
            'lookback_days': 365,  # 1 year for debasement trends
            'currency_indicators': {
                'dxy_index': 'DX-Y.NYB',  # US Dollar Index
                'eur_usd': 'EURUSD=X',  # EUR/USD exchange rate
                'jpy_usd': 'JPYUSD=X',  # JPY/USD exchange rate
                'gbp_usd': 'GBPUSD=X',  # GBP/USD exchange rate
                'treasury_10y': '^TNX',  # 10Y Treasury yield
                'money_supply_proxy': '^GSPC'  # S&P 500 as liquidity proxy
            },
            'debasement_weights': {
                'dxy_weakness': 0.40,  # USD Index weakness
                'currency_cross_weakness': 0.25,  # USD weakness vs major currencies
                'real_rates_decline': 0.20,  # Real rates declining
                'liquidity_expansion': 0.15  # Monetary expansion proxy
            }
        }

    # ===== KEY MODIFICATION: Added backtest_date parameter =====
    async def fetch_currency_data(self, backtest_date: str = None) -> Dict[str, pd.DataFrame]:
        """
        Fetch currency and monetary data for debasement analysis
        MODIFIED: Added historical date constraint
        """
        print(f"💵 Fetching currency debasement data for {backtest_date or 'current'}")

        currency_data = {}

        # Date range setup
        if backtest_date:
            end_date = pd.to_datetime(backtest_date)
            start_date = end_date - pd.Timedelta(days=self.config['lookback_days'])
            print(f"  📅 Historical range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")

        for indicator_name, ticker in self.config['currency_indicators'].items():
            try:
                print(f"  📊 Fetching {indicator_name} ({ticker})...")

                currency_ticker = yf.Ticker(ticker)

                # HISTORICAL MODIFICATION
                if backtest_date:
                    hist = currency_ticker.history(
                        start=start_date.strftime('%Y-%m-%d'),
                        end=end_date.strftime('%Y-%m-%d'),
                        interval="1d"
                    )
                else:
                    hist = currency_ticker.history(period=f"{self.config['lookback_days']}d", interval="1d")

                if not hist.empty:
                    currency_data[indicator_name] = hist
                    print(f"    ✅ {indicator_name}: {len(hist)} days")
                else:
                    print(f"    ⚠️ {indicator_name}: No data")

            except Exception as e:
                print(f"    ❌ {indicator_name}: {e}")
                continue

        print(f"✅ Fetched {len(currency_data)} currency datasets")
        return currency_data

    def analyze_dxy_weakness(self, currency_data: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze US Dollar Index weakness as debasement signal"""

        if 'dxy_index' not in currency_data:
            return {'dxy_sentiment': 0.0, 'trend': 'no_data'}

        dxy_data = currency_data['dxy_index']['Close']

        # DXY trend analysis
        current_dxy = dxy_data.iloc[-1]

        # Multiple timeframe analysis
        dxy_change_1m = (current_dxy - dxy_data.iloc[-21]) / dxy_data.iloc[-21] if len(dxy_data) >= 21 else 0  # 1 month
        dxy_change_3m = (current_dxy - dxy_data.iloc[-63]) / dxy_data.iloc[-63] if len(
            dxy_data) >= 63 else 0  # 3 months
        dxy_change_6m = (current_dxy - dxy_data.iloc[-126]) / dxy_data.iloc[-126] if len(
            dxy_data) >= 126 else 0  # 6 months

        # Weight recent changes more heavily
        weighted_dxy_change = (
                dxy_change_1m * 0.5 +
                dxy_change_3m * 0.3 +
                dxy_change_6m * 0.2
        )

        # DXY weakness sentiment for gold (inverse relationship)
        # Weakening DXY = bullish for gold (debasement)
        # Strengthening DXY = bearish for gold
        dxy_sentiment = -weighted_dxy_change * 8  # Scale factor
        dxy_sentiment = np.clip(dxy_sentiment, -1.0, 1.0)

        # DXY trend classification
        if weighted_dxy_change < -0.03:  # >3% weakness
            trend_description = 'significant_weakness_bullish_gold'
        elif weighted_dxy_change < -0.01:  # >1% weakness
            trend_description = 'moderate_weakness_bullish_gold'
        elif weighted_dxy_change > 0.03:  # >3% strength
            trend_description = 'significant_strength_bearish_gold'
        elif weighted_dxy_change > 0.01:  # >1% strength
            trend_description = 'moderate_strength_bearish_gold'
        else:
            trend_description = 'stable_neutral'

        return {
            'current_dxy_level': float(current_dxy),
            'dxy_change_1m_pct': float(dxy_change_1m * 100),
            'dxy_change_3m_pct': float(dxy_change_3m * 100),
            'weighted_dxy_change_pct': float(weighted_dxy_change * 100),
            'dxy_sentiment': float(dxy_sentiment),
            'trend': trend_description
        }

    def analyze_currency_cross_weakness(self, currency_data: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze USD weakness against major currencies"""

        currency_pairs = ['eur_usd', 'gbp_usd', 'jpy_usd']
        available_pairs = [pair for pair in currency_pairs if pair in currency_data]

        if not available_pairs:
            return {'cross_sentiment': 0.0, 'pairs_analyzed': 0}

        cross_changes = []

        for pair in available_pairs:
            pair_data = currency_data[pair]['Close']

            # Calculate 3-month change
            if len(pair_data) >= 63:
                change_3m = (pair_data.iloc[-1] - pair_data.iloc[-63]) / pair_data.iloc[-63]

                # For JPY (inverse quote), flip the sign
                if 'jpy' in pair.lower():
                    change_3m = -change_3m

                cross_changes.append(change_3m)

        if not cross_changes:
            return {'cross_sentiment': 0.0, 'pairs_analyzed': 0}

        # Average USD performance against major currencies
        avg_usd_change = np.mean(cross_changes)

        # Convert to sentiment (USD weakness = bullish for gold)
        cross_sentiment = avg_usd_change * 5  # Scale factor
        cross_sentiment = np.clip(cross_sentiment, -1.0, 1.0)

        return {
            'average_usd_change_pct': float(avg_usd_change * 100),
            'cross_sentiment': float(cross_sentiment),
            'pairs_analyzed': len(cross_changes),
            'individual_changes': [float(change * 100) for change in cross_changes]
        }

    def analyze_real_rates_decline(self, currency_data: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze real rates decline as debasement signal"""

        if 'treasury_10y' not in currency_data:
            return {'real_rate_sentiment': 0.0, 'trend': 'no_data'}

        treasury_data = currency_data['treasury_10y']['Close']

        # Treasury yield trend
        current_yield = treasury_data.iloc[-1]
        yield_change_3m = (current_yield - treasury_data.iloc[-63]) if len(treasury_data) >= 63 else 0

        # Estimate inflation (simplified)
        # In 2023, inflation was elevated, so assume ~3-4% baseline
        estimated_inflation = 3.5  # Rough 2023 estimate
        estimated_real_rate = current_yield - estimated_inflation

        # Real rate sentiment for gold
        # Declining real rates = bullish for gold (debasement/negative real returns)
        # Rising real rates = bearish for gold

        if estimated_real_rate < -2.0:
            real_rate_sentiment = 0.7  # Very negative real rates
        elif estimated_real_rate < 0:
            real_rate_sentiment = 0.4  # Negative real rates
        elif estimated_real_rate > 2.0:
            real_rate_sentiment = -0.5  # High positive real rates
        else:
            real_rate_sentiment = -estimated_real_rate * 0.2  # Linear scaling

        # Factor in yield trend
        if yield_change_3m < -0.5:  # Yields falling significantly
            real_rate_sentiment += 0.2
        elif yield_change_3m > 0.5:  # Yields rising significantly
            real_rate_sentiment -= 0.2

        real_rate_sentiment = np.clip(real_rate_sentiment, -1.0, 1.0)

        return {
            'current_yield_pct': float(current_yield),
            'yield_change_3m': float(yield_change_3m),
            'estimated_real_rate_pct': float(estimated_real_rate),
            'real_rate_sentiment': float(real_rate_sentiment)
        }

    def analyze_liquidity_expansion(self, currency_data: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze monetary liquidity expansion proxy"""

        if 'money_supply_proxy' not in currency_data:
            return {'liquidity_sentiment': 0.0, 'trend': 'no_data'}

        # Use S&P 500 performance as proxy for monetary liquidity
        # Strong equity performance often correlates with monetary expansion
        sp500_data = currency_data['money_supply_proxy']['Close']

        # Calculate returns over different periods
        returns_1m = (sp500_data.iloc[-1] - sp500_data.iloc[-21]) / sp500_data.iloc[-21] if len(sp500_data) >= 21 else 0
        returns_3m = (sp500_data.iloc[-1] - sp500_data.iloc[-63]) / sp500_data.iloc[-63] if len(sp500_data) >= 63 else 0

        # Weighted return (recent more important)
        weighted_return = returns_1m * 0.6 + returns_3m * 0.4

        # Liquidity sentiment
        # Strong equity performance suggests abundant liquidity = bullish gold (debasement concerns)
        # Weak equity performance suggests tight liquidity = bearish gold

        if weighted_return > 0.1:  # >10% performance
            liquidity_sentiment = 0.4
        elif weighted_return > 0.05:  # >5% performance
            liquidity_sentiment = 0.2
        elif weighted_return < -0.1:  # <-10% performance
            liquidity_sentiment = -0.3
        elif weighted_return < -0.05:  # <-5% performance
            liquidity_sentiment = -0.1
        else:
            liquidity_sentiment = weighted_return * 2  # Linear scaling

        return {
            'sp500_return_1m_pct': float(returns_1m * 100),
            'sp500_return_3m_pct': float(returns_3m * 100),
            'weighted_return_pct': float(weighted_return * 100),
            'liquidity_sentiment': float(liquidity_sentiment)
        }

    def calculate_debasement_sentiment_composite(self, debasement_analyses: Dict) -> Dict:
        """Calculate composite currency debasement sentiment"""

        weights = self.config['debasement_weights']

        # Extract component scores
        dxy_sentiment = debasement_analyses['dxy_analysis']['dxy_sentiment']
        cross_sentiment = debasement_analyses['currency_cross_analysis']['cross_sentiment']
        real_rate_sentiment = debasement_analyses['real_rates_analysis']['real_rate_sentiment']
        liquidity_sentiment = debasement_analyses['liquidity_analysis']['liquidity_sentiment']

        # Weighted composite
        composite_score = (
                dxy_sentiment * weights['dxy_weakness'] +
                cross_sentiment * weights['currency_cross_weakness'] +
                real_rate_sentiment * weights['real_rates_decline'] +
                liquidity_sentiment * weights['liquidity_expansion']
        )

        # Confidence calculation
        available_signals = sum(1 for analysis in debasement_analyses.values()
                                if analysis.get('dxy_sentiment', analysis.get('cross_sentiment',
                                                                              analysis.get('real_rate_sentiment',
                                                                                           analysis.get(
                                                                                               'liquidity_sentiment',
                                                                                               0)))) != 0)

        total_signals = len(debasement_analyses)
        confidence = 0.6 + (available_signals / total_signals * 0.3)  # Base confidence + data completeness

        return {
            'composite_score': float(np.clip(composite_score, -1.0, 1.0)),
            'confidence': float(confidence),
            'component_scores': {
                'dxy_weakness': float(dxy_sentiment),
                'currency_cross_weakness': float(cross_sentiment),
                'real_rates_decline': float(real_rate_sentiment),
                'liquidity_expansion': float(liquidity_sentiment)
            }
        }

    # ===== MAIN MODIFIED FUNCTION =====
    async def analyze_currency_debasement(self, backtest_date: str = None) -> Dict:
        """
        Main currency debasement analysis with historical support
        """
        print(f"💵 Analyzing Currency Debasement for Gold - {backtest_date or 'current'}...")
        start_time = datetime.now()

        try:
            # Fetch currency data with date constraint
            currency_data = await self.fetch_currency_data(backtest_date)

            # Analyze debasement components
            debasement_analyses = {}

            # DXY Weakness Analysis
            debasement_analyses['dxy_analysis'] = self.analyze_dxy_weakness(currency_data)

            # Currency Cross Weakness Analysis
            debasement_analyses['currency_cross_analysis'] = self.analyze_currency_cross_weakness(currency_data)

            # Real Rates Decline Analysis
            debasement_analyses['real_rates_analysis'] = self.analyze_real_rates_decline(currency_data)

            # Liquidity Expansion Analysis
            debasement_analyses['liquidity_analysis'] = self.analyze_liquidity_expansion(currency_data)

            # Calculate composite sentiment
            sentiment_analysis = self.calculate_debasement_sentiment_composite(debasement_analyses)

            execution_time = (datetime.now() - start_time).total_seconds()

            # Build comprehensive result
            result = {
                'component_sentiment': sentiment_analysis['composite_score'],
                'component_confidence': sentiment_analysis['confidence'],
                'component_weight': 0.25,  # 25% weight in Gold composite
                'weighted_contribution': sentiment_analysis['composite_score'] * 0.25,

                'debasement_analysis': {
                    'dxy_weakness': debasement_analyses['dxy_analysis'],
                    'currency_cross_weakness': debasement_analyses['currency_cross_analysis'],
                    'real_rates_decline': debasement_analyses['real_rates_analysis'],
                    'liquidity_expansion': debasement_analyses['liquidity_analysis']
                },

                'market_context': {
                    'data_sources': len(currency_data),
                    'lookback_period_days': self.config['lookback_days'],
                    'primary_currency': 'USD',
                    'debasement_summary': self._create_debasement_summary(debasement_analyses),
                    'backtest_date': backtest_date or 'real_time'
                },

                'component_scores': sentiment_analysis['component_scores'],

                'execution_time_seconds': execution_time,
                'kpi_name': 'Currency_Debasement',
                'analysis_timestamp': datetime.now().isoformat()
            }

            print(f"✅ Currency Debasement Analysis completed: {result['component_sentiment']:.3f}")
            print(f"💵 {result['market_context']['debasement_summary']}")

            return result

        except Exception as e:
            print(f"❌ Currency debasement analysis failed: {e}")
            return self._create_error_result(f"Debasement analysis exception: {e}")

    def _create_debasement_summary(self, debasement_analyses: Dict) -> str:
        """Create human-readable debasement summary"""

        dxy_analysis = debasement_analyses.get('dxy_analysis', {})
        cross_analysis = debasement_analyses.get('currency_cross_analysis', {})
        real_rate_analysis = debasement_analyses.get('real_rates_analysis', {})

        dxy_trend = dxy_analysis.get('trend', 'unknown')
        real_rate_pct = real_rate_analysis.get('estimated_real_rate_pct', 0)
        cross_sentiment = cross_analysis.get('cross_sentiment', 0)

        if 'significant_weakness' in dxy_trend and real_rate_pct < -1:
            return "🟢 Strong USD debasement signals - DXY weak, negative real rates"
        elif 'weakness' in dxy_trend and cross_sentiment > 0.2:
            return "🟢 USD debasement evident - weakness across major currencies"
        elif 'strength' in dxy_trend and real_rate_pct > 2:
            return "🔴 USD strength signals - rising real rates, strong dollar"
        elif real_rate_pct < -1:
            return "🟡 Mixed debasement signals - negative real rates offset by currency strength"
        else:
            return "🟡 Neutral debasement environment"

    def _create_error_result(self, error_message: str) -> Dict:
        """Create error result with neutral sentiment"""
        return {
            'component_sentiment': 0.0,
            'component_confidence': 0.4,
            'component_weight': 0.25 * 0.5,  # Reduced weight for error
            'error': error_message,
            'kpi_name': 'Currency_Debasement',
            'analysis_timestamp': datetime.now().isoformat()
        }


# Test function
async def test_debasement_analyzer():
    """Test the currency debasement analyzer with historical dates"""
    analyzer = CurrencyDebasementAnalyzer()

    test_dates = [
        "2023-04-30",  # Apr 2023
        "2023-07-31",  # Jul 2023
        "2023-11-30"  # Nov 2023
    ]

    print("🧪 Testing Currency Debasement Analyzer")
    print("=" * 42)

    for date in test_dates:
        try:
            result = await analyzer.analyze_currency_debasement(date)
            print(f"\n📅 {date}:")
            print(f"   Sentiment: {result.get('component_sentiment', 0):.3f}")
            print(f"   Confidence: {result.get('component_confidence', 0):.1%}")
            print(f"   Summary: {result.get('market_context', {}).get('debasement_summary', 'N/A')}")
            dxy_info = result.get('debasement_analysis', {}).get('dxy_weakness', {})
            print(f"   DXY Level: {dxy_info.get('current_dxy_level', 0):.2f}")
        except Exception as e:
            print(f"❌ {date} failed: {e}")


if __name__ == "__main__":
    asyncio.run(test_debasement_analyzer())