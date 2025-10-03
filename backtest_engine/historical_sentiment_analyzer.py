# historical_sentiment_analyzer.py
# Main orchestrator for historical sentiment analysis across all asset classes

import asyncio
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import logging
import json

logger = logging.getLogger(__name__)


class HistoricalSentimentAnalyzer:
    """
    Orchestrates all KPI calculations for specific historical dates
    Coordinates 15 historical KPIs across 4 asset classes
    """

    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        self.cache = {}

        # Import all KPI analyzers (will be imported when needed)
        self.analyzers = {}

        logger.info("Historical Sentiment Analyzer initialized")
        logger.info(f"Target KPI coverage: 15/18 (83.3%)")

    def _default_config(self) -> Dict:
        return {
            'confidence_threshold': 0.6,
            'cache_results': True,
            'max_retry_attempts': 3,
            'timeout_seconds': 300,
            'kpi_weights': {
                'nifty_50': {
                    'technical_analysis': 0.30,
                    'fii_dii_flows': 0.35,
                    'global_factors': 0.05,
                    'market_sentiment': 0.20,
                    'rbi_policy': 0.10
                },
                'gold': {
                    'technical_momentum': 0.25,
                    'real_interest_rates': 0.25,
                    'cot_positioning': 0.15,
                    'currency_debasement': 0.10,
                    'central_bank_buying': 0.25  # Will use proxy
                },
                'bitcoin': {
                    'micro_momentum': 0.30,
                    'funding_basis': 0.35,
                    'orderflow': 0.35
                },
                'reit': {
                    'technical_momentum': 0.40,
                    'yield_spread': 0.30,
                    'accumulation_flow': 0.30
                }
            }
        }

    async def get_sentiment_for_date(self, backtest_date: str) -> Dict[str, float]:
        """
        Generate complete sentiment scores for all 4 assets as of specific historical date

        Args:
            backtest_date: Date in 'YYYY-MM-DD' format

        Returns:
            Dict with sentiment scores: {"NIFTY50": 0.23, "GOLD": -0.15, "BITCOIN": 0.45, "REIT": 0.12}
        """
        logger.info(f"🧠 Analyzing sentiment for date: {backtest_date}")

        try:
            # Validate date
            target_date = pd.to_datetime(backtest_date)
            if target_date > pd.Timestamp.now():
                raise ValueError(f"Cannot analyze future date: {backtest_date}")

            # Check cache first
            cache_key = f"sentiment_{backtest_date}"
            if self.config['cache_results'] and cache_key in self.cache:
                logger.info(f"Using cached sentiment for {backtest_date}")
                return self.cache[cache_key]

            # Initialize analyzers
            await self._initialize_analyzers()

            # Run all asset class analyses concurrently
            tasks = [
                self._analyze_nifty_sentiment(backtest_date),
                self._analyze_gold_sentiment(backtest_date),
                self._analyze_bitcoin_sentiment(backtest_date),
                self._analyze_reit_sentiment(backtest_date)
            ]

            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Process results
            sentiment_scores = {}
            asset_names = ['NIFTY50', 'GOLD', 'BITCOIN', 'REIT']

            for i, (asset, result) in enumerate(zip(asset_names, results)):
                if isinstance(result, Exception):
                    logger.error(f"Error analyzing {asset}: {result}")
                    sentiment_scores[asset] = 0.0  # Neutral fallback
                else:
                    sentiment_scores[asset] = float(result)

            # Cache results
            if self.config['cache_results']:
                self.cache[cache_key] = sentiment_scores

            logger.info(f"✅ Sentiment analysis complete for {backtest_date}")
            logger.info(f"Scores: {sentiment_scores}")

            return sentiment_scores

        except Exception as e:
            logger.error(f"Failed to analyze sentiment for {backtest_date}: {e}")
            # Return neutral fallback
            return {"NIFTY50": 0.0, "GOLD": 0.0, "BITCOIN": 0.0, "REIT": 0.0}

    async def _initialize_analyzers(self):
        """Initialize all KPI analyzer instances"""
        if self.analyzers:
            return  # Already initialized

        try:
            # NIFTY 50 analyzers
            from kpi_calculators.nifty_kpis.nifty_technical_analyzer import NiftyTechnicalAnalyzer
            from kpi_calculators.nifty_kpis.fii_dii_flows_analyzer import FIIDIIFlowsAnalyzer
            from kpi_calculators.nifty_kpis.global_factors_analyzer import GlobalFactorsAnalyzer
            from kpi_calculators.nifty_kpis.market_sentiment_analyzer import MarketSentimentAnalyzer
            from kpi_calculators.nifty_kpis.rbi_policy_analyzer import RBIInterestRatesAnalyzer

            # Gold analyzers
            from kpi_calculators.gold_kpis.gold_momentum_analyzer import GoldMomentumAnalyzer
            from kpi_calculators.gold_kpis.real_interest_rate_sentiment import RealRateSentimentScorer
            from kpi_calculators.gold_kpis.cot_positioning_analyzer import ProfessionalPositioningAnalyzer
            from kpi_calculators.gold_kpis.currency_debasement_analyzer import CurrencyDebasementAnalyzer

            # Bitcoin analyzers
            from kpi_calculators.bitcoin_kpis.btc_micro_momentum import BitcoinMicroMomentumAnalyzer
            from kpi_calculators.bitcoin_kpis.btc_funding_basis import BitcoinFundingBasisAnalyzer
            from kpi_calculators.bitcoin_kpis.btc_orderflow import BitcoinOrderflowAnalyzer

            # REIT analyzers
            from kpi_calculators.reit_kpis.reit_technical_momentum_original import REITTechnicalAnalyzer
            from kpi_calculators.reit_kpis.reit_yield_spread_original import REITYieldSpreadAnalyzer
            from kpi_calculators.reit_kpis.reit_accumulation_flow_original import REITAccumulationAnalyzer

            # Initialize instances
            self.analyzers = {
                'nifty': {
                    'technical': NiftyTechnicalAnalyzer(),
                    'fii_dii': FIIDIIFlowsAnalyzer(),
                    'global': GlobalFactorsAnalyzer(),
                    'sentiment': MarketSentimentAnalyzer(),
                    'rbi': RBIInterestRatesAnalyzer()
                },
                'gold': {
                    'momentum': GoldMomentumAnalyzer(),
                    'real_rates': RealRateSentimentScorer(),
                    'cot': ProfessionalPositioningAnalyzer(),
                    'currency': CurrencyDebasementAnalyzer()
                },
                'bitcoin': {
                    'micro_momentum': BitcoinMicroMomentumAnalyzer(),
                    'funding': BitcoinFundingBasisAnalyzer(),
                    'orderflow': BitcoinOrderflowAnalyzer()
                },
                'reit': {
                    'technical': REITTechnicalAnalyzer(),
                    'yield_spread': REITYieldSpreadAnalyzer(),
                    'accumulation': REITAccumulationAnalyzer()
                }
            }

            logger.info("All KPI analyzers initialized successfully")

        except ImportError as e:
            logger.error(f"Failed to import analyzers: {e}")
            raise

    async def _analyze_nifty_sentiment(self, backtest_date: str) -> float:
        """Analyze NIFTY 50 sentiment using 5 KPIs"""
        logger.info(f"📈 Analyzing NIFTY 50 sentiment for {backtest_date}")

        weights = self.config['kpi_weights']['nifty_50']
        total_weighted_sentiment = 0.0
        total_weight = 0.0

        try:
            # Technical Analysis (30%)
            tech_result = await self.analyzers['nifty']['technical'].analyze_technical_sentiment(backtest_date)
            if tech_result and 'component_sentiment' in tech_result:
                sentiment = tech_result['component_sentiment']
                confidence = tech_result.get('component_confidence', 0.8)
                adjusted_weight = weights['technical_analysis'] * confidence
                total_weighted_sentiment += sentiment * adjusted_weight
                total_weight += adjusted_weight
                logger.debug(f"NIFTY Technical: {sentiment:.3f} (weight: {adjusted_weight:.3f})")
        except Exception as e:
            logger.warning(f"NIFTY Technical analysis failed: {e}")

        try:
            # FII/DII Flows (35%)
            flows_result = await self.analyzers['nifty']['fii_dii'].analyze_fii_dii_sentiment(backtest_date)
            if flows_result and 'component_sentiment' in flows_result:
                sentiment = flows_result['component_sentiment']
                confidence = flows_result.get('component_confidence', 0.8)
                adjusted_weight = weights['fii_dii_flows'] * confidence
                total_weighted_sentiment += sentiment * adjusted_weight
                total_weight += adjusted_weight
                logger.debug(f"NIFTY FII/DII: {sentiment:.3f} (weight: {adjusted_weight:.3f})")
        except Exception as e:
            logger.warning(f"NIFTY FII/DII analysis failed: {e}")

        try:
            # Global Factors (5%)
            global_result = await self.analyzers['nifty']['global'].analyze_global_factors_sentiment(backtest_date)
            if global_result and 'component_sentiment' in global_result:
                sentiment = global_result['component_sentiment']
                confidence = global_result.get('component_confidence', 0.7)
                adjusted_weight = weights['global_factors'] * confidence
                total_weighted_sentiment += sentiment * adjusted_weight
                total_weight += adjusted_weight
                logger.debug(f"NIFTY Global: {sentiment:.3f} (weight: {adjusted_weight:.3f})")
        except Exception as e:
            logger.warning(f"NIFTY Global analysis failed: {e}")

        try:
            # Market Sentiment/VIX (20%)
            vix_result = await self.analyzers['nifty']['sentiment'].analyze_market_sentiment(backtest_date)
            if vix_result and 'component_sentiment' in vix_result:
                sentiment = vix_result['component_sentiment']
                confidence = vix_result.get('component_confidence', 0.7)
                adjusted_weight = weights['market_sentiment'] * confidence
                total_weighted_sentiment += sentiment * adjusted_weight
                total_weight += adjusted_weight
                logger.debug(f"NIFTY VIX: {sentiment:.3f} (weight: {adjusted_weight:.3f})")
        except Exception as e:
            logger.warning(f"NIFTY VIX analysis failed: {e}")

        try:
            # RBI Policy (10%)
            rbi_result = await self.analyzers['nifty']['rbi'].analyze_rbi_policy_sentiment(backtest_date)
            if rbi_result and 'component_sentiment' in rbi_result:
                sentiment = rbi_result['component_sentiment']
                confidence = rbi_result.get('component_confidence', 0.6)
                adjusted_weight = weights['rbi_policy'] * confidence
                total_weighted_sentiment += sentiment * adjusted_weight
                total_weight += adjusted_weight
                logger.debug(f"NIFTY RBI: {sentiment:.3f} (weight: {adjusted_weight:.3f})")
        except Exception as e:
            logger.warning(f"NIFTY RBI analysis failed: {e}")

        # Calculate final sentiment
        if total_weight > 0:
            final_sentiment = total_weighted_sentiment / total_weight
        else:
            final_sentiment = 0.0
            logger.warning("No valid NIFTY KPIs available, using neutral sentiment")

        logger.info(f"NIFTY 50 Final Sentiment: {final_sentiment:.3f}")
        return max(-1.0, min(1.0, final_sentiment))

    async def _analyze_gold_sentiment(self, backtest_date: str) -> float:
        """Analyze Gold sentiment using 4 KPIs + 1 proxy"""
        logger.info(f"🥇 Analyzing Gold sentiment for {backtest_date}")

        weights = self.config['kpi_weights']['gold']
        total_weighted_sentiment = 0.0
        total_weight = 0.0

        try:
            # Technical Momentum (25%)
            momentum_result = await self.analyzers['gold']['momentum'].analyze_gold_momentum(backtest_date)
            if momentum_result and 'component_sentiment' in momentum_result:
                sentiment = momentum_result['component_sentiment']
                confidence = momentum_result.get('component_confidence', 0.8)
                adjusted_weight = weights['technical_momentum'] * confidence
                total_weighted_sentiment += sentiment * adjusted_weight
                total_weight += adjusted_weight
                logger.debug(f"Gold Technical: {sentiment:.3f} (weight: {adjusted_weight:.3f})")
        except Exception as e:
            logger.warning(f"Gold momentum analysis failed: {e}")

        try:
            # Real Interest Rates (25%)
            rates_result = await self.analyzers['gold']['real_rates'].analyze_real_rates_sentiment(backtest_date)
            if rates_result and 'sentiment' in rates_result:
                sentiment = rates_result['sentiment']
                confidence = rates_result.get('confidence', 0.8)
                adjusted_weight = weights['real_interest_rates'] * confidence
                total_weighted_sentiment += sentiment * adjusted_weight
                total_weight += adjusted_weight
                logger.debug(f"Gold Real Rates: {sentiment:.3f} (weight: {adjusted_weight:.3f})")
        except Exception as e:
            logger.warning(f"Gold real rates analysis failed: {e}")

        try:
            # COT Positioning (15%)
            cot_result = await self.analyzers['gold']['cot'].analyze_professional_positioning(backtest_date)
            if cot_result and 'sentiment' in cot_result:
                sentiment = cot_result['sentiment']
                confidence = cot_result.get('confidence', 0.7)
                adjusted_weight = weights['cot_positioning'] * confidence
                total_weighted_sentiment += sentiment * adjusted_weight
                total_weight += adjusted_weight
                logger.debug(f"Gold COT: {sentiment:.3f} (weight: {adjusted_weight:.3f})")
        except Exception as e:
            logger.warning(f"Gold COT analysis failed: {e}")

        try:
            # Currency Debasement (10%)
            currency_result = await self.analyzers['gold']['currency'].analyze_currency_debasement_risk(backtest_date)
            if currency_result and 'sentiment' in currency_result:
                sentiment = currency_result['sentiment']
                confidence = currency_result.get('confidence', 0.7)
                adjusted_weight = weights['currency_debasement'] * confidence
                total_weighted_sentiment += sentiment * adjusted_weight
                total_weight += adjusted_weight
                logger.debug(f"Gold Currency: {sentiment:.3f} (weight: {adjusted_weight:.3f})")
        except Exception as e:
            logger.warning(f"Gold currency analysis failed: {e}")

        try:
            # Central Bank Buying Proxy (25%) - Use volatility-based proxy
            cb_proxy_sentiment = await self._create_gold_cb_sentiment_proxy(backtest_date)
            confidence = 0.6  # Lower confidence for proxy
            adjusted_weight = weights['central_bank_buying'] * confidence
            total_weighted_sentiment += cb_proxy_sentiment * adjusted_weight
            total_weight += adjusted_weight
            logger.debug(f"Gold CB Proxy: {cb_proxy_sentiment:.3f} (weight: {adjusted_weight:.3f})")
        except Exception as e:
            logger.warning(f"Gold CB proxy failed: {e}")

        # Calculate final sentiment
        if total_weight > 0:
            final_sentiment = total_weighted_sentiment / total_weight
        else:
            final_sentiment = 0.0
            logger.warning("No valid Gold KPIs available, using neutral sentiment")

        logger.info(f"Gold Final Sentiment: {final_sentiment:.3f}")
        return max(-1.0, min(1.0, final_sentiment))

    async def _analyze_bitcoin_sentiment(self, backtest_date: str) -> float:
        """Analyze Bitcoin sentiment using 3 KPIs"""
        logger.info(f"₿ Analyzing Bitcoin sentiment for {backtest_date}")

        weights = self.config['kpi_weights']['bitcoin']
        total_weighted_sentiment = 0.0
        total_weight = 0.0

        try:
            # Micro Momentum (30%)
            momentum_result = await self.analyzers['bitcoin']['micro_momentum'].analyze_micro_momentum(backtest_date)
            if momentum_result and 'component_sentiment' in momentum_result:
                sentiment = momentum_result['component_sentiment']
                confidence = momentum_result.get('component_confidence', 0.8)
                adjusted_weight = weights['micro_momentum'] * confidence
                total_weighted_sentiment += sentiment * adjusted_weight
                total_weight += adjusted_weight
                logger.debug(f"BTC Micro Momentum: {sentiment:.3f} (weight: {adjusted_weight:.3f})")
        except Exception as e:
            logger.warning(f"Bitcoin micro momentum analysis failed: {e}")

        try:
            # Funding/Basis (35%)
            funding_result = await self.analyzers['bitcoin']['funding'].analyze_funding_basis(backtest_date)
            if funding_result and 'component_sentiment' in funding_result:
                sentiment = funding_result['component_sentiment']
                confidence = funding_result.get('component_confidence', 0.8)
                adjusted_weight = weights['funding_basis'] * confidence
                total_weighted_sentiment += sentiment * adjusted_weight
                total_weight += adjusted_weight
                logger.debug(f"BTC Funding: {sentiment:.3f} (weight: {adjusted_weight:.3f})")
        except Exception as e:
            logger.warning(f"Bitcoin funding analysis failed: {e}")

        try:
            # Orderflow (35%)
            orderflow_result = await self.analyzers['bitcoin']['orderflow'].analyze_orderflow_sentiment(backtest_date)
            if orderflow_result and 'component_sentiment' in orderflow_result:
                sentiment = orderflow_result['component_sentiment']
                confidence = orderflow_result.get('component_confidence', 0.8)
                adjusted_weight = weights['orderflow'] * confidence
                total_weighted_sentiment += sentiment * adjusted_weight
                total_weight += adjusted_weight
                logger.debug(f"BTC Orderflow: {sentiment:.3f} (weight: {adjusted_weight:.3f})")
        except Exception as e:
            logger.warning(f"Bitcoin orderflow analysis failed: {e}")

        # Calculate final sentiment
        if total_weight > 0:
            final_sentiment = total_weighted_sentiment / total_weight
        else:
            final_sentiment = 0.0
            logger.warning("No valid Bitcoin KPIs available, using neutral sentiment")

        logger.info(f"Bitcoin Final Sentiment: {final_sentiment:.3f}")
        return max(-1.0, min(1.0, final_sentiment))

    async def _analyze_reit_sentiment(self, backtest_date: str) -> float:
        """Analyze REIT sentiment using 3 KPIs"""
        logger.info(f"🏢 Analyzing REIT sentiment for {backtest_date}")

        weights = self.config['kpi_weights']['reit']
        total_weighted_sentiment = 0.0
        total_weight = 0.0

        try:
            # Technical Momentum (40%)
            tech_result = await self.analyzers['reit']['technical'].analyze_reit_technical_sentiment(backtest_date)
            if tech_result and 'component_sentiment' in tech_result:
                sentiment = tech_result['component_sentiment']
                confidence = tech_result.get('component_confidence', 0.7)
                adjusted_weight = weights['technical_momentum'] * confidence
                total_weighted_sentiment += sentiment * adjusted_weight
                total_weight += adjusted_weight
                logger.debug(f"REIT Technical: {sentiment:.3f} (weight: {adjusted_weight:.3f})")
        except Exception as e:
            logger.warning(f"REIT technical analysis failed: {e}")

        try:
            # Yield Spread (30%)
            yield_result = await self.analyzers['reit']['yield_spread'].analyze_yield_spread_sentiment(backtest_date)
            if yield_result and 'component_sentiment' in yield_result:
                sentiment = yield_result['component_sentiment']
                confidence = yield_result.get('component_confidence', 0.7)
                adjusted_weight = weights['yield_spread'] * confidence
                total_weighted_sentiment += sentiment * adjusted_weight
                total_weight += adjusted_weight
                logger.debug(f"REIT Yield: {sentiment:.3f} (weight: {adjusted_weight:.3f})")
        except Exception as e:
            logger.warning(f"REIT yield spread analysis failed: {e}")

        try:
            # Accumulation Flow (30%)
            flow_result = await self.analyzers['reit']['accumulation'].analyze_accumulation_flow_sentiment(
                backtest_date)
            if flow_result and 'component_sentiment' in flow_result:
                sentiment = flow_result['component_sentiment']
                confidence = flow_result.get('component_confidence', 0.7)
                adjusted_weight = weights['accumulation_flow'] * confidence
                total_weighted_sentiment += sentiment * adjusted_weight
                total_weight += adjusted_weight
                logger.debug(f"REIT Flow: {sentiment:.3f} (weight: {adjusted_weight:.3f})")
        except Exception as e:
            logger.warning(f"REIT accumulation analysis failed: {e}")

        # Calculate final sentiment
        if total_weight > 0:
            final_sentiment = total_weighted_sentiment / total_weight
        else:
            final_sentiment = 0.0
            logger.warning("No valid REIT KPIs available, using neutral sentiment")

        logger.info(f"REIT Final Sentiment: {final_sentiment:.3f}")
        return max(-1.0, min(1.0, final_sentiment))

    async def _create_gold_cb_sentiment_proxy(self, backtest_date: str) -> float:
        """Create Central Bank buying proxy from gold volatility and momentum"""
        try:
            import yfinance as yf

            # Get gold data
            end_date = pd.to_datetime(backtest_date)
            start_date = end_date - pd.Timedelta(days=60)

            gold = yf.Ticker("GC=F")
            hist = gold.history(start=start_date.strftime('%Y-%m-%d'),
                                end=end_date.strftime('%Y-%m-%d'))

            if hist.empty:
                return 0.0

            # Calculate momentum and volatility
            returns = hist['Close'].pct_change().dropna()

            # 1-month momentum
            momentum = (hist['Close'].iloc[-1] - hist['Close'].iloc[-21]) / hist['Close'].iloc[-21]

            # Volatility (higher vol suggests uncertainty -> CB buying)
            volatility = returns.std() * np.sqrt(252)

            # Volume trend (if available)
            volume_trend = 0.0
            if 'Volume' in hist.columns and not hist['Volume'].empty:
                volume_ma = hist['Volume'].rolling(10).mean()
                if len(volume_ma) >= 20:
                    volume_trend = (volume_ma.iloc[-1] - volume_ma.iloc[-10]) / volume_ma.iloc[-10]

            # Combine signals
            # High volatility + positive momentum + volume increase = bullish CB buying proxy
            volatility_signal = min(1.0, volatility / 0.25)  # Normalize vol (25% = max signal)
            momentum_signal = np.tanh(momentum * 10)  # Scale momentum
            volume_signal = np.tanh(volume_trend * 5)  # Scale volume trend

            # Weighted combination
            proxy_sentiment = (volatility_signal * 0.4 + momentum_signal * 0.4 + volume_signal * 0.2) * 0.5

            return max(-0.5, min(0.5, proxy_sentiment))  # Cap proxy at ±0.5

        except Exception as e:
            logger.warning(f"Gold CB proxy calculation failed: {e}")
            return 0.0

    async def get_sentiment_batch(self, date_list: List[str]) -> Dict[str, Dict[str, float]]:
        """
        Get sentiment scores for multiple dates efficiently

        Args:
            date_list: List of dates in 'YYYY-MM-DD' format

        Returns:
            Dict mapping dates to sentiment scores
        """
        logger.info(f"Batch analyzing sentiment for {len(date_list)} dates")

        results = {}
        for date in date_list:
            try:
                sentiment = await self.get_sentiment_for_date(date)
                results[date] = sentiment
                logger.info(f"✅ Completed {date}: {sentiment}")
            except Exception as e:
                logger.error(f"Failed {date}: {e}")
                results[date] = {"NIFTY50": 0.0, "GOLD": 0.0, "BITCOIN": 0.0, "REIT": 0.0}

        return results


# Example usage and testing
async def test_historical_sentiment():
    """Test the historical sentiment analyzer"""
    analyzer = HistoricalSentimentAnalyzer()

    test_dates = [
        "2023-01-31",  # January
        "2023-06-30",  # Mid-year
        "2023-12-31"  # Year-end
    ]

    print("🧪 Testing Historical Sentiment Analysis")
    print("=" * 50)

    for date in test_dates:
        print(f"\nTesting date: {date}")
        try:
            sentiments = await analyzer.get_sentiment_for_date(date)
            print(f"Results: {sentiments}")
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    asyncio.run(test_historical_sentiment())