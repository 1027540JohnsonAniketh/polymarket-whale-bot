"""Deep flow analysis combining options, dark pool, and congressional data.

Produces a unified FlowAnalysis result that strategies can consume to
determine directional bias and confidence for Polymarket trading.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from src.constants import CRYPTO_CORRELATED_TICKERS, Direction
from src.whales.client import UnusualWhalesClient
from src.whales.signals import SignalGenerator, WhaleSignal

logger = logging.getLogger(__name__)


@dataclass
class OptionsFlowSummary:
    """Summary of options flow for a set of tickers."""

    net_premium: float = 0.0
    put_call_ratio: float = 0.0
    unusual_volume_tickers: list[str] = field(default_factory=list)
    total_call_premium: float = 0.0
    total_put_premium: float = 0.0
    total_call_volume: int = 0
    total_put_volume: int = 0


@dataclass
class DarkPoolSummary:
    """Summary of dark pool activity for crypto-correlated tickers."""

    net_direction: Direction = Direction.UP
    large_prints_count: int = 0
    total_notional: float = 0.0
    buy_notional: float = 0.0
    sell_notional: float = 0.0
    block_trades: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class CongressSummary:
    """Summary of congressional trading activity."""

    buy_count: int = 0
    sell_count: int = 0
    notable_trades: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class FlowAnalysis:
    """Unified flow analysis result combining all data sources."""

    direction: Direction = Direction.UP
    confidence: float = 0.0
    options_summary: OptionsFlowSummary = field(default_factory=OptionsFlowSummary)
    dark_pool_summary: DarkPoolSummary = field(default_factory=DarkPoolSummary)
    congress_summary: CongressSummary = field(default_factory=CongressSummary)
    signals: list[WhaleSignal] = field(default_factory=list)
    confluence_count: int = 0  # Number of data sources agreeing on direction


class FlowAnalyzer:
    """Performs deep flow analysis across all Unusual Whales data sources.

    Combines options flow, dark pool, and congressional data to produce
    a unified directional bias with confidence scoring. Cross-signal
    confluence (multiple sources agreeing) boosts overall confidence.
    """

    def __init__(
        self,
        client: UnusualWhalesClient,
        signal_generator: SignalGenerator | None = None,
        tickers: list[str] | None = None,
    ):
        self._client = client
        self._signal_gen = signal_generator or SignalGenerator()
        self._tickers = tickers or list(CRYPTO_CORRELATED_TICKERS)

    async def analyze(self) -> FlowAnalysis:
        """Run full flow analysis across all data sources.

        Returns a FlowAnalysis with directional bias, confidence, and
        per-source summaries.
        """
        all_signals: list[WhaleSignal] = []

        # Gather data from all sources (best-effort — failures don't block)
        options_summary = await self._analyze_options_flow(all_signals)
        dark_pool_summary = await self._analyze_dark_pool(all_signals)
        congress_summary = await self._analyze_congress(all_signals)
        await self._analyze_insider(all_signals)

        # Compute composite direction and confidence
        direction, confidence = self._signal_gen.composite_score(all_signals)

        # Cross-signal confluence: count how many sources agree
        confluence = self._count_confluence(all_signals, direction)
        if confluence >= 3:
            confidence = min(1.0, confidence * 1.3)
        elif confluence >= 2:
            confidence = min(1.0, confidence * 1.15)

        return FlowAnalysis(
            direction=direction,
            confidence=round(confidence, 4),
            options_summary=options_summary,
            dark_pool_summary=dark_pool_summary,
            congress_summary=congress_summary,
            signals=all_signals,
            confluence_count=confluence,
        )

    # ── Options Flow ────────────────────────────────────────────────

    async def _analyze_options_flow(
        self, all_signals: list[WhaleSignal]
    ) -> OptionsFlowSummary:
        summary = OptionsFlowSummary()
        for ticker in self._tickers:
            try:
                data = await self._client.get_options_flow(ticker)
                signals = self._signal_gen.signals_from_options_flow(ticker, data)
                all_signals.extend(signals)

                # Aggregate premium data
                items = data.get("data", [])
                if not isinstance(items, list):
                    items = [items] if isinstance(items, dict) else []

                ticker_has_unusual = False
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    otype = str(item.get("option_type", "")).upper()
                    premium = float(item.get("premium", 0))
                    volume = int(item.get("volume", 0))
                    avg_volume = int(item.get("avg_volume", volume))

                    if otype == "CALL":
                        summary.total_call_premium += premium
                        summary.total_call_volume += volume
                    elif otype == "PUT":
                        summary.total_put_premium += premium
                        summary.total_put_volume += volume

                    if avg_volume > 0 and volume > avg_volume * 2:
                        ticker_has_unusual = True

                if ticker_has_unusual:
                    summary.unusual_volume_tickers.append(ticker)

            except Exception:
                logger.warning("Failed to fetch options flow for %s", ticker, exc_info=True)

        total_premium = summary.total_call_premium + summary.total_put_premium
        summary.net_premium = summary.total_call_premium - summary.total_put_premium
        if summary.total_call_volume > 0:
            summary.put_call_ratio = round(
                summary.total_put_volume / summary.total_call_volume, 4
            )
        return summary

    # ── Dark Pool ───────────────────────────────────────────────────

    async def _analyze_dark_pool(
        self, all_signals: list[WhaleSignal]
    ) -> DarkPoolSummary:
        summary = DarkPoolSummary()
        try:
            data = await self._client.get_dark_pool_recent()
            signals = self._signal_gen.signals_from_dark_pool(data)
            all_signals.extend(signals)

            items = data.get("data", [])
            if not isinstance(items, list):
                items = []

            for tx in items:
                if not isinstance(tx, dict):
                    continue
                ticker = str(tx.get("ticker", "")).upper()
                if ticker not in {t.upper() for t in self._tickers}:
                    continue

                price = float(tx.get("price", 0))
                size = float(tx.get("size", 0))
                notional = price * size
                tracking = str(tx.get("tracking_type", "")).upper()

                if notional >= 500_000:
                    summary.large_prints_count += 1
                    summary.total_notional += notional

                    if tracking in ("BUY", "ABOVE_ASK", "AT_ASK"):
                        summary.buy_notional += notional
                    elif tracking in ("SELL", "BELOW_BID", "AT_BID"):
                        summary.sell_notional += notional

                    # Block trades (>$1M)
                    if notional >= 1_000_000:
                        summary.block_trades.append(
                            {"ticker": ticker, "notional": notional, "tracking": tracking}
                        )

            summary.net_direction = (
                Direction.UP
                if summary.buy_notional >= summary.sell_notional
                else Direction.DOWN
            )
        except Exception:
            logger.warning("Failed to fetch dark pool data", exc_info=True)

        return summary

    # ── Congressional Trading ───────────────────────────────────────

    async def _analyze_congress(
        self, all_signals: list[WhaleSignal]
    ) -> CongressSummary:
        summary = CongressSummary()
        try:
            data = await self._client.get_congress_recent_trades()
            signals = self._signal_gen.signals_from_congress(data)
            all_signals.extend(signals)

            items = data.get("data", [])
            if not isinstance(items, list):
                items = []

            for trade in items:
                if not isinstance(trade, dict):
                    continue
                ticker = str(trade.get("ticker", "")).upper()
                if ticker not in {t.upper() for t in self._tickers}:
                    continue

                tx_type = str(trade.get("transaction_type", "")).upper()
                if "PURCHASE" in tx_type or "BUY" in tx_type:
                    summary.buy_count += 1
                    summary.notable_trades.append(trade)
                elif "SALE" in tx_type or "SELL" in tx_type:
                    summary.sell_count += 1
                    summary.notable_trades.append(trade)

        except Exception:
            logger.warning("Failed to fetch congressional trade data", exc_info=True)

        return summary

    # ── Insider Trading ─────────────────────────────────────────────

    async def _analyze_insider(self, all_signals: list[WhaleSignal]) -> None:
        try:
            data = await self._client.get_insider_recent()
            signals = self._signal_gen.signals_from_insider(data)
            all_signals.extend(signals)
        except Exception:
            logger.warning("Failed to fetch insider data", exc_info=True)

    # ── Confluence ──────────────────────────────────────────────────

    @staticmethod
    def _count_confluence(signals: list[WhaleSignal], direction: Direction) -> int:
        """Count how many distinct signal *sources* agree on the given direction."""
        sources = set()
        for sig in signals:
            if sig.direction == direction:
                # Group by source category
                st = sig.signal_type.value
                if "FLOW" in st:
                    sources.add("options")
                elif "DARK_POOL" in st:
                    sources.add("darkpool")
                elif "CONGRESS" in st:
                    sources.add("congress")
                elif "INSIDER" in st:
                    sources.add("insider")
        return len(sources)
