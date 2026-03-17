"""
YES+NO arbitrage detection for Polymarket prediction markets.

Core Logic:
    In a binary prediction market, YES + NO must resolve to exactly $1.00.
    If the best ask for YES + best ask for NO < $1.00, buying both sides
    guarantees a profit of $1.00 - (YES_ask + NO_ask) per pair.

    Edge = 1.0 - (yes_best_ask + no_best_ask)

    This is a pure arbitrage with zero directional risk — one side always
    resolves to $1.00 and the other to $0.00.

Approaches:
    1. **Buy Both Sides**: Immediately buy YES + NO at market asks.
       Profit is guaranteed but requires sufficient liquidity on both sides.
    2. **Limit Order**: Place limit orders slightly below best ask on both sides.
       Higher expected profit but risk of partial fills.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class ArbitrageApproach(str, Enum):
    """Execution approach for arbitrage trades."""

    BUY_BOTH = "buy_both"       # Market buy both YES and NO
    LIMIT_ORDER = "limit_order"  # Place limit orders on both sides


@dataclass
class ArbitrageSignal:
    """Signal generated when an arbitrage opportunity is detected.

    Attributes:
        signal_id: Unique identifier for this signal.
        market_id: Polymarket condition ID.
        market_slug: Human-readable market identifier.
        yes_token_id: Token ID for the YES outcome.
        no_token_id: Token ID for the NO outcome.
        yes_price: Best ask price for YES token.
        no_price: Best ask price for NO token.
        edge: Guaranteed profit per pair = 1.0 - (yes_price + no_price).
        recommended_size: Number of pairs to buy (from Kelly sizing).
        recommended_size_usd: Dollar value of recommended position.
        approach: Execution approach to use.
        yes_depth: Available liquidity at yes best ask.
        no_depth: Available liquidity at no best ask.
        max_executable_pairs: Max pairs given available liquidity.
        timestamp: When the opportunity was detected.
        expires_at: Signal expiry (arbitrage opportunities are fleeting).
    """

    signal_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    market_id: str = ""
    market_slug: str = ""
    yes_token_id: str = ""
    no_token_id: str = ""
    yes_price: float = 0.0
    no_price: float = 0.0
    edge: float = 0.0
    recommended_size: float = 0.0
    recommended_size_usd: float = 0.0
    approach: ArbitrageApproach = ArbitrageApproach.BUY_BOTH
    yes_depth: float = 0.0
    no_depth: float = 0.0
    max_executable_pairs: float = 0.0
    timestamp: float = field(default_factory=time.time)
    expires_at: float = 0.0

    @property
    def is_expired(self) -> bool:
        return time.time() > self.expires_at if self.expires_at > 0 else False

    @property
    def total_cost(self) -> float:
        return self.yes_price + self.no_price

    @property
    def profit_per_pair(self) -> float:
        return self.edge

    @property
    def expected_profit_usd(self) -> float:
        return self.edge * self.recommended_size


@dataclass
class ArbitrageRecord:
    """Historical record of an arbitrage opportunity (hit or miss)."""

    signal: ArbitrageSignal
    executed: bool = False
    fill_yes_price: float = 0.0
    fill_no_price: float = 0.0
    realized_edge: float = 0.0
    resolved: bool = False
    pnl: float = 0.0


class ArbitrageDetector:
    """Scans Polymarket orderbooks for YES+NO < $1 arbitrage opportunities.

    The detector monitors all active markets and generates ArbitrageSignal
    objects when the combined best ask prices for YES and NO tokens fall
    below $1.00 by at least the configured minimum edge.

    Accepts either a :class:`Config` object or individual keyword arguments.

    Args:
        config: Optional Config object (reads min_edge, max_position_size_usd,
            kelly_fraction from strategy/risk sub-configs).
        min_edge: Minimum arbitrage edge to signal (default 0.02 = 2%).
        max_position_usd: Maximum position size in USD per opportunity.
        signal_ttl_seconds: How long a signal remains valid.
        approach: Default execution approach.
        kelly_fraction: Fraction of Kelly criterion to use for sizing.
        max_signals_history: Max historical signals to retain.
    """

    def __init__(
        self,
        config: Any = None,
        min_edge: float = 0.02,
        max_position_usd: float = 1000.0,
        signal_ttl_seconds: float = 30.0,
        approach: ArbitrageApproach = ArbitrageApproach.BUY_BOTH,
        kelly_fraction: float = 0.25,
        max_signals_history: int = 10000,
    ) -> None:
        # Support Config object as first positional arg
        if config is not None and hasattr(config, "strategy"):
            min_edge = getattr(config.strategy, "min_edge", min_edge)
            max_position_usd = getattr(config.strategy, "max_position_size_usd", max_position_usd)
            kelly_fraction = getattr(config.risk, "kelly_fraction", kelly_fraction)

        self.min_edge = min_edge
        self.max_position_usd = max_position_usd
        self.signal_ttl_seconds = signal_ttl_seconds
        self.approach = approach
        self.kelly_fraction = kelly_fraction

        # Active signals keyed by market_id
        self._active_signals: dict[str, ArbitrageSignal] = {}

        # Historical tracking for hit-rate calculation
        self._history: deque[ArbitrageRecord] = deque(maxlen=max_signals_history)

        # Stats
        self._total_scanned: int = 0
        self._total_detected: int = 0
        self._total_executed: int = 0
        self._total_profitable: int = 0

    def scan_orderbooks(self, orderbooks: dict[str, Any]) -> list[ArbitrageSignal]:
        """Synchronously scan a dict of pre-fetched orderbooks for arbitrage.

        This is a convenience method for use with pre-fetched best-ask data.
        Each entry in *orderbooks* should be a dict with at least:
            market_id, yes_best_ask, no_best_ask, yes_token_id, no_token_id.
        Optionally: slug, yes_best_bid, no_best_bid.

        Args:
            orderbooks: Mapping of market_id → market data dict.

        Returns:
            List of ArbitrageSignal sorted by edge descending.
        """
        signals: list[ArbitrageSignal] = []

        for market_id, data in orderbooks.items():
            self._total_scanned += 1

            yes_ask = data.get("yes_best_ask")
            no_ask = data.get("no_best_ask")
            if yes_ask is None or no_ask is None:
                continue

            total_cost = yes_ask + no_ask
            edge = 1.0 - total_cost
            if edge < self.min_edge:
                self._active_signals.pop(market_id, None)
                continue

            # Size calculation
            recommended_size = self._calculate_size(edge, float("inf"))
            recommended_size_usd = min(recommended_size * total_cost, self.max_position_usd)

            signal = ArbitrageSignal(
                market_id=data.get("market_id", market_id),
                market_slug=data.get("slug", market_id),
                yes_token_id=data.get("yes_token_id", ""),
                no_token_id=data.get("no_token_id", ""),
                yes_price=yes_ask,
                no_price=no_ask,
                edge=edge,
                recommended_size=recommended_size,
                recommended_size_usd=recommended_size_usd,
                approach=self.approach,
                expires_at=time.time() + self.signal_ttl_seconds,
            )

            self._active_signals[market_id] = signal
            self._total_detected += 1
            signals.append(signal)

            logger.info(
                "Arbitrage detected: %s edge=%.4f yes=%.4f no=%.4f",
                data.get("slug", market_id),
                edge,
                yes_ask,
                no_ask,
            )

        signals.sort(key=lambda s: s.edge, reverse=True)
        return signals

    async def scan_market(
        self,
        market_id: str,
        market_slug: str,
        yes_token_id: str,
        no_token_id: str,
        yes_orderbook: dict[str, Any],
        no_orderbook: dict[str, Any],
    ) -> ArbitrageSignal | None:
        """Scan a single market for arbitrage opportunity.

        Args:
            market_id: Polymarket condition ID.
            market_slug: Human-readable market slug.
            yes_token_id: Token ID for YES outcome.
            no_token_id: Token ID for NO outcome.
            yes_orderbook: Orderbook dict with 'asks' list of [price, size].
            no_orderbook: Orderbook dict with 'asks' list of [price, size].

        Returns:
            ArbitrageSignal if opportunity found, None otherwise.
        """
        self._total_scanned += 1

        yes_best_ask = self._get_best_ask(yes_orderbook)
        no_best_ask = self._get_best_ask(no_orderbook)

        if yes_best_ask is None or no_best_ask is None:
            return None

        total_cost = yes_best_ask + no_best_ask
        edge = 1.0 - total_cost

        if edge < self.min_edge:
            # Remove stale signal if edge has collapsed
            self._active_signals.pop(market_id, None)
            return None

        # Calculate available liquidity
        yes_depth = self._get_depth_at_best(yes_orderbook)
        no_depth = self._get_depth_at_best(no_orderbook)
        max_executable_pairs = min(yes_depth, no_depth)

        # Size using simplified Kelly for pure arbitrage
        # For guaranteed arb: win_prob ≈ 1.0, but account for execution risk
        recommended_size = self._calculate_size(edge, max_executable_pairs)
        recommended_size_usd = recommended_size * total_cost

        signal = ArbitrageSignal(
            market_id=market_id,
            market_slug=market_slug,
            yes_token_id=yes_token_id,
            no_token_id=no_token_id,
            yes_price=yes_best_ask,
            no_price=no_best_ask,
            edge=edge,
            recommended_size=recommended_size,
            recommended_size_usd=recommended_size_usd,
            approach=self.approach,
            yes_depth=yes_depth,
            no_depth=no_depth,
            max_executable_pairs=max_executable_pairs,
            expires_at=time.time() + self.signal_ttl_seconds,
        )

        self._active_signals[market_id] = signal
        self._total_detected += 1

        logger.info(
            "Arbitrage detected: %s edge=%.4f yes=%.4f no=%.4f size=%.1f",
            market_slug,
            edge,
            yes_best_ask,
            no_best_ask,
            recommended_size,
        )

        return signal

    async def scan_all_markets(
        self,
        markets: list[dict[str, Any]],
        get_orderbook: Any,
    ) -> list[ArbitrageSignal]:
        """Scan all provided markets for arbitrage opportunities.

        Args:
            markets: List of market dicts with id, slug, yes_token_id, no_token_id.
            get_orderbook: Async callable(token_id) -> orderbook dict.

        Returns:
            List of ArbitrageSignal for all detected opportunities.
        """
        signals: list[ArbitrageSignal] = []

        # Fetch orderbooks in parallel batches
        tasks = []
        for market in markets:
            tasks.append(
                self._scan_market_with_fetch(market, get_orderbook)
            )

        results = await asyncio.gather(*tasks, return_exceptions=True)

        for result in results:
            if isinstance(result, Exception):
                logger.warning("Error scanning market: %s", result)
                continue
            if result is not None:
                signals.append(result)

        # Sort by edge descending — best opportunities first
        signals.sort(key=lambda s: s.edge, reverse=True)
        return signals

    async def _scan_market_with_fetch(
        self,
        market: dict[str, Any],
        get_orderbook: Any,
    ) -> ArbitrageSignal | None:
        """Fetch orderbooks and scan a market."""
        try:
            yes_ob, no_ob = await asyncio.gather(
                get_orderbook(market["yes_token_id"]),
                get_orderbook(market["no_token_id"]),
            )
            return await self.scan_market(
                market_id=market["id"],
                market_slug=market.get("slug", market["id"]),
                yes_token_id=market["yes_token_id"],
                no_token_id=market["no_token_id"],
                yes_orderbook=yes_ob,
                no_orderbook=no_ob,
            )
        except Exception as e:
            logger.debug("Failed to scan market %s: %s", market.get("slug", "?"), e)
            return None

    def record_execution(
        self,
        signal: ArbitrageSignal,
        fill_yes_price: float,
        fill_no_price: float,
    ) -> ArbitrageRecord:
        """Record that an arbitrage signal was executed.

        Args:
            signal: The original signal.
            fill_yes_price: Actual fill price for YES.
            fill_no_price: Actual fill price for NO.

        Returns:
            ArbitrageRecord for tracking.
        """
        realized_edge = 1.0 - (fill_yes_price + fill_no_price)
        record = ArbitrageRecord(
            signal=signal,
            executed=True,
            fill_yes_price=fill_yes_price,
            fill_no_price=fill_no_price,
            realized_edge=realized_edge,
        )
        self._history.append(record)
        self._total_executed += 1
        return record

    def record_resolution(self, record: ArbitrageRecord, pnl: float) -> None:
        """Record the final PnL after market resolution.

        Args:
            record: The ArbitrageRecord to update.
            pnl: Realized profit/loss.
        """
        record.resolved = True
        record.pnl = pnl
        if pnl > 0:
            self._total_profitable += 1

    @property
    def hit_rate(self) -> float:
        """Historical hit rate: fraction of executed arbs that were profitable.

        Returns:
            Float between 0.0 and 1.0, or 0.0 if no resolved trades.
        """
        resolved = [r for r in self._history if r.resolved]
        if not resolved:
            return 0.0
        profitable = sum(1 for r in resolved if r.pnl > 0)
        return profitable / len(resolved)

    @property
    def average_edge(self) -> float:
        """Average realized edge across executed trades."""
        executed = [r for r in self._history if r.executed]
        if not executed:
            return 0.0
        return sum(r.realized_edge for r in executed) / len(executed)

    @property
    def active_signals(self) -> list[ArbitrageSignal]:
        """Return non-expired active signals sorted by edge."""
        now = time.time()
        active = [
            s for s in self._active_signals.values()
            if not s.is_expired
        ]
        # Clean up expired
        expired_keys = [
            k for k, s in self._active_signals.items()
            if now > s.expires_at > 0
        ]
        for k in expired_keys:
            del self._active_signals[k]

        active.sort(key=lambda s: s.edge, reverse=True)
        return active

    @property
    def stats(self) -> dict[str, Any]:
        """Return detector statistics."""
        return {
            "total_scanned": self._total_scanned,
            "total_detected": self._total_detected,
            "total_executed": self._total_executed,
            "total_profitable": self._total_profitable,
            "hit_rate": self.hit_rate,
            "average_edge": self.average_edge,
            "active_signals": len(self.active_signals),
            "history_size": len(self._history),
        }

    def _calculate_size(self, edge: float, max_pairs: float) -> float:
        """Calculate recommended position size for an arbitrage opportunity.

        For pure arbitrage (guaranteed profit), Kelly fraction simplifies to
        sizing based on edge magnitude and position limits. We apply the
        configured kelly_fraction as a conservative multiplier.

        Formula:
            base_size = max_position_usd / (1.0 - edge)  [cost per pair]
            kelly_adjusted = base_size * kelly_fraction
            capped = min(kelly_adjusted, max_pairs)

        Args:
            edge: The arbitrage edge (0.0 to 1.0).
            max_pairs: Maximum executable pairs given liquidity.

        Returns:
            Recommended number of pairs to trade.
        """
        if edge <= 0:
            return 0.0

        cost_per_pair = 1.0 - edge  # yes_ask + no_ask
        if cost_per_pair <= 0:
            return 0.0

        # Max pairs within dollar limit
        max_from_limit = self.max_position_usd / cost_per_pair

        # Apply Kelly fraction as conservative sizing
        sized = max_from_limit * self.kelly_fraction

        # Cap at available liquidity
        return min(sized, max_pairs)

    @staticmethod
    def _get_best_ask(orderbook: dict[str, Any]) -> float | None:
        """Extract best (lowest) ask price from orderbook.

        Args:
            orderbook: Dict with 'asks' key containing list of [price, size].

        Returns:
            Best ask price or None if no asks.
        """
        asks = orderbook.get("asks", [])
        if not asks:
            return None
        # asks should be sorted ascending by price
        best = asks[0]
        if isinstance(best, (list, tuple)):
            return float(best[0])
        if isinstance(best, dict):
            return float(best.get("price", best.get("p", 0)))
        return None

    @staticmethod
    def _get_depth_at_best(orderbook: dict[str, Any]) -> float:
        """Get available size at the best ask price.

        Args:
            orderbook: Dict with 'asks' key.

        Returns:
            Size available at best ask, or 0.0.
        """
        asks = orderbook.get("asks", [])
        if not asks:
            return 0.0
        best = asks[0]
        if isinstance(best, (list, tuple)):
            return float(best[1]) if len(best) > 1 else 0.0
        if isinstance(best, dict):
            return float(best.get("size", best.get("s", 0)))
        return 0.0
