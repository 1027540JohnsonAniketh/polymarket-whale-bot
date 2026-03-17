"""
Spread capture / market making strategy for Polymarket.

Core Logic:
    1. Split USDC into YES + NO token pairs (costs exactly $1.00 per pair).
    2. Sell both YES and NO at prices that sum > $1.00.
    3. Profit = (yes_sell_price + no_sell_price) - $1.00

    Example:
        - Split $100 USDC → 100 YES + 100 NO tokens
        - Sell 100 YES at $0.52 → receive $52.00
        - Sell 100 NO at $0.52 → receive $52.00
        - Total received: $104.00, cost: $100.00, profit: $4.00

State Machine:
    IDLE → SPLIT → PAIR_SELL → MONITOR → REDEEM → IDLE

    IDLE:       No active position, scanning for opportunities
    SPLIT:      Converting USDC into YES+NO token pairs
    PAIR_SELL:  Placing sell orders for both YES and NO tokens
    MONITOR:    Watching open orders, managing fills
    REDEEM:     Redeeming any remaining unsold pairs back to USDC
    ERROR:      Error state requiring manual intervention

Dynamic Pricing:
    sell_price = best_bid + configurable_spread
    Constraint: yes_sell_price + no_sell_price >= min_pair_sum (default 1.03)

Supported Timeframes:
    5m, 15m, 1h, 4h, 1d crypto markets (shorter = more opportunities)
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class SpreadState(str, Enum):
    """State machine states for spread capture lifecycle."""

    IDLE = "idle"
    SPLIT = "split"
    PAIR_SELL = "pair_sell"
    MONITOR = "monitor"
    REDEEM = "redeem"
    ERROR = "error"


class MarketTimeframe(str, Enum):
    """Supported crypto market timeframes."""

    M5 = "5m"
    M15 = "15m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"


@dataclass
class SpreadOpportunity:
    """A detected spread capture opportunity.

    Attributes:
        opportunity_id: Unique identifier.
        market_id: Polymarket condition ID.
        market_slug: Human-readable market identifier.
        yes_token_id: Token ID for YES.
        no_token_id: Token ID for NO.
        yes_best_bid: Best bid for YES token.
        no_best_bid: Best bid for NO token.
        yes_sell_price: Planned sell price for YES.
        no_sell_price: Planned sell price for NO.
        pair_sum: yes_sell_price + no_sell_price.
        spread_profit: pair_sum - 1.00 (profit per pair).
        recommended_pairs: Number of pairs to split.
        timeframe: Market timeframe.
        timestamp: Detection time.
    """

    opportunity_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    market_id: str = ""
    market_slug: str = ""
    yes_token_id: str = ""
    no_token_id: str = ""
    yes_best_bid: float = 0.0
    no_best_bid: float = 0.0
    yes_sell_price: float = 0.0
    no_sell_price: float = 0.0
    pair_sum: float = 0.0
    spread_profit: float = 0.0
    recommended_pairs: float = 0.0
    timeframe: MarketTimeframe = MarketTimeframe.H1
    timestamp: float = field(default_factory=time.time)

    @property
    def profit_per_pair(self) -> float:
        return self.pair_sum - 1.0

    @property
    def expected_profit_usd(self) -> float:
        return self.profit_per_pair * self.recommended_pairs

    @property
    def roi_pct(self) -> float:
        """Return on investment as a percentage."""
        if self.recommended_pairs <= 0:
            return 0.0
        cost = self.recommended_pairs * 1.0  # $1 per pair
        return (self.expected_profit_usd / cost) * 100


@dataclass
class SpreadPosition:
    """Tracks an active spread capture position through its lifecycle.

    Attributes:
        position_id: Unique identifier.
        market_id: Market this position is in.
        state: Current state machine state.
        pairs_split: Number of pairs created from USDC.
        yes_order_id: ID of the YES sell order.
        no_order_id: ID of the NO sell order.
        yes_sold: Number of YES tokens sold.
        no_sold: Number of NO tokens sold.
        yes_sell_price: Actual YES sell price.
        no_sell_price: Actual NO sell price.
        cost_usd: Total USDC spent on splitting.
        revenue_usd: Total USDC received from sells.
        redeemed_pairs: Pairs redeemed back to USDC.
        created_at: Position creation time.
        updated_at: Last state update time.
    """

    position_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    market_id: str = ""
    market_slug: str = ""
    state: SpreadState = SpreadState.IDLE
    pairs_split: float = 0.0
    yes_order_id: str = ""
    no_order_id: str = ""
    yes_sold: float = 0.0
    no_sold: float = 0.0
    yes_sell_price: float = 0.0
    no_sell_price: float = 0.0
    cost_usd: float = 0.0
    revenue_usd: float = 0.0
    redeemed_pairs: float = 0.0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    @property
    def realized_pnl(self) -> float:
        return self.revenue_usd + self.redeemed_pairs - self.cost_usd

    @property
    def unsold_yes(self) -> float:
        return self.pairs_split - self.yes_sold

    @property
    def unsold_no(self) -> float:
        return self.pairs_split - self.no_sold

    def transition(self, new_state: SpreadState) -> None:
        """Transition to a new state with validation."""
        valid_transitions: dict[SpreadState, set[SpreadState]] = {
            SpreadState.IDLE: {SpreadState.SPLIT, SpreadState.ERROR},
            SpreadState.SPLIT: {SpreadState.PAIR_SELL, SpreadState.ERROR},
            SpreadState.PAIR_SELL: {SpreadState.MONITOR, SpreadState.ERROR},
            SpreadState.MONITOR: {SpreadState.REDEEM, SpreadState.PAIR_SELL, SpreadState.ERROR},
            SpreadState.REDEEM: {SpreadState.IDLE, SpreadState.ERROR},
            SpreadState.ERROR: {SpreadState.IDLE},
        }
        allowed = valid_transitions.get(self.state, set())
        if new_state not in allowed:
            raise ValueError(
                f"Invalid state transition: {self.state.value} → {new_state.value}. "
                f"Allowed: {[s.value for s in allowed]}"
            )
        logger.info(
            "Position %s: %s → %s", self.position_id, self.state.value, new_state.value
        )
        self.state = new_state
        self.updated_at = time.time()


class SpreadCaptureEngine:
    """Market making engine that captures spread by splitting and selling token pairs.

    The engine identifies markets where selling both YES and NO tokens
    yields a combined price > $1.00, generating risk-free spread profit.

    Args:
        min_pair_sum: Minimum combined sell price to consider (default 1.03).
        spread_offset: Amount above best_bid to place sell orders.
        max_position_usd: Maximum USDC to allocate per position.
        max_concurrent_positions: Maximum simultaneous spread positions.
        order_timeout_seconds: Auto-cancel unfilled orders after this.
        supported_timeframes: Which market timeframes to trade.
    """

    def __init__(
        self,
        min_pair_sum: float = 1.03,
        spread_offset: float = 0.01,
        max_position_usd: float = 500.0,
        max_concurrent_positions: int = 5,
        order_timeout_seconds: float = 300.0,
        supported_timeframes: list[MarketTimeframe] | None = None,
    ) -> None:
        self.min_pair_sum = min_pair_sum
        self.spread_offset = spread_offset
        self.max_position_usd = max_position_usd
        self.max_concurrent_positions = max_concurrent_positions
        self.order_timeout_seconds = order_timeout_seconds
        self.supported_timeframes = supported_timeframes or [
            MarketTimeframe.M5,
            MarketTimeframe.M15,
            MarketTimeframe.H1,
            MarketTimeframe.H4,
            MarketTimeframe.D1,
        ]

        # Active positions keyed by position_id
        self._positions: dict[str, SpreadPosition] = {}

        # Completed positions for PnL tracking
        self._completed: list[SpreadPosition] = []

        # Stats
        self._total_opportunities: int = 0
        self._total_positions: int = 0

    async def scan_for_opportunities(
        self,
        market_id: str,
        market_slug: str,
        yes_token_id: str,
        no_token_id: str,
        yes_orderbook: dict[str, Any],
        no_orderbook: dict[str, Any],
        timeframe: MarketTimeframe = MarketTimeframe.H1,
    ) -> SpreadOpportunity | None:
        """Scan a market for spread capture opportunity.

        Calculates optimal sell prices given orderbook state and checks
        whether the combined sell price exceeds the min_pair_sum threshold.

        Args:
            market_id: Polymarket condition ID.
            market_slug: Human-readable slug.
            yes_token_id: YES token ID.
            no_token_id: NO token ID.
            yes_orderbook: Orderbook for YES token.
            no_orderbook: Orderbook for NO token.
            timeframe: Market timeframe.

        Returns:
            SpreadOpportunity if profitable spread available, None otherwise.
        """
        if timeframe not in self.supported_timeframes:
            return None

        yes_best_bid = self._get_best_bid(yes_orderbook)
        no_best_bid = self._get_best_bid(no_orderbook)

        if yes_best_bid is None or no_best_bid is None:
            return None

        # Calculate sell prices
        yes_sell_price, no_sell_price = self._calculate_sell_prices(
            yes_best_bid, no_best_bid
        )

        pair_sum = yes_sell_price + no_sell_price

        if pair_sum < self.min_pair_sum:
            return None

        spread_profit = pair_sum - 1.0

        # Determine size based on orderbook depth
        yes_bid_depth = self._get_bid_depth(yes_orderbook)
        no_bid_depth = self._get_bid_depth(no_orderbook)
        max_from_depth = min(yes_bid_depth, no_bid_depth)
        max_from_limit = self.max_position_usd  # $1 per pair
        recommended_pairs = min(max_from_depth, max_from_limit)

        self._total_opportunities += 1

        opportunity = SpreadOpportunity(
            market_id=market_id,
            market_slug=market_slug,
            yes_token_id=yes_token_id,
            no_token_id=no_token_id,
            yes_best_bid=yes_best_bid,
            no_best_bid=no_best_bid,
            yes_sell_price=yes_sell_price,
            no_sell_price=no_sell_price,
            pair_sum=pair_sum,
            spread_profit=spread_profit,
            recommended_pairs=recommended_pairs,
            timeframe=timeframe,
        )

        logger.info(
            "Spread opportunity: %s pair_sum=%.4f profit=%.4f pairs=%.1f",
            market_slug,
            pair_sum,
            spread_profit,
            recommended_pairs,
        )

        return opportunity

    async def open_position(
        self,
        opportunity: SpreadOpportunity,
        split_tokens: Any,
        place_order: Any,
    ) -> SpreadPosition:
        """Open a new spread capture position.

        Executes the full lifecycle: IDLE → SPLIT → PAIR_SELL → MONITOR.

        Args:
            opportunity: The detected opportunity.
            split_tokens: Async callable(amount_usd) → bool for splitting USDC.
            place_order: Async callable(token_id, side, price, size) → order_id.

        Returns:
            SpreadPosition tracking this position.

        Raises:
            RuntimeError: If max concurrent positions reached.
        """
        active_count = sum(
            1 for p in self._positions.values()
            if p.state not in (SpreadState.IDLE, SpreadState.ERROR)
        )
        if active_count >= self.max_concurrent_positions:
            raise RuntimeError(
                f"Max concurrent positions ({self.max_concurrent_positions}) reached"
            )

        position = SpreadPosition(
            market_id=opportunity.market_id,
            market_slug=opportunity.market_slug,
            pairs_split=opportunity.recommended_pairs,
            yes_sell_price=opportunity.yes_sell_price,
            no_sell_price=opportunity.no_sell_price,
            cost_usd=opportunity.recommended_pairs * 1.0,
        )

        self._positions[position.position_id] = position
        self._total_positions += 1

        try:
            # IDLE → SPLIT
            position.transition(SpreadState.SPLIT)
            split_ok = await split_tokens(opportunity.recommended_pairs)
            if not split_ok:
                position.transition(SpreadState.ERROR)
                return position

            # SPLIT → PAIR_SELL
            position.transition(SpreadState.PAIR_SELL)
            yes_order_id = await place_order(
                opportunity.yes_token_id,
                "SELL",
                opportunity.yes_sell_price,
                opportunity.recommended_pairs,
            )
            no_order_id = await place_order(
                opportunity.no_token_id,
                "SELL",
                opportunity.no_sell_price,
                opportunity.recommended_pairs,
            )
            position.yes_order_id = yes_order_id
            position.no_order_id = no_order_id

            # PAIR_SELL → MONITOR
            position.transition(SpreadState.MONITOR)

        except Exception as e:
            logger.error("Error opening position %s: %s", position.position_id, e)
            try:
                position.transition(SpreadState.ERROR)
            except ValueError:
                position.state = SpreadState.ERROR
                position.updated_at = time.time()

        return position

    async def update_position(
        self,
        position_id: str,
        yes_filled: float,
        no_filled: float,
    ) -> SpreadPosition:
        """Update a position with fill information.

        Args:
            position_id: ID of the position to update.
            yes_filled: Total YES tokens sold so far.
            no_filled: Total NO tokens sold so far.

        Returns:
            Updated position.

        Raises:
            KeyError: If position not found.
        """
        position = self._positions[position_id]
        position.yes_sold = yes_filled
        position.no_sold = no_filled
        position.revenue_usd = (
            yes_filled * position.yes_sell_price
            + no_filled * position.no_sell_price
        )
        position.updated_at = time.time()
        return position

    async def close_position(
        self,
        position_id: str,
        cancel_order: Any,
        redeem_pairs: Any,
    ) -> SpreadPosition:
        """Close a position: cancel remaining orders and redeem unsold pairs.

        Args:
            position_id: Position to close.
            cancel_order: Async callable(order_id) → bool.
            redeem_pairs: Async callable(num_pairs) → float (USDC redeemed).

        Returns:
            Closed position.
        """
        position = self._positions[position_id]

        # Cancel any open orders
        if position.yes_order_id and position.unsold_yes > 0:
            await cancel_order(position.yes_order_id)
        if position.no_order_id and position.unsold_no > 0:
            await cancel_order(position.no_order_id)

        # MONITOR → REDEEM
        if position.state == SpreadState.MONITOR:
            position.transition(SpreadState.REDEEM)

            # Redeem unsold pairs (need matched YES+NO)
            redeemable = min(position.unsold_yes, position.unsold_no)
            if redeemable > 0:
                redeemed_usd = await redeem_pairs(redeemable)
                position.redeemed_pairs = redeemed_usd

            # REDEEM → IDLE
            position.transition(SpreadState.IDLE)

        self._completed.append(position)
        del self._positions[position_id]

        logger.info(
            "Closed position %s: PnL=$%.4f",
            position.position_id,
            position.realized_pnl,
        )

        return position

    def check_stale_orders(self) -> list[str]:
        """Check for positions with orders exceeding the timeout.

        Returns:
            List of position IDs with stale orders.
        """
        now = time.time()
        stale: list[str] = []
        for pid, position in self._positions.items():
            if position.state == SpreadState.MONITOR:
                age = now - position.updated_at
                if age > self.order_timeout_seconds:
                    stale.append(pid)
        return stale

    def _calculate_sell_prices(
        self,
        yes_best_bid: float,
        no_best_bid: float,
    ) -> tuple[float, float]:
        """Calculate optimal sell prices for YES and NO tokens.

        Strategy: Place sell orders at best_bid + spread_offset for each side.
        If the resulting pair sum is below min_pair_sum, adjust prices upward
        proportionally.

        Pricing Formula:
            base_yes = yes_best_bid + spread_offset
            base_no  = no_best_bid + spread_offset
            pair_sum = base_yes + base_no

            If pair_sum < min_pair_sum:
                deficit = min_pair_sum - pair_sum
                Distribute deficit proportionally to both sides.

        Args:
            yes_best_bid: Current best bid for YES.
            no_best_bid: Current best bid for NO.

        Returns:
            Tuple of (yes_sell_price, no_sell_price).
        """
        base_yes = yes_best_bid + self.spread_offset
        base_no = no_best_bid + self.spread_offset

        pair_sum = base_yes + base_no

        if pair_sum < self.min_pair_sum:
            deficit = self.min_pair_sum - pair_sum
            # Distribute deficit evenly
            base_yes += deficit / 2
            base_no += deficit / 2

        # Clamp to [0.01, 0.99] — Polymarket price range
        base_yes = max(0.01, min(0.99, base_yes))
        base_no = max(0.01, min(0.99, base_no))

        return base_yes, base_no

    @property
    def active_positions(self) -> list[SpreadPosition]:
        """Return all active (non-IDLE, non-ERROR) positions."""
        return [
            p for p in self._positions.values()
            if p.state not in (SpreadState.IDLE, SpreadState.ERROR)
        ]

    @property
    def total_pnl(self) -> float:
        """Total realized PnL across all completed positions."""
        return sum(p.realized_pnl for p in self._completed)

    @property
    def stats(self) -> dict[str, Any]:
        """Return engine statistics."""
        return {
            "total_opportunities": self._total_opportunities,
            "total_positions_opened": self._total_positions,
            "active_positions": len(self.active_positions),
            "completed_positions": len(self._completed),
            "total_realized_pnl": self.total_pnl,
        }

    @staticmethod
    def _get_best_bid(orderbook: dict[str, Any]) -> float | None:
        """Extract best (highest) bid price from orderbook."""
        bids = orderbook.get("bids", [])
        if not bids:
            return None
        best = bids[0]
        if isinstance(best, (list, tuple)):
            return float(best[0])
        if isinstance(best, dict):
            return float(best.get("price", best.get("p", 0)))
        return None

    @staticmethod
    def _get_bid_depth(orderbook: dict[str, Any]) -> float:
        """Get total available size across all bid levels."""
        bids = orderbook.get("bids", [])
        total = 0.0
        for bid in bids:
            if isinstance(bid, (list, tuple)):
                total += float(bid[1]) if len(bid) > 1 else 0.0
            elif isinstance(bid, dict):
                total += float(bid.get("size", bid.get("s", 0)))
        return total
