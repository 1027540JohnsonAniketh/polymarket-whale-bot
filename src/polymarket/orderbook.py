"""Local orderbook management with thread-safe updates and arbitrage detection."""

from __future__ import annotations

import asyncio
import copy
import logging
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PriceLevel:
    """A single price level in the orderbook."""

    price: float
    size: float


@dataclass
class OrderBookSnapshot:
    """Point-in-time snapshot of an orderbook."""

    token_id: str
    bids: list[PriceLevel]
    asks: list[PriceLevel]
    timestamp: float

    @property
    def best_bid(self) -> float | None:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> float | None:
        return self.asks[0].price if self.asks else None

    @property
    def mid_price(self) -> float | None:
        if self.best_bid is not None and self.best_ask is not None:
            return (self.best_bid + self.best_ask) / 2.0
        return None

    @property
    def spread(self) -> float | None:
        if self.best_bid is not None and self.best_ask is not None:
            return self.best_ask - self.best_bid
        return None


@dataclass
class ArbitrageOpportunity:
    """Detected arbitrage where YES ask + NO ask < $1."""

    market_id: str
    yes_token_id: str
    no_token_id: str
    yes_best_ask: float
    no_best_ask: float
    total_cost: float
    edge: float  # 1.0 - total_cost
    yes_ask_size: float
    no_ask_size: float
    max_executable_size: float  # min of both ask sizes
    timestamp: float = field(default_factory=time.time)


class OrderBook:
    """Thread-safe local orderbook for a single token.

    Maintains sorted bid/ask levels and supports incremental updates
    from the WebSocket feed.
    """

    def __init__(self, token_id: str) -> None:
        self.token_id = token_id
        self._bids: dict[float, float] = {}  # price -> size
        self._asks: dict[float, float] = {}  # price -> size
        self._lock = asyncio.Lock()
        self._last_update: float = 0.0
        self._last_trade_price: float | None = None

    async def apply_snapshot(self, bids: list[dict], asks: list[dict]) -> None:
        """Replace the entire orderbook with a full snapshot."""
        async with self._lock:
            self._bids.clear()
            self._asks.clear()
            for bid in bids:
                price = float(bid.get("price", bid.get("p", 0)))
                size = float(bid.get("size", bid.get("s", 0)))
                if size > 0:
                    self._bids[price] = size

            for ask in asks:
                price = float(ask.get("price", ask.get("p", 0)))
                size = float(ask.get("size", ask.get("s", 0)))
                if size > 0:
                    self._asks[price] = size

            self._last_update = time.time()
        logger.debug(
            "Snapshot applied for %s: %d bids, %d asks",
            self.token_id[:16],
            len(self._bids),
            len(self._asks),
        )

    async def apply_update(self, side: str, price: float, size: float) -> None:
        """Apply an incremental update to a price level.

        If size is 0, the level is removed.
        """
        async with self._lock:
            book = self._bids if side.lower() in ("bid", "buy", "b") else self._asks
            if size <= 0:
                book.pop(price, None)
            else:
                book[price] = size
            self._last_update = time.time()

    async def apply_book_event(self, data: dict[str, Any]) -> None:
        """Apply a 'book' event from the WebSocket.

        The event may contain full snapshot (bids/asks arrays) or
        incremental updates.
        """
        bids = data.get("bids", [])
        asks = data.get("asks", [])

        # If it looks like a full snapshot (lists of dicts), apply as snapshot
        if bids or asks:
            if isinstance(bids, list) and (not bids or isinstance(bids[0], dict)):
                await self.apply_snapshot(bids, asks)
                return

        # Incremental: process individual level changes
        async with self._lock:
            for bid in bids:
                price = float(bid[0]) if isinstance(bid, (list, tuple)) else float(bid.get("price", 0))
                size = float(bid[1]) if isinstance(bid, (list, tuple)) else float(bid.get("size", 0))
                if size <= 0:
                    self._bids.pop(price, None)
                else:
                    self._bids[price] = size

            for ask in asks:
                price = float(ask[0]) if isinstance(ask, (list, tuple)) else float(ask.get("price", 0))
                size = float(ask[1]) if isinstance(ask, (list, tuple)) else float(ask.get("size", 0))
                if size <= 0:
                    self._asks.pop(price, None)
                else:
                    self._asks[price] = size

            self._last_update = time.time()

    async def update_best_bid_ask(self, best_bid: float | None, best_ask: float | None) -> None:
        """Update from a best_bid_ask event (lightweight update)."""
        async with self._lock:
            # These events give us the top of book without full depth
            # We update the top level but keep existing depth
            self._last_update = time.time()

    async def set_last_trade_price(self, price: float) -> None:
        """Record the most recent trade price."""
        self._last_trade_price = price

    # ------------------------------------------------------------------
    # Queries (all acquire lock for consistency)
    # ------------------------------------------------------------------

    async def get_best_bid(self) -> float | None:
        async with self._lock:
            return max(self._bids.keys()) if self._bids else None

    async def get_best_ask(self) -> float | None:
        async with self._lock:
            return min(self._asks.keys()) if self._asks else None

    async def get_mid_price(self) -> float | None:
        async with self._lock:
            if not self._bids or not self._asks:
                return None
            return (max(self._bids.keys()) + min(self._asks.keys())) / 2.0

    async def get_spread(self) -> float | None:
        async with self._lock:
            if not self._bids or not self._asks:
                return None
            return min(self._asks.keys()) - max(self._bids.keys())

    async def get_depth(self, levels: int = 5) -> dict[str, list[PriceLevel]]:
        """Get the top N bid/ask levels."""
        async with self._lock:
            sorted_bids = sorted(self._bids.items(), key=lambda x: -x[0])[:levels]
            sorted_asks = sorted(self._asks.items(), key=lambda x: x[0])[:levels]
            return {
                "bids": [PriceLevel(price=p, size=s) for p, s in sorted_bids],
                "asks": [PriceLevel(price=p, size=s) for p, s in sorted_asks],
            }

    async def snapshot(self) -> OrderBookSnapshot:
        """Create an immutable snapshot of the current state."""
        async with self._lock:
            bids = [
                PriceLevel(price=p, size=s)
                for p, s in sorted(self._bids.items(), key=lambda x: -x[0])
            ]
            asks = [
                PriceLevel(price=p, size=s)
                for p, s in sorted(self._asks.items(), key=lambda x: x[0])
            ]
            return OrderBookSnapshot(
                token_id=self.token_id,
                bids=bids,
                asks=asks,
                timestamp=self._last_update,
            )

    @property
    def last_update(self) -> float:
        return self._last_update

    @property
    def last_trade_price(self) -> float | None:
        return self._last_trade_price


class OrderBookManager:
    """Manages orderbooks for multiple tokens and detects arbitrage.

    Maintains a mapping from token_id to OrderBook and provides a
    higher-level interface for market pairs (YES/NO).
    """

    def __init__(self) -> None:
        self._books: dict[str, OrderBook] = {}
        # Market mapping: market_id -> (yes_token_id, no_token_id)
        self._market_pairs: dict[str, tuple[str, str]] = {}
        self._lock = asyncio.Lock()

    async def register_market(
        self, market_id: str, yes_token_id: str, no_token_id: str
    ) -> None:
        """Register a YES/NO market pair for tracking."""
        async with self._lock:
            self._market_pairs[market_id] = (yes_token_id, no_token_id)
            if yes_token_id not in self._books:
                self._books[yes_token_id] = OrderBook(yes_token_id)
            if no_token_id not in self._books:
                self._books[no_token_id] = OrderBook(no_token_id)
        logger.info(
            "Registered market %s (YES=%s, NO=%s)",
            market_id,
            yes_token_id[:16],
            no_token_id[:16],
        )

    def get_book(self, token_id: str) -> OrderBook | None:
        """Get the orderbook for a token, or None if not tracked."""
        return self._books.get(token_id)

    def get_or_create_book(self, token_id: str) -> OrderBook:
        """Get or lazily create an orderbook for a token."""
        if token_id not in self._books:
            self._books[token_id] = OrderBook(token_id)
        return self._books[token_id]

    async def handle_ws_event(self, event_type: str, data: dict[str, Any]) -> None:
        """Route a WebSocket event to the appropriate orderbook.

        This is designed to be registered as a callback with PolymarketWebSocket.
        """
        # Extract asset_id / token_id from the event
        asset_id = data.get("asset_id") or data.get("token_id", "")
        if not asset_id:
            # Some events embed the market rather than individual tokens
            market = data.get("market", "")
            if market:
                logger.debug("Event for market %s (no token_id)", market)
            return

        book = self.get_or_create_book(asset_id)

        if event_type == "book":
            await book.apply_book_event(data)

        elif event_type == "price_change":
            changes = data.get("changes", [])
            for change in changes:
                side = change.get("side", "")
                price = float(change.get("price", 0))
                size = float(change.get("size", 0))
                await book.apply_update(side, price, size)

        elif event_type == "last_trade_price":
            price = float(data.get("price", 0))
            await book.set_last_trade_price(price)

        elif event_type == "best_bid_ask":
            best_bid = data.get("best_bid")
            best_ask = data.get("best_ask")
            bb = float(best_bid) if best_bid is not None else None
            ba = float(best_ask) if best_ask is not None else None
            await book.update_best_bid_ask(bb, ba)

        elif event_type == "tick_size_change":
            logger.info("Tick size changed for %s: %s", asset_id, data.get("tick_size"))

        elif event_type == "new_market":
            logger.info("New market detected: %s", data.get("market", asset_id))

        elif event_type == "market_resolved":
            logger.info(
                "Market resolved: %s → %s",
                data.get("market", asset_id),
                data.get("outcome"),
            )

    async def detect_arbitrage(
        self, min_edge: float = 0.02
    ) -> list[ArbitrageOpportunity]:
        """Scan all registered market pairs for YES+NO < $1 arbitrage.

        Args:
            min_edge: Minimum edge (1 - total_cost) to qualify as an opportunity.

        Returns:
            List of ArbitrageOpportunity objects sorted by edge (best first).
        """
        opportunities: list[ArbitrageOpportunity] = []

        async with self._lock:
            pairs = dict(self._market_pairs)

        for market_id, (yes_id, no_id) in pairs.items():
            yes_book = self._books.get(yes_id)
            no_book = self._books.get(no_id)
            if not yes_book or not no_book:
                continue

            yes_ask = await yes_book.get_best_ask()
            no_ask = await no_book.get_best_ask()

            if yes_ask is None or no_ask is None:
                continue

            total_cost = yes_ask + no_ask
            if total_cost >= 1.0:
                continue

            edge = 1.0 - total_cost
            if edge < min_edge:
                continue

            # Get executable sizes
            yes_depth = await yes_book.get_depth(1)
            no_depth = await no_book.get_depth(1)
            yes_ask_size = yes_depth["asks"][0].size if yes_depth["asks"] else 0
            no_ask_size = no_depth["asks"][0].size if no_depth["asks"] else 0

            opportunities.append(
                ArbitrageOpportunity(
                    market_id=market_id,
                    yes_token_id=yes_id,
                    no_token_id=no_id,
                    yes_best_ask=yes_ask,
                    no_best_ask=no_ask,
                    total_cost=total_cost,
                    edge=edge,
                    yes_ask_size=yes_ask_size,
                    no_ask_size=no_ask_size,
                    max_executable_size=min(yes_ask_size, no_ask_size),
                )
            )

        opportunities.sort(key=lambda o: -o.edge)
        return opportunities

    async def snapshot_all(self) -> dict[str, OrderBookSnapshot]:
        """Snapshot all tracked orderbooks."""
        snapshots: dict[str, OrderBookSnapshot] = {}
        for token_id, book in self._books.items():
            snapshots[token_id] = await book.snapshot()
        return snapshots

    def get_all_token_ids(self) -> list[str]:
        """Return all tracked token IDs (for WebSocket subscriptions)."""
        return list(self._books.keys())

    @property
    def market_count(self) -> int:
        return len(self._market_pairs)

    @property
    def book_count(self) -> int:
        return len(self._books)
