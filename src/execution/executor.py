"""Order execution engine with dry-run simulation support.

In dry-run mode, orders are simulated against the current orderbook
state.  In live mode, orders are placed via the Polymarket CLOB client.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from src.constants import OrderStatus, Side

logger = logging.getLogger(__name__)


@dataclass
class Order:
    """Internal order representation."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    market_id: str = ""
    token_id: str = ""
    side: Side = Side.BUY
    price: float = 0.0
    size: float = 0.0
    status: OrderStatus = OrderStatus.PENDING
    filled_size: float = 0.0
    filled_price: float = 0.0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    external_id: str = ""


@dataclass
class Fill:
    """A trade fill (simulated or real)."""

    order_id: str
    market_id: str
    token_id: str
    side: Side
    price: float
    size: float
    timestamp: float = field(default_factory=time.time)
    simulated: bool = False


class ExecutionEngine:
    """Manages order lifecycle — placement, tracking, cancellation.

    In dry-run mode all fills are simulated locally.
    """

    def __init__(
        self,
        dry_run: bool = True,
        price_improvement: float = 0.01,
        order_timeout: int = 30,
        max_retries: int = 3,
    ):
        self.dry_run = dry_run
        self.price_improvement = price_improvement
        self.order_timeout = order_timeout
        self.max_retries = max_retries
        self._orders: dict[str, Order] = {}
        self._fills: list[Fill] = []
        # Placeholder for the real CLOB client (injected externally)
        self._clob_client: Any = None

    def set_clob_client(self, client: Any) -> None:
        self._clob_client = client

    @property
    def open_orders(self) -> list[Order]:
        return [
            o
            for o in self._orders.values()
            if o.status in (OrderStatus.PENDING, OrderStatus.OPEN, OrderStatus.PARTIALLY_FILLED)
        ]

    @property
    def fills(self) -> list[Fill]:
        return list(self._fills)

    async def place_order(
        self,
        market_id: str,
        token_id: str,
        side: Side,
        price: float,
        size: float,
    ) -> Order:
        """Place a limit order (or simulate one in dry-run mode).

        Returns the created Order with its current status.
        """
        order = Order(
            market_id=market_id,
            token_id=token_id,
            side=side,
            price=price,
            size=size,
            status=OrderStatus.PENDING,
        )
        self._orders[order.id] = order

        if self.dry_run:
            return await self._simulate_fill(order)
        else:
            return await self._live_place(order)

    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an open order.  Returns True on success."""
        order = self._orders.get(order_id)
        if not order or order.status not in (
            OrderStatus.PENDING,
            OrderStatus.OPEN,
            OrderStatus.PARTIALLY_FILLED,
        ):
            return False

        if self.dry_run:
            order.status = OrderStatus.CANCELLED
            order.updated_at = time.time()
            logger.info("[DRY-RUN] Cancelled order %s", order_id)
            return True

        if self._clob_client and order.external_id:
            try:
                self._clob_client.cancel(order.external_id)
                order.status = OrderStatus.CANCELLED
                order.updated_at = time.time()
                return True
            except Exception:
                logger.warning("Failed to cancel order %s", order_id, exc_info=True)
                return False
        return False

    async def cancel_all(self) -> int:
        """Cancel all open orders.  Returns count of cancelled orders."""
        cancelled = 0
        for order in self.open_orders:
            if await self.cancel_order(order.id):
                cancelled += 1
        return cancelled

    # ── Dry-run simulation ─────────────────────────────────────────

    async def _simulate_fill(self, order: Order) -> Order:
        """Simulate an immediate fill at the order's limit price."""
        await asyncio.sleep(0.01)  # Simulate tiny latency

        order.status = OrderStatus.FILLED
        order.filled_size = order.size
        order.filled_price = order.price
        order.updated_at = time.time()

        fill = Fill(
            order_id=order.id,
            market_id=order.market_id,
            token_id=order.token_id,
            side=order.side,
            price=order.price,
            size=order.size,
            simulated=True,
        )
        self._fills.append(fill)

        logger.info(
            "[DRY-RUN] Filled %s %s %.4f @ $%.4f (market=%s)",
            order.side.value,
            order.token_id[:10],
            order.size,
            order.price,
            order.market_id[:10],
        )
        return order

    # ── Live order placement ───────────────────────────────────────

    async def _live_place(self, order: Order) -> Order:
        """Place a real order via the CLOB client with retry."""
        if not self._clob_client:
            order.status = OrderStatus.FAILED
            logger.error("No CLOB client configured for live trading")
            return order

        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._clob_client.create_and_post_order(
                    {
                        "tokenID": order.token_id,
                        "price": order.price,
                        "size": order.size,
                        "side": "BUY" if order.side == Side.BUY else "SELL",
                    }
                )
                order.external_id = resp.get("orderID", resp.get("id", ""))
                order.status = OrderStatus.OPEN
                order.updated_at = time.time()
                logger.info("Placed order %s (ext=%s)", order.id, order.external_id)
                return order
            except Exception as exc:
                last_exc = exc
                backoff = min(2**attempt, 8)
                logger.warning(
                    "Order placement failed (attempt %d/%d): %s",
                    attempt + 1,
                    self.max_retries,
                    exc,
                )
                await asyncio.sleep(backoff)

        order.status = OrderStatus.FAILED
        logger.error("Order %s failed after %d retries: %s", order.id, self.max_retries, last_exc)
        return order
