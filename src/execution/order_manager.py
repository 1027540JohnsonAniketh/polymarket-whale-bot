"""Order tracking, fill monitoring, and reconciliation.

Provides a central registry for all orders placed by the bot.  Monitors
open orders for fills, auto-cancels stale orders after timeout, computes
average fill prices, and reconciles local state against the exchange.

Key Responsibilities:
    - Track all orders in a unified registry (open, filled, cancelled).
    - Monitor pending/open orders and detect fills.
    - Auto-cancel orders that exceed the configured timeout.
    - Compute average fill price across multiple partial fills.
    - Reconcile local order state with exchange state.
    - Provide order history and execution statistics.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from src.constants import OrderStatus

logger = logging.getLogger(__name__)


@dataclass
class ManagedOrder:
    """An order tracked by the OrderManager.

    Attributes:
        order_id: Internal order identifier.
        external_id: Exchange-assigned order ID.
        market_id: Polymarket condition ID.
        token_id: Token being traded.
        side: "BUY" or "SELL".
        price: Limit price.
        size: Requested size.
        filled_size: Cumulative filled size.
        avg_fill_price: Volume-weighted average fill price.
        status: Current order status.
        strategy: Which strategy placed this order.
        fills: Individual fill records.
        created_at: Order creation timestamp.
        updated_at: Last status update timestamp.
        timeout_seconds: Auto-cancel timeout for this order.
        cancel_requested: Whether cancellation has been requested.
    """

    order_id: str = ""
    external_id: str = ""
    market_id: str = ""
    token_id: str = ""
    side: str = "BUY"
    price: float = 0.0
    size: float = 0.0
    filled_size: float = 0.0
    avg_fill_price: float = 0.0
    status: OrderStatus = OrderStatus.PENDING
    strategy: str = ""
    fills: list[dict[str, Any]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    timeout_seconds: float = 30.0
    cancel_requested: bool = False

    @property
    def is_open(self) -> bool:
        """Whether the order is still active (pending, open, or partially filled)."""
        return self.status in (
            OrderStatus.PENDING,
            OrderStatus.OPEN,
            OrderStatus.PARTIALLY_FILLED,
        )

    @property
    def is_terminal(self) -> bool:
        """Whether the order has reached a final state."""
        return self.status in (
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.EXPIRED,
            OrderStatus.FAILED,
            OrderStatus.REJECTED,
        )

    @property
    def remaining_size(self) -> float:
        """Size left to fill."""
        return max(self.size - self.filled_size, 0.0)

    @property
    def is_stale(self) -> bool:
        """Whether the order has exceeded its timeout."""
        return self.is_open and (time.time() - self.created_at) > self.timeout_seconds

    @property
    def fill_rate(self) -> float:
        """Fraction of the order that has been filled."""
        return self.filled_size / self.size if self.size > 0 else 0.0


class OrderManager:
    """Central order registry with monitoring and reconciliation.

    Tracks all orders, monitors for fills, auto-cancels stale orders,
    and reconciles with exchange state.

    Args:
        default_timeout: Default order timeout in seconds.
        reconcile_interval: How often to reconcile with exchange (seconds).
        max_history: Maximum number of completed orders to retain.
    """

    def __init__(
        self,
        default_timeout: float = 30.0,
        reconcile_interval: float = 10.0,
        max_history: int = 10000,
    ) -> None:
        self.default_timeout = default_timeout
        self.reconcile_interval = reconcile_interval
        self.max_history = max_history

        # All orders keyed by order_id
        self._orders: dict[str, ManagedOrder] = {}

        # Index: external_id → order_id (for exchange-side lookups)
        self._external_index: dict[str, str] = {}

        # Index: market_id → list of order_ids
        self._market_index: dict[str, list[str]] = defaultdict(list)

        # Stats
        self._total_placed: int = 0
        self._total_filled: int = 0
        self._total_cancelled: int = 0
        self._total_failed: int = 0

        # Background monitoring task handle
        self._monitor_task: asyncio.Task[None] | None = None

    def register_order(
        self,
        order_id: str,
        market_id: str,
        token_id: str,
        side: str,
        price: float,
        size: float,
        strategy: str = "",
        external_id: str = "",
        timeout_seconds: float | None = None,
    ) -> ManagedOrder:
        """Register a new order in the manager.

        Args:
            order_id: Internal order identifier.
            market_id: Polymarket condition ID.
            token_id: Token being traded.
            side: "BUY" or "SELL".
            price: Limit price.
            size: Requested size.
            strategy: Name of strategy that placed this order.
            external_id: Exchange-assigned ID (if known at registration).
            timeout_seconds: Override default timeout for this order.

        Returns:
            ManagedOrder tracking object.
        """
        order = ManagedOrder(
            order_id=order_id,
            external_id=external_id,
            market_id=market_id,
            token_id=token_id,
            side=side,
            price=price,
            size=size,
            status=OrderStatus.PENDING,
            strategy=strategy,
            timeout_seconds=timeout_seconds or self.default_timeout,
        )

        self._orders[order_id] = order
        self._market_index[market_id].append(order_id)
        if external_id:
            self._external_index[external_id] = order_id

        self._total_placed += 1

        logger.debug(
            "Registered order %s: %s %s %.4f @ $%.4f (strategy=%s)",
            order_id,
            side,
            token_id[:10],
            size,
            price,
            strategy,
        )

        return order

    def update_external_id(self, order_id: str, external_id: str) -> None:
        """Set the exchange-assigned ID after order placement.

        Args:
            order_id: Internal order identifier.
            external_id: Exchange-assigned ID.
        """
        order = self._orders.get(order_id)
        if order:
            order.external_id = external_id
            self._external_index[external_id] = order_id

    def record_fill(
        self,
        order_id: str,
        fill_price: float,
        fill_size: float,
        timestamp: float | None = None,
    ) -> ManagedOrder | None:
        """Record a fill (partial or complete) on an order.

        Updates the order's filled size, average fill price, and status.

        Average Fill Price Formula:
            avg_fill = (prev_avg * prev_filled + fill_price * fill_size)
                       / (prev_filled + fill_size)

        Args:
            order_id: Internal order identifier.
            fill_price: Price of this fill.
            fill_size: Size of this fill.
            timestamp: Fill timestamp (defaults to now).

        Returns:
            Updated ManagedOrder, or None if order not found.
        """
        order = self._orders.get(order_id)
        if order is None:
            logger.warning("Fill for unknown order %s", order_id)
            return None

        ts = timestamp or time.time()

        # Update average fill price (volume-weighted)
        prev_value = order.avg_fill_price * order.filled_size
        new_value = fill_price * fill_size
        total_filled = order.filled_size + fill_size

        order.avg_fill_price = (
            (prev_value + new_value) / total_filled if total_filled > 0 else 0.0
        )
        order.filled_size = total_filled
        order.updated_at = ts

        # Record individual fill
        order.fills.append(
            {
                "price": fill_price,
                "size": fill_size,
                "timestamp": ts,
            }
        )

        # Update status
        if order.filled_size >= order.size:
            order.status = OrderStatus.FILLED
            self._total_filled += 1
            logger.info(
                "Order %s fully filled: %.4f @ avg $%.4f",
                order_id,
                order.filled_size,
                order.avg_fill_price,
            )
        else:
            order.status = OrderStatus.PARTIALLY_FILLED
            logger.debug(
                "Order %s partial fill: %.4f/%.4f @ $%.4f",
                order_id,
                order.filled_size,
                order.size,
                fill_price,
            )

        return order

    def mark_cancelled(self, order_id: str) -> ManagedOrder | None:
        """Mark an order as cancelled.

        Args:
            order_id: Internal order identifier.

        Returns:
            Updated ManagedOrder, or None if not found.
        """
        order = self._orders.get(order_id)
        if order is None:
            return None

        if order.is_terminal:
            return order

        order.status = OrderStatus.CANCELLED
        order.updated_at = time.time()
        self._total_cancelled += 1
        logger.info("Order %s cancelled (filled %.4f/%.4f)", order_id, order.filled_size, order.size)
        return order

    def mark_failed(self, order_id: str, reason: str = "") -> ManagedOrder | None:
        """Mark an order as failed.

        Args:
            order_id: Internal order identifier.
            reason: Failure reason.

        Returns:
            Updated ManagedOrder, or None if not found.
        """
        order = self._orders.get(order_id)
        if order is None:
            return None

        order.status = OrderStatus.FAILED
        order.updated_at = time.time()
        self._total_failed += 1
        logger.warning("Order %s failed: %s", order_id, reason)
        return order

    def get_stale_orders(self) -> list[ManagedOrder]:
        """Return all open orders that have exceeded their timeout.

        Returns:
            List of stale ManagedOrder objects.
        """
        return [o for o in self._orders.values() if o.is_stale]

    async def cancel_stale_orders(
        self,
        cancel_fn: Any | None = None,
    ) -> int:
        """Find and cancel all stale orders.

        Args:
            cancel_fn: Optional async callable(order_id) -> bool for exchange
                       cancellation.  If None, orders are only marked locally.

        Returns:
            Number of orders cancelled.
        """
        stale = self.get_stale_orders()
        cancelled = 0

        for order in stale:
            if order.cancel_requested:
                continue

            order.cancel_requested = True

            if cancel_fn is not None:
                try:
                    success = await cancel_fn(order.order_id)
                    if success:
                        self.mark_cancelled(order.order_id)
                        cancelled += 1
                except Exception as exc:
                    logger.warning(
                        "Failed to cancel stale order %s: %s", order.order_id, exc
                    )
            else:
                self.mark_cancelled(order.order_id)
                cancelled += 1

        if cancelled > 0:
            logger.info("Cancelled %d stale orders", cancelled)

        return cancelled

    def get_order(self, order_id: str) -> ManagedOrder | None:
        """Look up an order by internal ID."""
        return self._orders.get(order_id)

    def get_order_by_external_id(self, external_id: str) -> ManagedOrder | None:
        """Look up an order by exchange-assigned ID."""
        order_id = self._external_index.get(external_id)
        if order_id:
            return self._orders.get(order_id)
        return None

    @property
    def open_orders(self) -> list[ManagedOrder]:
        """Return all currently open orders."""
        return [o for o in self._orders.values() if o.is_open]

    def open_orders_for_market(self, market_id: str) -> list[ManagedOrder]:
        """Return open orders for a specific market.

        Args:
            market_id: Polymarket condition ID.

        Returns:
            List of open ManagedOrder objects for this market.
        """
        order_ids = self._market_index.get(market_id, [])
        return [
            self._orders[oid]
            for oid in order_ids
            if oid in self._orders and self._orders[oid].is_open
        ]

    @property
    def filled_orders(self) -> list[ManagedOrder]:
        """Return all fully filled orders."""
        return [
            o for o in self._orders.values() if o.status == OrderStatus.FILLED
        ]

    async def reconcile(
        self,
        fetch_order_status: Any | None = None,
    ) -> int:
        """Reconcile local order state with exchange state.

        For each open order, queries the exchange for current status and
        updates local records.  Detects fills that happened without a
        WebSocket notification.

        Args:
            fetch_order_status: Async callable(external_id) -> dict with keys:
                                status, filled_size, avg_fill_price.

        Returns:
            Number of orders updated.
        """
        if fetch_order_status is None:
            return 0

        updated = 0
        for order in self.open_orders:
            if not order.external_id:
                continue

            try:
                status_data = await fetch_order_status(order.external_id)
            except Exception as exc:
                logger.debug("Reconcile failed for %s: %s", order.order_id, exc)
                continue

            exchange_status = status_data.get("status", "")
            exchange_filled = status_data.get("filled_size", 0.0)
            exchange_price = status_data.get("avg_fill_price", 0.0)

            # Detect new fills
            if exchange_filled > order.filled_size:
                new_fill_size = exchange_filled - order.filled_size
                self.record_fill(
                    order.order_id,
                    fill_price=exchange_price,
                    fill_size=new_fill_size,
                )
                updated += 1

            # Detect external cancellation
            if exchange_status in ("CANCELLED", "EXPIRED") and order.is_open:
                self.mark_cancelled(order.order_id)
                updated += 1

        if updated > 0:
            logger.info("Reconciled %d orders with exchange", updated)

        return updated

    async def start_monitoring(
        self,
        cancel_fn: Any | None = None,
        fetch_order_status: Any | None = None,
    ) -> None:
        """Start background monitoring loop.

        Periodically checks for stale orders and reconciles with exchange.

        Args:
            cancel_fn: Async callable for cancelling orders.
            fetch_order_status: Async callable for fetching exchange order status.
        """
        if self._monitor_task is not None:
            return

        async def _loop() -> None:
            while True:
                try:
                    await self.cancel_stale_orders(cancel_fn)
                    await self.reconcile(fetch_order_status)
                except Exception as exc:
                    logger.warning("Monitor loop error: %s", exc)
                await asyncio.sleep(self.reconcile_interval)

        self._monitor_task = asyncio.create_task(_loop())
        logger.info("Order monitoring started (interval=%.1fs)", self.reconcile_interval)

    async def stop_monitoring(self) -> None:
        """Stop the background monitoring loop."""
        if self._monitor_task is not None:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
            self._monitor_task = None
            logger.info("Order monitoring stopped")

    def cleanup_history(self) -> int:
        """Remove oldest terminal orders exceeding max_history.

        Returns:
            Number of orders removed.
        """
        terminal = [
            (oid, o) for oid, o in self._orders.items() if o.is_terminal
        ]
        if len(terminal) <= self.max_history:
            return 0

        # Sort by updated_at, remove oldest
        terminal.sort(key=lambda x: x[1].updated_at)
        to_remove = len(terminal) - self.max_history
        removed = 0

        for oid, _ in terminal[:to_remove]:
            del self._orders[oid]
            removed += 1

        return removed

    @property
    def stats(self) -> dict[str, Any]:
        """Return order management statistics."""
        open_count = len(self.open_orders)
        filled = [o for o in self._orders.values() if o.status == OrderStatus.FILLED]
        avg_fill_rate = (
            sum(o.fill_rate for o in filled) / len(filled) if filled else 0.0
        )

        return {
            "total_placed": self._total_placed,
            "total_filled": self._total_filled,
            "total_cancelled": self._total_cancelled,
            "total_failed": self._total_failed,
            "currently_open": open_count,
            "tracked_orders": len(self._orders),
            "avg_fill_rate": avg_fill_rate,
        }
