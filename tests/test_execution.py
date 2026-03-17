"""Tests for order execution in dry-run mode."""

from __future__ import annotations

import asyncio

import pytest

from src.constants import OrderStatus, Side
from src.execution.executor import ExecutionEngine, Fill, Order


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def engine() -> ExecutionEngine:
    return ExecutionEngine(
        dry_run=True,
        price_improvement=0.01,
        order_timeout=5,
        max_retries=2,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestDryRunExecution:
    """Test order placement and fill simulation in dry-run mode."""

    @pytest.mark.asyncio
    async def test_place_order_fills_immediately(self, engine: ExecutionEngine) -> None:
        """In dry-run mode, limit orders fill immediately at the limit price."""
        order = await engine.place_order(
            market_id="market_001",
            token_id="yes_token_001",
            side=Side.BUY,
            price=0.50,
            size=100.0,
        )
        assert order.status == OrderStatus.FILLED
        assert order.filled_price == 0.50
        assert order.filled_size == 100.0

    @pytest.mark.asyncio
    async def test_fill_is_recorded(self, engine: ExecutionEngine) -> None:
        """Each simulated fill should appear in the fills list."""
        await engine.place_order("m1", "t1", Side.BUY, 0.45, 50.0)
        assert len(engine.fills) == 1
        fill = engine.fills[0]
        assert fill.simulated is True
        assert fill.price == 0.45
        assert fill.size == 50.0

    @pytest.mark.asyncio
    async def test_cancel_pending_order(self, engine: ExecutionEngine) -> None:
        """Should be able to cancel an order that hasn't been filled.

        Note: In dry-run mode orders fill immediately, so we need to
        test the cancel path by first creating a PENDING order manually.
        """
        order = Order(
            market_id="m1",
            token_id="t1",
            side=Side.BUY,
            price=0.50,
            size=100.0,
            status=OrderStatus.OPEN,
        )
        engine._orders[order.id] = order
        result = await engine.cancel_order(order.id)
        assert result is True
        assert engine._orders[order.id].status == OrderStatus.CANCELLED

    @pytest.mark.asyncio
    async def test_cancel_nonexistent_order(self, engine: ExecutionEngine) -> None:
        result = await engine.cancel_order("doesnt_exist")
        assert result is False

    @pytest.mark.asyncio
    async def test_cancel_already_filled(self, engine: ExecutionEngine) -> None:
        """Cannot cancel a filled order."""
        order = await engine.place_order("m1", "t1", Side.BUY, 0.50, 100.0)
        result = await engine.cancel_order(order.id)
        assert result is False  # already FILLED

    @pytest.mark.asyncio
    async def test_cancel_all(self, engine: ExecutionEngine) -> None:
        """cancel_all should cancel all open orders."""
        # Manually create open orders (dry-run fills immediately)
        for i in range(3):
            order = Order(
                market_id=f"m{i}",
                token_id=f"t{i}",
                side=Side.BUY,
                price=0.50,
                size=50.0,
                status=OrderStatus.OPEN,
            )
            engine._orders[order.id] = order

        cancelled = await engine.cancel_all()
        assert cancelled == 3

    @pytest.mark.asyncio
    async def test_open_orders_property(self, engine: ExecutionEngine) -> None:
        """open_orders should only return non-terminal orders."""
        o1 = Order(market_id="m1", status=OrderStatus.OPEN)
        o2 = Order(market_id="m2", status=OrderStatus.FILLED)
        o3 = Order(market_id="m3", status=OrderStatus.PENDING)
        engine._orders = {o.id: o for o in [o1, o2, o3]}

        assert len(engine.open_orders) == 2

    @pytest.mark.asyncio
    async def test_multiple_orders_independent(self, engine: ExecutionEngine) -> None:
        """Multiple orders should each get independent fills."""
        o1 = await engine.place_order("m1", "t1", Side.BUY, 0.40, 200.0)
        o2 = await engine.place_order("m1", "t2", Side.BUY, 0.55, 200.0)

        assert o1.status == OrderStatus.FILLED
        assert o2.status == OrderStatus.FILLED
        assert o1.filled_price == 0.40
        assert o2.filled_price == 0.55
        assert len(engine.fills) == 2

    @pytest.mark.asyncio
    async def test_sell_order(self, engine: ExecutionEngine) -> None:
        """Sell orders should also fill in dry-run mode."""
        order = await engine.place_order("m1", "t1", Side.SELL, 0.60, 150.0)
        assert order.status == OrderStatus.FILLED
        assert order.side == Side.SELL
        assert order.filled_size == 150.0


class TestOrderDataclass:
    """Test Order dataclass defaults and fields."""

    def test_default_status_is_pending(self) -> None:
        order = Order()
        assert order.status == OrderStatus.PENDING

    def test_unique_ids(self) -> None:
        o1 = Order()
        o2 = Order()
        assert o1.id != o2.id

    def test_fields_assigned(self) -> None:
        order = Order(
            market_id="m1",
            token_id="t1",
            side=Side.SELL,
            price=0.75,
            size=50.0,
        )
        assert order.market_id == "m1"
        assert order.side == Side.SELL
        assert order.price == 0.75


class TestFillDataclass:
    """Test Fill dataclass."""

    def test_fill_creation(self) -> None:
        fill = Fill(
            order_id="abc",
            market_id="m1",
            token_id="t1",
            side=Side.BUY,
            price=0.45,
            size=100.0,
            simulated=True,
        )
        assert fill.price == 0.45
        assert fill.simulated is True
        assert fill.timestamp > 0
