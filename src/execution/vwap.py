"""VWAP (Volume-Weighted Average Price) execution algorithm.

Splits large orders into smaller child slices across a configurable time
window to minimise market impact and achieve a fill price close to the
volume-weighted average.

Algorithm:
    1. Divide the parent order into N slices (based on ``num_slices``).
    2. Schedule each slice at evenly-spaced intervals across ``window_seconds``.
    3. Price each slice at ``target_price ± price_tolerance`` (limit orders).
    4. Track cumulative VWAP vs target and adjust remaining slices when
       execution drifts beyond ``max_deviation_pct``.

Quality Metrics:
    - VWAP achieved vs entry target
    - Slippage = (achieved_vwap - target_price) / target_price
    - Fill rate = filled_size / total_size
    - Target: 80 % filled within 0.5 % of entry over window
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Coroutine

logger = logging.getLogger(__name__)


class VWAPStatus(str, Enum):
    """Lifecycle state of a VWAP execution."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass
class VWAPSlice:
    """A single child slice of the parent VWAP order.

    Attributes:
        slice_index: Ordinal index of this slice.
        target_price: Limit price for the slice.
        target_size: Size to fill.
        filled_price: Actual fill price (0 if unfilled).
        filled_size: Actual filled size.
        scheduled_at: When the slice should be sent.
        sent_at: When it was actually sent.
        order_id: External order identifier (from execution engine).
        status: Lifecycle state.
    """

    slice_index: int = 0
    target_price: float = 0.0
    target_size: float = 0.0
    filled_price: float = 0.0
    filled_size: float = 0.0
    scheduled_at: float = 0.0
    sent_at: float = 0.0
    order_id: str = ""
    status: str = "pending"  # pending | sent | filled | cancelled


@dataclass
class VWAPResult:
    """Aggregate result of a VWAP execution.

    Attributes:
        parent_order_id: Identifier linking slices to the parent request.
        target_price: Original target price.
        total_size: Requested total size.
        filled_size: Sum of filled sizes across slices.
        achieved_vwap: Volume-weighted average fill price.
        slippage_pct: (achieved_vwap - target_price) / target_price.
        fill_rate: filled_size / total_size.
        slices: Individual slice details.
        status: Overall execution status.
        started_at: Execution start time.
        finished_at: Execution end time.
        elapsed_seconds: Wall-clock duration.
    """

    parent_order_id: str = ""
    target_price: float = 0.0
    total_size: float = 0.0
    filled_size: float = 0.0
    achieved_vwap: float = 0.0
    slippage_pct: float = 0.0
    fill_rate: float = 0.0
    slices: list[VWAPSlice] = field(default_factory=list)
    status: VWAPStatus = VWAPStatus.PENDING
    started_at: float = 0.0
    finished_at: float = 0.0
    elapsed_seconds: float = 0.0

    @property
    def meets_quality_target(self) -> bool:
        """Check if execution met the quality target (80% filled within 0.5%)."""
        return self.fill_rate >= 0.80 and abs(self.slippage_pct) <= 0.005


# Type alias for the order-placement callback
PlaceOrderFn = Callable[
    [str, str, float, float],  # market_id, token_id, price, size
    Coroutine[Any, Any, dict[str, Any]],
]


class VWAPExecutor:
    """Split a large order into time-weighted slices to reduce market impact.

    The executor takes a parent order specification and splits it into
    ``num_slices`` child limit orders placed at regular intervals across
    ``window_seconds``.  Each slice is priced at the target price adjusted
    by ``price_tolerance`` (for BUY: target + tolerance; SELL: target - tol).

    Mid-execution, if the cumulative VWAP deviates beyond ``max_deviation_pct``
    from target, the remaining slices are re-priced toward the market to
    improve fill probability.

    Args:
        num_slices: Number of child slices to split the parent into.
        window_seconds: Total time window for execution.
        price_tolerance: Max deviation from target price per slice.
        max_deviation_pct: Re-price trigger threshold (fraction, e.g. 0.005).
        min_slice_size: Minimum size per slice (skip if below this).
    """

    def __init__(
        self,
        num_slices: int = 5,
        window_seconds: float = 60.0,
        price_tolerance: float = 0.005,
        max_deviation_pct: float = 0.005,
        min_slice_size: float = 1.0,
    ) -> None:
        self.num_slices = max(num_slices, 1)
        self.window_seconds = window_seconds
        self.price_tolerance = price_tolerance
        self.max_deviation_pct = max_deviation_pct
        self.min_slice_size = min_slice_size

        # History of completed VWAP executions
        self._history: list[VWAPResult] = []

    async def execute(
        self,
        market_id: str,
        token_id: str,
        side: str,
        target_price: float,
        total_size: float,
        place_order: PlaceOrderFn,
    ) -> VWAPResult:
        """Run a full VWAP execution.

        Args:
            market_id: Polymarket condition ID.
            token_id: Token to trade.
            side: "BUY" or "SELL".
            target_price: Desired average fill price.
            total_size: Total position size.
            place_order: Async callback ``(market_id, token_id, price, size) -> dict``.
                         The returned dict should contain ``order_id``, ``filled_price``,
                         ``filled_size`` keys.

        Returns:
            VWAPResult with aggregate execution metrics.
        """
        result = VWAPResult(
            parent_order_id=f"vwap-{market_id[:8]}-{int(time.time())}",
            target_price=target_price,
            total_size=total_size,
            started_at=time.time(),
            status=VWAPStatus.RUNNING,
        )

        # Build slices
        slices = self._build_slices(target_price, total_size, side)
        result.slices = slices

        if not slices:
            result.status = VWAPStatus.FAILED
            result.finished_at = time.time()
            result.elapsed_seconds = result.finished_at - result.started_at
            return result

        # Schedule and execute slices
        interval = self.window_seconds / len(slices) if len(slices) > 1 else 0.0

        for i, sl in enumerate(slices):
            # Wait for scheduled time (skip wait for first slice)
            if i > 0 and interval > 0:
                await asyncio.sleep(interval)

            sl.sent_at = time.time()

            # Check if we need to re-price based on current VWAP drift
            current_vwap = self._compute_vwap(slices[:i])
            if current_vwap > 0 and i > 0:
                drift = (current_vwap - target_price) / target_price
                if abs(drift) > self.max_deviation_pct:
                    sl.target_price = self._adjust_price(
                        target_price, drift, side
                    )
                    logger.info(
                        "VWAP drift %.4f%% — re-priced slice %d to %.4f",
                        drift * 100,
                        i,
                        sl.target_price,
                    )

            try:
                resp = await place_order(
                    market_id, token_id, sl.target_price, sl.target_size
                )
                sl.order_id = resp.get("order_id", "")
                sl.filled_price = resp.get("filled_price", sl.target_price)
                sl.filled_size = resp.get("filled_size", sl.target_size)
                sl.status = "filled" if sl.filled_size > 0 else "sent"
            except Exception as exc:
                logger.warning("VWAP slice %d failed: %s", i, exc)
                sl.status = "cancelled"

        # Compute aggregate metrics
        result.finished_at = time.time()
        result.elapsed_seconds = result.finished_at - result.started_at
        result.achieved_vwap = self._compute_vwap(slices)
        result.filled_size = sum(s.filled_size for s in slices)
        result.fill_rate = (
            result.filled_size / total_size if total_size > 0 else 0.0
        )
        if target_price > 0:
            result.slippage_pct = (
                (result.achieved_vwap - target_price) / target_price
                if result.achieved_vwap > 0
                else 0.0
            )

        result.status = (
            VWAPStatus.COMPLETED if result.filled_size > 0 else VWAPStatus.FAILED
        )

        self._history.append(result)

        logger.info(
            "VWAP %s: filled=%.1f/%.1f vwap=%.4f slip=%.4f%% quality=%s",
            result.parent_order_id,
            result.filled_size,
            total_size,
            result.achieved_vwap,
            result.slippage_pct * 100,
            "PASS" if result.meets_quality_target else "MISS",
        )

        return result

    def _build_slices(
        self,
        target_price: float,
        total_size: float,
        side: str,
    ) -> list[VWAPSlice]:
        """Build evenly-sized child slices.

        Each slice gets ``total_size / num_slices`` rounded to avoid dust.
        The last slice absorbs any remainder.

        Args:
            target_price: Desired price.
            total_size: Total order size.
            side: "BUY" or "SELL".

        Returns:
            List of VWAPSlice objects.
        """
        if total_size <= 0 or target_price <= 0:
            return []

        n = self.num_slices
        base_size = total_size / n
        if base_size < self.min_slice_size:
            # Reduce slice count to meet minimum
            n = max(int(total_size / self.min_slice_size), 1)
            base_size = total_size / n

        slices: list[VWAPSlice] = []
        remaining = total_size

        for i in range(n):
            size = base_size if i < n - 1 else remaining
            remaining -= size

            # Apply price tolerance: improve price for fills
            if side.upper() == "BUY":
                price = target_price + self.price_tolerance
            else:
                price = target_price - self.price_tolerance

            # Clamp to valid range
            price = max(0.001, min(price, 0.999))

            slices.append(
                VWAPSlice(
                    slice_index=i,
                    target_price=round(price, 4),
                    target_size=round(size, 4),
                )
            )

        return slices

    @staticmethod
    def _compute_vwap(slices: list[VWAPSlice]) -> float:
        """Compute volume-weighted average price across filled slices.

        Formula:
            VWAP = Σ(price_i * size_i) / Σ(size_i)

        Args:
            slices: List of slices to aggregate.

        Returns:
            VWAP or 0.0 if no fills.
        """
        total_value = 0.0
        total_size = 0.0
        for s in slices:
            if s.filled_size > 0 and s.filled_price > 0:
                total_value += s.filled_price * s.filled_size
                total_size += s.filled_size
        return total_value / total_size if total_size > 0 else 0.0

    def _adjust_price(
        self,
        target_price: float,
        drift: float,
        side: str,
    ) -> float:
        """Adjust slice price to compensate for VWAP drift.

        If VWAP is drifting above target for buys, reduce the next slice price
        to pull the average back down.  Vice versa for sells.

        Args:
            target_price: Original target.
            drift: Current drift fraction (positive = above target).
            side: "BUY" or "SELL".

        Returns:
            Adjusted price.
        """
        # Compensate: if buying and VWAP too high, lower next price
        adjustment = -drift * target_price * 0.5
        if side.upper() == "SELL":
            adjustment = -adjustment

        adjusted = target_price + adjustment
        return max(0.001, min(round(adjusted, 4), 0.999))

    @property
    def history(self) -> list[VWAPResult]:
        """Return completed VWAP executions."""
        return list(self._history)

    @property
    def average_slippage(self) -> float:
        """Average slippage across all completed executions."""
        completed = [r for r in self._history if r.status == VWAPStatus.COMPLETED]
        if not completed:
            return 0.0
        return sum(abs(r.slippage_pct) for r in completed) / len(completed)

    @property
    def quality_rate(self) -> float:
        """Fraction of executions meeting the quality target."""
        completed = [r for r in self._history if r.status == VWAPStatus.COMPLETED]
        if not completed:
            return 0.0
        return sum(1 for r in completed if r.meets_quality_target) / len(completed)

    @property
    def stats(self) -> dict[str, Any]:
        """Return executor statistics."""
        return {
            "total_executions": len(self._history),
            "completed": sum(
                1 for r in self._history if r.status == VWAPStatus.COMPLETED
            ),
            "average_slippage_pct": self.average_slippage,
            "quality_rate": self.quality_rate,
            "average_fill_rate": (
                sum(r.fill_rate for r in self._history) / len(self._history)
                if self._history
                else 0.0
            ),
        }
