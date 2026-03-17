"""
Volume-Synchronized Probability of Informed Trading (VPIN) calculator.

VPIN measures buy/sell volume imbalance to detect informed trader activity.

Core Formula:
    VPIN = |V_buy - V_sell| / (V_buy + V_sell)

Interpretation:
    VPIN in [0, 1]
    - < 0.3:  Normal conditions, safe to trade
    - 0.3-0.6: Moderate imbalance, widen spreads
    - > 0.6:  High informed trading, halt market making

Rolling Window:
    Uses volume-synchronized buckets (fixed volume per bucket).
    VPIN = sum(per-bucket imbalance) / sum(per-bucket volume)
    across a rolling window of N completed buckets.

Actions when VPIN exceeds threshold:
    - Halt market making / spread capture
    - Widen limit order spreads
    - Reduce position sizes
    - Alert risk manager
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class VPINLevel(str, Enum):
    """VPIN risk level classification."""

    NORMAL = "normal"
    ELEVATED = "elevated"
    CRITICAL = "critical"


@dataclass
class VPINAlert:
    """Alert generated when VPIN exceeds threshold.

    Attributes:
        alert_id: Monotonically increasing alert counter.
        market_id: Market where high VPIN detected.
        vpin_value: Current VPIN value.
        level: Risk level classification.
        buy_volume: Aggregate buy volume in window.
        sell_volume: Aggregate sell volume in window.
        recommended_action: What the bot should do.
        timestamp: Alert generation time.
    """

    alert_id: int = 0
    market_id: str = ""
    vpin_value: float = 0.0
    level: VPINLevel = VPINLevel.NORMAL
    buy_volume: float = 0.0
    sell_volume: float = 0.0
    recommended_action: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class VolumeBucket:
    """A single volume-synchronized bucket."""

    buy_volume: float = 0.0
    sell_volume: float = 0.0
    total_volume: float = 0.0
    start_time: float = field(default_factory=time.time)
    end_time: float = 0.0
    trade_count: int = 0

    @property
    def imbalance(self) -> float:
        return abs(self.buy_volume - self.sell_volume)


class VPINCalculator:
    """Calculates VPIN using volume-synchronized buckets.

    Process:
        1. Trades fill fixed-volume buckets.
        2. Completed buckets enter rolling window.
        3. VPIN = sum(imbalances) / sum(volumes) across window.

    Args:
        bucket_volume: Volume per bucket.
        window_size: Number of buckets in rolling window.
        alert_threshold: VPIN for critical alert (default 0.6).
        elevated_threshold: VPIN for elevated warning (default 0.3).
        market_id: Market identifier.
    """

    def __init__(
        self,
        bucket_volume: float = 1000.0,
        window_size: int = 50,
        alert_threshold: float = 0.6,
        elevated_threshold: float = 0.3,
        market_id: str = "",
    ) -> None:
        self.bucket_volume = bucket_volume
        self.window_size = window_size
        self.alert_threshold = alert_threshold
        self.elevated_threshold = elevated_threshold
        self.market_id = market_id

        self._buckets: deque[VolumeBucket] = deque(maxlen=window_size)
        self._current_bucket = VolumeBucket()
        self._alert_counter: int = 0
        self._vpin_history: deque[tuple[float, float]] = deque(maxlen=10000)
        self._current_vpin: float = 0.0
        self._current_level: VPINLevel = VPINLevel.NORMAL

    def add_trade(self, volume: float, is_buy: bool) -> VPINAlert | None:
        """Add a trade and recompute VPIN when a bucket fills.

        Args:
            volume: Trade volume in tokens.
            is_buy: Whether this is a buy trade.

        Returns:
            VPINAlert if threshold crossed, None otherwise.
        """
        remaining = volume

        while remaining > 0:
            space = self.bucket_volume - self._current_bucket.total_volume
            fill = min(remaining, space)

            if is_buy:
                self._current_bucket.buy_volume += fill
            else:
                self._current_bucket.sell_volume += fill

            self._current_bucket.total_volume += fill
            self._current_bucket.trade_count += 1
            remaining -= fill

            if self._current_bucket.total_volume >= self.bucket_volume:
                self._current_bucket.end_time = time.time()
                self._buckets.append(self._current_bucket)
                self._current_bucket = VolumeBucket()

                self._current_vpin = self._compute_vpin()
                self._vpin_history.append((time.time(), self._current_vpin))
                self._current_level = self._classify_level(self._current_vpin)

        return self._check_alert()

    def add_trade_with_classification(
        self,
        price: float,
        volume: float,
        prev_midpoint: float,
    ) -> VPINAlert | None:
        """Add trade with automatic buy/sell classification via tick rule.

        Tick Rule:
            price > midpoint -> buy
            price < midpoint -> sell
            price == midpoint -> split 50/50

        Args:
            price: Trade price.
            volume: Trade volume.
            prev_midpoint: Previous midpoint for classification.

        Returns:
            VPINAlert if threshold crossed.
        """
        if price > prev_midpoint:
            return self.add_trade(volume, is_buy=True)
        elif price < prev_midpoint:
            return self.add_trade(volume, is_buy=False)
        else:
            alert = self.add_trade(volume / 2, is_buy=True)
            alert2 = self.add_trade(volume / 2, is_buy=False)
            return alert2 or alert

    def _compute_vpin(self) -> float:
        """VPIN = sum(|buy_i - sell_i|) / sum(total_i) across buckets."""
        if not self._buckets:
            return 0.0
        total_imbalance = sum(b.imbalance for b in self._buckets)
        total_volume = sum(b.total_volume for b in self._buckets)
        if total_volume == 0:
            return 0.0
        return total_imbalance / total_volume

    def _classify_level(self, vpin: float) -> VPINLevel:
        if vpin >= self.alert_threshold:
            return VPINLevel.CRITICAL
        elif vpin >= self.elevated_threshold:
            return VPINLevel.ELEVATED
        return VPINLevel.NORMAL

    def _check_alert(self) -> VPINAlert | None:
        if self._current_level == VPINLevel.NORMAL:
            return None

        self._alert_counter += 1

        if self._current_level == VPINLevel.CRITICAL:
            action = "HALT trading and cancel open orders"
        else:
            action = "WIDEN spreads and reduce position sizes"

        buy_vol = sum(b.buy_volume for b in self._buckets)
        sell_vol = sum(b.sell_volume for b in self._buckets)

        alert = VPINAlert(
            alert_id=self._alert_counter,
            market_id=self.market_id,
            vpin_value=self._current_vpin,
            level=self._current_level,
            buy_volume=buy_vol,
            sell_volume=sell_vol,
            recommended_action=action,
        )

        logger.warning(
            "VPIN alert [%d]: %s VPIN=%.4f market=%s",
            alert.alert_id, self._current_level.value,
            self._current_vpin, self.market_id,
        )
        return alert

    @property
    def current_vpin(self) -> float:
        return self._current_vpin

    @property
    def current_level(self) -> VPINLevel:
        return self._current_level

    @property
    def is_trading_safe(self) -> bool:
        """Whether trading is safe based on current VPIN."""
        return self._current_level != VPINLevel.CRITICAL

    @property
    def should_widen_spreads(self) -> bool:
        return self._current_level in (VPINLevel.ELEVATED, VPINLevel.CRITICAL)

    def get_vpin_history(self, last_n: int = 100) -> list[tuple[float, float]]:
        """Return recent (timestamp, vpin_value) history."""
        return list(self._vpin_history)[-last_n:]

    def reset(self) -> None:
        """Reset calculator state."""
        self._buckets.clear()
        self._current_bucket = VolumeBucket()
        self._current_vpin = 0.0
        self._current_level = VPINLevel.NORMAL
        self._vpin_history.clear()

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "market_id": self.market_id,
            "current_vpin": self._current_vpin,
            "current_level": self._current_level.value,
            "buckets_filled": len(self._buckets),
            "window_size": self.window_size,
            "alerts_generated": self._alert_counter,
            "is_trading_safe": self.is_trading_safe,
        }


def calculate_vpin(buy_volume: float, sell_volume: float) -> float:
    """Standalone VPIN calculation from aggregate buy/sell volumes.

    VPIN = |V_buy - V_sell| / (V_buy + V_sell)

    Args:
        buy_volume: Total buy volume.
        sell_volume: Total sell volume.

    Returns:
        VPIN value between 0.0 and 1.0. Returns 0.0 if no volume.
    """
    total = buy_volume + sell_volume
    if total == 0:
        return 0.0
    return abs(buy_volume - sell_volume) / total
