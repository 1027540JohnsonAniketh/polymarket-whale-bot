"""
Central risk manager for the Polymarket trading bot.

Enforces all risk limits before allowing trades:
    - Per-market position limits
    - Total portfolio exposure limits
    - Daily volume limits
    - Drawdown limits (halt trading if exceeded)
    - Correlation checks (prevent over-concentration)
    - Kill switch for emergency halt

All trade requests must pass through the risk manager before execution.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class RiskStatus(str, Enum):
    """Overall risk system status."""

    ACTIVE = "active"
    CAUTIOUS = "cautious"
    HALTED = "halted"
    KILL_SWITCH = "kill_switch"


@dataclass
class RiskCheckResult:
    """Result of a risk check on a proposed trade.

    Attributes:
        approved: Whether the trade is allowed.
        adjusted_size: Approved size (may be reduced from requested).
        rejection_reasons: List of reasons if not approved.
        warnings: Non-blocking risk warnings.
        risk_metrics: Current risk metrics snapshot.
    """

    approved: bool = True
    adjusted_size: float = 0.0
    rejection_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    risk_metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class Position:
    """Tracked position for risk management."""

    market_id: str = ""
    market_slug: str = ""
    side: str = ""
    size: float = 0.0
    entry_price: float = 0.0
    current_price: float = 0.0
    value_usd: float = 0.0
    pnl: float = 0.0
    opened_at: float = field(default_factory=time.time)

    @property
    def cost_basis(self) -> float:
        return self.size * self.entry_price

    @property
    def unrealized_pnl(self) -> float:
        return (self.current_price - self.entry_price) * self.size


@dataclass
class DailyStats:
    """Daily trading statistics for limit tracking."""

    date: str = ""
    volume_usd: float = 0.0
    trades_count: int = 0
    pnl: float = 0.0
    peak_equity: float = 0.0
    max_drawdown: float = 0.0


class AsyncRiskManager:
    """Async risk manager that gates all trading activity.

    Every proposed trade must pass through check_trade() before execution.

    Args:
        max_position_per_market: Maximum USD exposure per market.
        max_total_exposure: Maximum total USD across all positions.
        max_daily_volume: Maximum daily traded volume in USD.
        max_drawdown_pct: Maximum drawdown before halting (0.0-1.0).
        max_open_positions: Maximum number of simultaneous positions.
        max_correlation_pct: Maximum portfolio allocation to correlated markets.
        initial_equity: Starting equity for drawdown tracking.
    """

    def __init__(
        self,
        max_position_per_market: float = 1000.0,
        max_total_exposure: float = 10000.0,
        max_daily_volume: float = 10000.0,
        max_drawdown_pct: float = 0.05,
        max_open_positions: int = 10,
        max_correlation_pct: float = 0.30,
        initial_equity: float = 10000.0,
    ) -> None:
        self.max_position_per_market = max_position_per_market
        self.max_total_exposure = max_total_exposure
        self.max_daily_volume = max_daily_volume
        self.max_drawdown_pct = max_drawdown_pct
        self.max_open_positions = max_open_positions
        self.max_correlation_pct = max_correlation_pct

        self._positions: dict[str, Position] = {}
        self._equity = initial_equity
        self._peak_equity = initial_equity
        self._daily_stats = DailyStats(date=self._today(), peak_equity=initial_equity)
        self._status = RiskStatus.ACTIVE
        self._kill_switch_reason: str = ""
        self._correlation_groups: dict[str, set[str]] = {}
        self._lock = asyncio.Lock()

    async def check_trade(
        self,
        market_id: str,
        side: str,
        size: float,
        price: float,
        market_slug: str = "",
    ) -> RiskCheckResult:
        """Check whether a proposed trade passes all risk limits.

        Checks performed in order:
            1. Kill switch / halt status
            2. Per-market position limit
            3. Total exposure limit
            4. Daily volume limit
            5. Max open positions count
            6. Drawdown limit (halt = (peak - current) / peak)
            7. Correlation concentration

        Args:
            market_id: Polymarket condition ID.
            side: "YES" or "NO" / "BUY" or "SELL".
            size: Number of tokens to trade.
            price: Trade price per token.
            market_slug: Human-readable identifier.

        Returns:
            RiskCheckResult with approval status and any adjustments.
        """
        async with self._lock:
            result = RiskCheckResult(
                adjusted_size=size,
                risk_metrics=self._snapshot_metrics(),
            )

            # 1. Kill switch check
            if self._status in (RiskStatus.HALTED, RiskStatus.KILL_SWITCH):
                result.approved = False
                result.rejection_reasons.append(
                    f"Trading {self._status.value}: {self._kill_switch_reason}"
                )
                return result

            # 2. Per-market position limit
            existing = self._positions.get(market_id)
            existing_value = existing.value_usd if existing else 0.0
            new_total = existing_value + size * price

            if new_total > self.max_position_per_market:
                remaining = max(0, self.max_position_per_market - existing_value)
                if remaining <= 0:
                    result.approved = False
                    result.rejection_reasons.append(
                        f"Market position limit: ${existing_value:.2f} / "
                        f"${self.max_position_per_market:.2f}"
                    )
                    return result
                result.adjusted_size = remaining / price
                result.warnings.append(
                    f"Size reduced to {result.adjusted_size:.2f} for position limit"
                )

            # 3. Total exposure limit
            total_exp = self.total_exposure + result.adjusted_size * price
            if total_exp > self.max_total_exposure:
                remaining = max(0, self.max_total_exposure - self.total_exposure)
                if remaining <= 0:
                    result.approved = False
                    result.rejection_reasons.append(
                        f"Total exposure limit: ${self.total_exposure:.2f} / "
                        f"${self.max_total_exposure:.2f}"
                    )
                    return result
                result.adjusted_size = min(result.adjusted_size, remaining / price)
                result.warnings.append(
                    f"Size reduced to {result.adjusted_size:.2f} for exposure limit"
                )

            # 4. Daily volume limit
            self._ensure_daily_stats()
            projected = self._daily_stats.volume_usd + (result.adjusted_size * price)
            if projected > self.max_daily_volume:
                remaining = max(0, self.max_daily_volume - self._daily_stats.volume_usd)
                if remaining <= 0:
                    result.approved = False
                    result.rejection_reasons.append(
                        f"Daily volume limit: ${self._daily_stats.volume_usd:.2f} / "
                        f"${self.max_daily_volume:.2f}"
                    )
                    return result
                result.adjusted_size = remaining / price
                result.warnings.append(
                    f"Size reduced to {result.adjusted_size:.2f} for daily limit"
                )

            # 5. Max open positions
            if market_id not in self._positions:
                if len(self._positions) >= self.max_open_positions:
                    result.approved = False
                    result.rejection_reasons.append(
                        f"Max positions: {len(self._positions)} / {self.max_open_positions}"
                    )
                    return result

            # 6. Drawdown check
            dd = self.current_drawdown
            if dd >= self.max_drawdown_pct:
                self._status = RiskStatus.HALTED
                self._kill_switch_reason = (
                    f"Drawdown {dd:.2%} >= limit {self.max_drawdown_pct:.2%}"
                )
                result.approved = False
                result.rejection_reasons.append(self._kill_switch_reason)
                logger.warning("RISK HALT: %s", self._kill_switch_reason)
                return result

            # 7. Correlation check
            corr_warn = self._check_correlation(market_id, result.adjusted_size * price)
            if corr_warn:
                result.warnings.append(corr_warn)
                if self._status == RiskStatus.ACTIVE:
                    self._status = RiskStatus.CAUTIOUS

            # Min viable size
            if result.adjusted_size * price < 0.10:
                result.approved = False
                result.rejection_reasons.append("Adjusted size below minimum ($0.10)")
                return result

            result.risk_metrics = self._snapshot_metrics()
            return result

    async def record_trade(
        self,
        market_id: str,
        market_slug: str,
        side: str,
        size: float,
        price: float,
    ) -> None:
        """Record an executed trade and update portfolio state."""
        async with self._lock:
            trade_value = size * price

            if market_id in self._positions:
                pos = self._positions[market_id]
                total_cost = pos.cost_basis + trade_value
                total_size = pos.size + size
                pos.entry_price = total_cost / total_size if total_size > 0 else 0
                pos.size = total_size
                pos.current_price = price
                pos.value_usd = total_size * price
            else:
                self._positions[market_id] = Position(
                    market_id=market_id,
                    market_slug=market_slug,
                    side=side,
                    size=size,
                    entry_price=price,
                    current_price=price,
                    value_usd=trade_value,
                )

            self._ensure_daily_stats()
            self._daily_stats.volume_usd += trade_value
            self._daily_stats.trades_count += 1

    async def close_position(self, market_id: str, exit_price: float) -> float:
        """Close a position and return realized PnL."""
        async with self._lock:
            if market_id not in self._positions:
                return 0.0

            pos = self._positions.pop(market_id)
            pnl = (exit_price - pos.entry_price) * pos.size

            self._equity += pnl
            if self._equity > self._peak_equity:
                self._peak_equity = self._equity

            self._ensure_daily_stats()
            self._daily_stats.pnl += pnl
            return pnl

    async def update_prices(self, price_updates: dict[str, float]) -> None:
        """Update current prices for all tracked positions."""
        async with self._lock:
            for market_id, price in price_updates.items():
                if market_id in self._positions:
                    pos = self._positions[market_id]
                    pos.current_price = price
                    pos.value_usd = pos.size * price
                    pos.pnl = pos.unrealized_pnl

    def activate_kill_switch(self, reason: str) -> None:
        """Activate emergency kill switch to halt all trading."""
        self._status = RiskStatus.KILL_SWITCH
        self._kill_switch_reason = reason
        logger.critical("KILL SWITCH ACTIVATED: %s", reason)

    def deactivate_kill_switch(self) -> None:
        """Deactivate kill switch and resume trading."""
        if self._status == RiskStatus.KILL_SWITCH:
            self._status = RiskStatus.ACTIVE
            self._kill_switch_reason = ""

    def reset_daily_stats(self) -> None:
        """Reset daily statistics (call at start of new trading day)."""
        self._daily_stats = DailyStats(date=self._today(), peak_equity=self._equity)
        if self._status == RiskStatus.HALTED:
            self._status = RiskStatus.ACTIVE
            self._kill_switch_reason = ""

    def add_correlation_group(self, group_name: str, market_ids: set[str]) -> None:
        """Define a group of correlated markets."""
        self._correlation_groups[group_name] = market_ids

    @property
    def status(self) -> RiskStatus:
        return self._status

    @property
    def total_exposure(self) -> float:
        return sum(p.value_usd for p in self._positions.values())

    @property
    def total_unrealized_pnl(self) -> float:
        return sum(p.unrealized_pnl for p in self._positions.values())

    @property
    def current_drawdown(self) -> float:
        """Drawdown = (peak_equity - current_equity) / peak_equity."""
        if self._peak_equity <= 0:
            return 0.0
        current = self._equity + self.total_unrealized_pnl
        return max(0, (self._peak_equity - current) / self._peak_equity)

    @property
    def positions(self) -> list[Position]:
        return list(self._positions.values())

    @property
    def equity(self) -> float:
        return self._equity

    def _check_correlation(self, market_id: str, trade_value: float) -> str | None:
        for group_name, group_ids in self._correlation_groups.items():
            if market_id not in group_ids:
                continue
            group_exp = sum(
                p.value_usd for mid, p in self._positions.items() if mid in group_ids
            )
            group_exp += trade_value
            total = self.total_exposure + trade_value
            if total > 0:
                pct = group_exp / total
                if pct > self.max_correlation_pct:
                    return (
                        f"Correlated '{group_name}': {pct:.1%} > "
                        f"{self.max_correlation_pct:.1%}"
                    )
        return None

    def _ensure_daily_stats(self) -> None:
        today = self._today()
        if self._daily_stats.date != today:
            self.reset_daily_stats()

    def _snapshot_metrics(self) -> dict[str, Any]:
        return {
            "status": self._status.value,
            "equity": self._equity,
            "peak_equity": self._peak_equity,
            "total_exposure": self.total_exposure,
            "unrealized_pnl": self.total_unrealized_pnl,
            "current_drawdown": self.current_drawdown,
            "open_positions": len(self._positions),
            "daily_volume": self._daily_stats.volume_usd,
            "daily_trades": self._daily_stats.trades_count,
            "daily_pnl": self._daily_stats.pnl,
        }

    @staticmethod
    def _today() -> str:
        return time.strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Compatibility layer for tests and main.py
# ---------------------------------------------------------------------------


@dataclass
class PositionInfo:
    """Simplified position info used by tests and main.py."""

    market_id: str = ""
    size_usd: float = 0.0
    entry_price: float = 0.0
    current_price: float = 0.0


@dataclass
class _SyncRiskCheckResult:
    """Synchronous risk check result with .allowed / .reason interface."""

    allowed: bool = True
    reason: str = ""

    def __bool__(self) -> bool:
        return self.allowed


@dataclass
class RiskState:
    """Mutable state container used by the synchronous RiskManager facade."""

    open_positions: list[PositionInfo] = field(default_factory=list)
    daily_volume: float = 0.0
    buy_volume: float = 0.0
    sell_volume: float = 0.0
    peak_equity: float = 0.0
    current_equity: float = 0.0


class _SyncRiskManager:
    """Synchronous risk manager facade expected by tests and main.py.

    Wraps configuration from a Config object and provides synchronous
    check_trade / record_fill / update_equity methods.
    """

    def __init__(self, config: Any) -> None:
        risk_cfg = config.risk
        strategy_cfg = config.strategy

        self._max_open_positions: int = getattr(risk_cfg, "max_open_positions", 10)
        self._max_drawdown_pct: float = getattr(risk_cfg, "max_drawdown_pct", 0.05)
        self._vpin_threshold: float = getattr(risk_cfg, "vpin_threshold", 0.6)
        self._max_total_exposure_usd: float = getattr(risk_cfg, "max_total_exposure_usd", 10000.0)
        self._kelly_fraction: float = getattr(risk_cfg, "kelly_fraction", 0.25)
        self._max_position_size_usd: float = getattr(strategy_cfg, "max_position_size_usd", 1000.0)
        self._max_daily_volume: float = getattr(strategy_cfg, "max_daily_volume", 10000.0)

        self.state = RiskState()

    def update_equity(self, equity: float) -> None:
        self.state.current_equity = equity
        self.state.peak_equity = max(self.state.peak_equity, equity)

    def check_trade(self, market_id: str, size_usd: float) -> _SyncRiskCheckResult:
        # Max positions
        existing_ids = {p.market_id for p in self.state.open_positions}
        if market_id not in existing_ids and len(self.state.open_positions) >= self._max_open_positions:
            return _SyncRiskCheckResult(allowed=False, reason="Max positions reached")

        # Per-market position limit
        existing_size = sum(
            p.size_usd for p in self.state.open_positions if p.market_id == market_id
        )
        if existing_size + size_usd > self._max_position_size_usd:
            return _SyncRiskCheckResult(allowed=False, reason="Position size exceeded")

        # Total exposure
        total_exp = sum(p.size_usd for p in self.state.open_positions) + size_usd
        if total_exp > self._max_total_exposure_usd:
            return _SyncRiskCheckResult(allowed=False, reason="Total exposure exceeded")

        # Drawdown
        if self.state.peak_equity > 0:
            dd = (self.state.peak_equity - self.state.current_equity) / self.state.peak_equity
            if dd >= self._max_drawdown_pct:
                return _SyncRiskCheckResult(allowed=False, reason="Drawdown limit exceeded")

        # VPIN
        if self.vpin > self._vpin_threshold:
            return _SyncRiskCheckResult(allowed=False, reason="VPIN threshold exceeded")

        # Daily volume
        if self.state.daily_volume + size_usd > self._max_daily_volume:
            return _SyncRiskCheckResult(allowed=False, reason="Daily volume limit exceeded")

        return _SyncRiskCheckResult(allowed=True, reason="")

    def record_fill(self, side: str, size_usd: float) -> None:
        self.state.daily_volume += size_usd
        if side.upper() == "BUY":
            self.state.buy_volume += size_usd
        else:
            self.state.sell_volume += size_usd

    def reset_daily(self) -> None:
        self.state.daily_volume = 0.0
        self.state.buy_volume = 0.0
        self.state.sell_volume = 0.0

    def optimal_size(
        self,
        win_prob: float,
        odds: float,
        max_size: float | None = None,
    ) -> float:
        from src.risk.kelly import kelly_size

        frac = kelly_size(win_prob, odds, self._kelly_fraction)
        size = frac * self.state.current_equity
        cap = max_size if max_size is not None else self._max_position_size_usd
        return min(size, cap)

    @property
    def vpin(self) -> float:
        from src.risk.vpin import calculate_vpin

        return calculate_vpin(self.state.buy_volume, self.state.sell_volume)

    def var_95(self) -> float:
        from src.risk.var import value_at_risk

        return value_at_risk(self.state.current_equity, 0.25, confidence=0.95, days=1)

    @property
    def drawdown_pct(self) -> float:
        if self.state.peak_equity <= 0:
            return 0.0
        return max(
            0.0,
            (self.state.peak_equity - self.state.current_equity) / self.state.peak_equity,
        )

    @property
    def position_utilization(self) -> float:
        return len(self.state.open_positions) / self._max_open_positions if self._max_open_positions > 0 else 0.0


# Public name used by tests and main.py
RiskManager = _SyncRiskManager
