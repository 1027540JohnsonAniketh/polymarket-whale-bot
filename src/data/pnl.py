"""PnL tracking and performance analytics.

Provides realized/unrealized PnL calculation, daily/weekly/monthly summaries,
win rate, Sharpe ratio, and max drawdown.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from src.data.store import DataStore, PositionRow, TradeRow


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class PnLSummary:
    """Aggregated PnL statistics."""
    period: str                     # "today", "7d", "30d", "all"
    total_pnl: float = 0.0
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    num_trades: int = 0
    num_wins: int = 0
    num_losses: int = 0
    win_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    largest_win: float = 0.0
    largest_loss: float = 0.0
    profit_factor: float = 0.0     # gross_profit / gross_loss
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    max_drawdown_pct: float = 0.0


@dataclass
class DailyPnL:
    date: str
    pnl: float
    num_trades: int
    cumulative_pnl: float = 0.0


# ---------------------------------------------------------------------------
# PnL Tracker
# ---------------------------------------------------------------------------


class PnLTracker:
    """Calculates and tracks PnL from the data store."""

    def __init__(self, store: DataStore) -> None:
        self._store = store

    # -- recording -----------------------------------------------------------

    def record_trade(self, trade: TradeRow) -> str:
        """Persist a trade and return its id."""
        return self._store.insert_trade(trade)

    def update_position_price(self, position_id: str, current_price: float) -> None:
        """Update the mark-to-market price of an open position."""
        positions = self._store.get_open_positions()
        for pos in positions:
            if pos.id == position_id:
                pos.current_price = current_price
                if pos.side == "YES" or pos.side == "BUY":
                    pos.unrealized_pnl = (current_price - pos.entry_price) * pos.size
                else:
                    pos.unrealized_pnl = (pos.entry_price - current_price) * pos.size
                self._store.upsert_position(pos)
                return

    # -- queries -------------------------------------------------------------

    def get_realized_pnl(self, *, since: str | None = None) -> float:
        return self._store.get_total_pnl(since=since)

    def get_unrealized_pnl(self) -> float:
        positions = self._store.get_open_positions()
        return sum(p.unrealized_pnl for p in positions)

    def get_total_pnl(self, *, since: str | None = None) -> float:
        return self.get_realized_pnl(since=since) + self.get_unrealized_pnl()

    # -- summaries -----------------------------------------------------------

    def get_summary(self, period: str = "all") -> PnLSummary:
        """Compute a PnL summary for a given period.

        Args:
            period: One of "today", "7d", "30d", "all".
        """
        since = self._period_to_since(period)
        trades = self._store.get_trades(limit=100_000, since=since)

        summary = PnLSummary(period=period)
        if not trades:
            return summary

        pnls = [t.pnl for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]

        summary.num_trades = len(trades)
        summary.realized_pnl = sum(pnls)
        summary.unrealized_pnl = self.get_unrealized_pnl()
        summary.total_pnl = summary.realized_pnl + summary.unrealized_pnl
        summary.num_wins = len(wins)
        summary.num_losses = len(losses)
        summary.win_rate = len(wins) / len(trades) if trades else 0.0
        summary.avg_win = sum(wins) / len(wins) if wins else 0.0
        summary.avg_loss = sum(losses) / len(losses) if losses else 0.0
        summary.largest_win = max(wins) if wins else 0.0
        summary.largest_loss = min(losses) if losses else 0.0

        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))
        summary.profit_factor = (
            gross_profit / gross_loss if gross_loss > 0 else float("inf")
        )

        summary.sharpe_ratio = self._calculate_sharpe(pnls)
        summary.max_drawdown, summary.max_drawdown_pct = self._calculate_max_drawdown(pnls)

        return summary

    def get_daily_pnl(self, days: int = 7) -> list[DailyPnL]:
        """Return per-day PnL with running cumulative total."""
        raw = self._store.get_daily_pnl(days=days)
        # raw is newest-first; reverse for chronological order
        raw.reverse()

        result: list[DailyPnL] = []
        cumulative = 0.0
        for row in raw:
            cumulative += row["daily_pnl"]
            result.append(
                DailyPnL(
                    date=row["day"],
                    pnl=row["daily_pnl"],
                    num_trades=row["num_trades"],
                    cumulative_pnl=cumulative,
                )
            )
        return result

    # -- static helpers ------------------------------------------------------

    @staticmethod
    def _period_to_since(period: str) -> str | None:
        now = datetime.now(timezone.utc)
        if period == "today":
            start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        elif period == "7d":
            start = now - timedelta(days=7)
        elif period == "30d":
            start = now - timedelta(days=30)
        elif period == "all":
            return None
        else:
            return None
        return start.isoformat()

    @staticmethod
    def _calculate_sharpe(pnls: list[float], risk_free: float = 0.0) -> float:
        """Annualized Sharpe ratio from a list of per-trade PnLs."""
        if len(pnls) < 2:
            return 0.0
        mean = sum(pnls) / len(pnls)
        variance = sum((p - mean) ** 2 for p in pnls) / (len(pnls) - 1)
        std = math.sqrt(variance)
        if std == 0:
            return 0.0
        # Annualize assuming ~252 trading days
        daily_sharpe = (mean - risk_free) / std
        return daily_sharpe * math.sqrt(252)

    @staticmethod
    def _calculate_max_drawdown(pnls: list[float]) -> tuple[float, float]:
        """Return (max_drawdown_absolute, max_drawdown_pct) from PnL series."""
        if not pnls:
            return 0.0, 0.0

        cumulative = 0.0
        peak = 0.0
        max_dd = 0.0

        for pnl in pnls:
            cumulative += pnl
            if cumulative > peak:
                peak = cumulative
            dd = peak - cumulative
            if dd > max_dd:
                max_dd = dd

        max_dd_pct = max_dd / peak if peak > 0 else 0.0
        return max_dd, max_dd_pct
