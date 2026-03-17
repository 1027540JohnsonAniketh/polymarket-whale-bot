"""Rich terminal dashboard for real-time bot monitoring.

Displays a multi-panel layout with positions, orders, signals, risk metrics,
PnL, and recent trades.  Auto-refreshes every second.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from rich.align import Align
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from src.constants import BotMode

logger = logging.getLogger(__name__)


# ── Data containers passed to the dashboard ────────────────────────────────


@dataclass
class PositionRow:
    market: str
    side: str
    entry_price: float
    current_price: float
    size: float
    unrealized_pnl: float


@dataclass
class OrderRow:
    order_id: str
    market: str
    side: str
    price: float
    size: float
    status: str


@dataclass
class ArbitrageRow:
    market: str
    yes_price: float
    no_price: float
    edge_pct: float


@dataclass
class SignalRow:
    signal_type: str
    ticker: str
    direction: str
    confidence: float
    timestamp: str = ""


@dataclass
class TradeRow:
    timestamp: str
    market: str
    side: str
    price: float
    size: float
    pnl: float


@dataclass
class RiskMetrics:
    vpin: float = 0.0
    var_95: float = 0.0
    drawdown_pct: float = 0.0
    position_utilization: float = 0.0


@dataclass
class PnLSummary:
    today_pnl: float = 0.0
    total_pnl: float = 0.0
    win_rate: float = 0.0
    sharpe: float = 0.0
    total_trades: int = 0


@dataclass
class DashboardState:
    """Mutable state bag that the bot's main loop updates."""

    mode: BotMode = BotMode.DRY_RUN
    uptime_start: float = field(default_factory=time.time)
    connected: bool = False

    positions: list[PositionRow] = field(default_factory=list)
    orders: list[OrderRow] = field(default_factory=list)
    arbitrage_opps: list[ArbitrageRow] = field(default_factory=list)
    signals: list[SignalRow] = field(default_factory=list)
    trades: list[TradeRow] = field(default_factory=list)
    risk: RiskMetrics = field(default_factory=RiskMetrics)
    pnl: PnLSummary = field(default_factory=PnLSummary)


# ── Colour helpers ─────────────────────────────────────────────────────────


def _pnl_color(value: float) -> str:
    if value > 0:
        return "green"
    elif value < 0:
        return "red"
    return "white"


def _confidence_color(value: float) -> str:
    if value >= 0.7:
        return "green"
    elif value >= 0.4:
        return "yellow"
    return "red"


def _format_usd(value: float) -> str:
    sign = "+" if value > 0 else ""
    return f"{sign}${value:,.2f}"


def _format_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _uptime_str(start: float) -> str:
    elapsed = int(time.time() - start)
    h, rem = divmod(elapsed, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# ── Panel builders ─────────────────────────────────────────────────────────


def _build_header(state: DashboardState) -> Panel:
    status_color = "green" if state.connected else "red"
    status_text = "CONNECTED" if state.connected else "DISCONNECTED"
    mode_color = "red bold" if state.mode == BotMode.LIVE else "yellow bold"

    text = Text.assemble(
        ("Polymarket Whale Bot", "bold cyan"),
        "  |  Mode: ",
        (state.mode.value, mode_color),
        "  |  Status: ",
        (status_text, status_color),
        "  |  Uptime: ",
        (_uptime_str(state.uptime_start), "white"),
    )
    return Panel(Align.center(text), style="bold blue", height=3)


def _build_positions_table(positions: list[PositionRow]) -> Panel:
    table = Table(expand=True, box=None, pad_edge=False)
    table.add_column("Market", style="cyan", max_width=30)
    table.add_column("Side", justify="center")
    table.add_column("Entry", justify="right")
    table.add_column("Current", justify="right")
    table.add_column("Size", justify="right")
    table.add_column("uPnL", justify="right")

    for p in positions[:10]:
        color = _pnl_color(p.unrealized_pnl)
        table.add_row(
            p.market[:30],
            p.side,
            f"${p.entry_price:.4f}",
            f"${p.current_price:.4f}",
            f"${p.size:.2f}",
            Text(_format_usd(p.unrealized_pnl), style=color),
        )
    if not positions:
        table.add_row("—", "—", "—", "—", "—", "—")

    return Panel(table, title="[bold]Positions[/bold]", border_style="blue")


def _build_orders_table(orders: list[OrderRow]) -> Panel:
    table = Table(expand=True, box=None, pad_edge=False)
    table.add_column("ID", max_width=10)
    table.add_column("Market", max_width=25)
    table.add_column("Side", justify="center")
    table.add_column("Price", justify="right")
    table.add_column("Size", justify="right")
    table.add_column("Status", justify="center")

    for o in orders[:8]:
        table.add_row(
            o.order_id[:10],
            o.market[:25],
            o.side,
            f"${o.price:.4f}",
            f"${o.size:.2f}",
            o.status,
        )
    if not orders:
        table.add_row("—", "—", "—", "—", "—", "—")

    return Panel(table, title="[bold]Open Orders[/bold]", border_style="blue")


def _build_arbitrage_table(opps: list[ArbitrageRow]) -> Panel:
    table = Table(expand=True, box=None, pad_edge=False)
    table.add_column("Market", style="cyan", max_width=30)
    table.add_column("YES Ask", justify="right")
    table.add_column("NO Ask", justify="right")
    table.add_column("Edge %", justify="right")

    for a in sorted(opps, key=lambda x: x.edge_pct, reverse=True)[:8]:
        edge_color = "green bold" if a.edge_pct >= 3.0 else "green"
        table.add_row(
            a.market[:30],
            f"${a.yes_price:.4f}",
            f"${a.no_price:.4f}",
            Text(f"{a.edge_pct:.2f}%", style=edge_color),
        )
    if not opps:
        table.add_row("—", "—", "—", "—")

    return Panel(table, title="[bold]Arbitrage Opportunities[/bold]", border_style="green")


def _build_signals_table(signals: list[SignalRow]) -> Panel:
    table = Table(expand=True, box=None, pad_edge=False)
    table.add_column("Type", max_width=18)
    table.add_column("Ticker", justify="center")
    table.add_column("Dir", justify="center")
    table.add_column("Conf", justify="right")

    for s in signals[:8]:
        dir_color = "green" if s.direction == "UP" else "red"
        conf_color = _confidence_color(s.confidence)
        table.add_row(
            s.signal_type,
            s.ticker,
            Text(s.direction, style=dir_color),
            Text(f"{s.confidence:.0%}", style=conf_color),
        )
    if not signals:
        table.add_row("—", "—", "—", "—")

    return Panel(table, title="[bold]UW Signals[/bold]", border_style="magenta")


def _build_risk_panel(risk: RiskMetrics) -> Panel:
    vpin_color = "red bold" if risk.vpin > 0.6 else "yellow" if risk.vpin > 0.4 else "green"
    dd_color = "red bold" if risk.drawdown_pct > 0.03 else "yellow" if risk.drawdown_pct > 0.01 else "green"

    text = Text.assemble(
        "VPIN:     ",
        (f"{risk.vpin:.4f}", vpin_color),
        "\n",
        "VaR 95%:  ",
        (_format_usd(risk.var_95), "white"),
        "\n",
        "Drawdown: ",
        (_format_pct(risk.drawdown_pct), dd_color),
        "\n",
        "Pos Util: ",
        (_format_pct(risk.position_utilization), "white"),
    )
    return Panel(text, title="[bold]Risk Metrics[/bold]", border_style="yellow")


def _build_pnl_panel(pnl: PnLSummary) -> Panel:
    today_color = _pnl_color(pnl.today_pnl)
    total_color = _pnl_color(pnl.total_pnl)

    text = Text.assemble(
        "Today:    ",
        (_format_usd(pnl.today_pnl), today_color),
        "\n",
        "Total:    ",
        (_format_usd(pnl.total_pnl), total_color),
        "\n",
        "Win Rate: ",
        (_format_pct(pnl.win_rate), "white"),
        "\n",
        "Sharpe:   ",
        (f"{pnl.sharpe:.2f}", "white"),
        "\n",
        "Trades:   ",
        (str(pnl.total_trades), "white"),
    )
    return Panel(text, title="[bold]PnL[/bold]", border_style="green")


def _build_trades_table(trades: list[TradeRow]) -> Panel:
    table = Table(expand=True, box=None, pad_edge=False)
    table.add_column("Time", max_width=10)
    table.add_column("Market", max_width=22)
    table.add_column("Side", justify="center")
    table.add_column("Price", justify="right")
    table.add_column("Size", justify="right")
    table.add_column("PnL", justify="right")

    for t in trades[:8]:
        color = _pnl_color(t.pnl)
        table.add_row(
            t.timestamp,
            t.market[:22],
            t.side,
            f"${t.price:.4f}",
            f"${t.size:.2f}",
            Text(_format_usd(t.pnl), style=color),
        )
    if not trades:
        table.add_row("—", "—", "—", "—", "—", "—")

    return Panel(table, title="[bold]Recent Trades[/bold]", border_style="cyan")


# ── Layout assembly ────────────────────────────────────────────────────────


def build_layout(state: DashboardState) -> Layout:
    """Build a Rich Layout from the current DashboardState."""
    layout = Layout()

    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="body"),
        Layout(name="footer", size=12),
    )

    layout["header"].update(_build_header(state))

    # Body: left (positions + orders), right (arb + signals)
    layout["body"].split_row(
        Layout(name="left"),
        Layout(name="right"),
    )
    layout["left"].split_column(
        Layout(name="positions"),
        Layout(name="orders"),
    )
    layout["right"].split_column(
        Layout(name="arbitrage"),
        Layout(name="signals"),
    )

    layout["positions"].update(_build_positions_table(state.positions))
    layout["orders"].update(_build_orders_table(state.orders))
    layout["arbitrage"].update(_build_arbitrage_table(state.arbitrage_opps))
    layout["signals"].update(_build_signals_table(state.signals))

    # Footer: risk + pnl + trades
    layout["footer"].split_row(
        Layout(name="risk", ratio=1),
        Layout(name="pnl", ratio=1),
        Layout(name="trades", ratio=2),
    )

    layout["risk"].update(_build_risk_panel(state.risk))
    layout["pnl"].update(_build_pnl_panel(state.pnl))
    layout["trades"].update(_build_trades_table(state.trades))

    return layout


# ── Dashboard runner ───────────────────────────────────────────────────────


class Dashboard:
    """Async Rich Live dashboard that refreshes every *interval* seconds."""

    def __init__(self, state: DashboardState, interval: float = 1.0):
        self.state = state
        self.interval = interval
        self._stop_event: asyncio.Event | None = None
        self._console = Console()

    async def run(self) -> None:
        """Start the live dashboard.  Blocks until stop() is called."""
        self._stop_event = asyncio.Event()

        with Live(
            build_layout(self.state),
            console=self._console,
            refresh_per_second=1,
            screen=True,
        ) as live:
            while not self._stop_event.is_set():
                live.update(build_layout(self.state))
                try:
                    await asyncio.wait_for(
                        self._stop_event.wait(), timeout=self.interval
                    )
                except asyncio.TimeoutError:
                    pass

    def stop(self) -> None:
        """Signal the dashboard to exit."""
        if self._stop_event:
            self._stop_event.set()

    def render_once(self) -> None:
        """Print a single snapshot (useful for the `status` CLI command)."""
        self._console.print(build_layout(self.state))
