"""CLI entry point for the Polymarket + Unusual Whales trading bot.

Usage:
    python -m src.main run --dry-run
    python -m src.main status
    python -m src.main scan
    python -m src.main signals
    python -m src.main config
    python -m src.main pnl --days 7
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
import time
from typing import Any

import click

from src.config import Config, load_config, validate_config
from src.constants import BotMode, StrategyType
from src.dashboard.terminal import (
    ArbitrageRow,
    Dashboard,
    DashboardState,
    PnLSummary as DashPnL,
    PositionRow,
    RiskMetrics,
    SignalRow,
    TradeRow,
)
from src.data.pnl import PnLTracker
from src.data.store import DataStore, SignalRow as StoreSignalRow
from src.execution.executor import ExecutionEngine, Order, Fill
from src.risk.manager import RiskManager
from src.strategy.arbitrage import ArbitrageDetector
from src.whales.client import UnusualWhalesClient
from src.whales.flow_analyzer import FlowAnalyzer
from src.whales.signals import SignalGenerator

logger = logging.getLogger("whale_bot")


# ── Helpers ────────────────────────────────────────────────────────────────


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


class BotContext:
    """Holds all initialised bot components."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.mode = BotMode.DRY_RUN if cfg.bot.dry_run else BotMode.LIVE

        # Data layer
        self.store = DataStore(cfg.bot.db_path)
        self.pnl_tracker = PnLTracker(self.store)

        # Risk
        self.risk_manager = RiskManager(cfg)

        # Execution
        self.executor = ExecutionEngine(
            dry_run=cfg.bot.dry_run,
            price_improvement=cfg.execution.price_improvement,
            order_timeout=cfg.execution.order_timeout_seconds,
            max_retries=cfg.execution.max_retries,
        )

        # Unusual Whales
        self.uw_client: UnusualWhalesClient | None = None
        self.signal_gen: SignalGenerator | None = None
        self.flow_analyzer: FlowAnalyzer | None = None
        if cfg.whales.api_key:
            self.uw_client = UnusualWhalesClient(
                api_key=cfg.whales.api_key,
                base_url=cfg.whales.base_url,
                cache_ttl=cfg.whales.cache_ttl_seconds,
            )
            self.signal_gen = SignalGenerator(
                min_confidence=cfg.strategy.signal_confidence_threshold,
                tickers=cfg.whales.crypto_tickers,
            )
            self.flow_analyzer = FlowAnalyzer(
                client=self.uw_client,
                signal_generator=self.signal_gen,
                tickers=cfg.whales.crypto_tickers,
            )

        # Strategy
        self.arb_detector = ArbitrageDetector(cfg)

        # Dashboard state
        self.dash_state = DashboardState(
            mode=self.mode,
            uptime_start=time.time(),
        )

    async def close(self) -> None:
        if self.uw_client:
            await self.uw_client.close()
        self.store.close()


# ── Main run loop ──────────────────────────────────────────────────────────


async def _run_bot(ctx: BotContext) -> None:
    """Core async loop: scan → signal → risk check → execute."""
    cfg = ctx.cfg
    ctx.dash_state.connected = True
    logger.info("Bot started in %s mode", ctx.mode.value)

    # Initialise equity
    ctx.risk_manager.update_equity(cfg.strategy.max_position_size_usd * cfg.risk.max_open_positions)

    dashboard = Dashboard(ctx.dash_state, interval=cfg.dashboard.refresh_interval_seconds)
    dash_task = asyncio.create_task(dashboard.run())

    stop = asyncio.Event()

    def _handle_signal() -> None:
        logger.info("Shutdown signal received")
        stop.set()
        dashboard.stop()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, _handle_signal)

    try:
        while not stop.is_set():
            try:
                await _tick(ctx)
            except Exception:
                logger.exception("Error in strategy tick")

            try:
                await asyncio.wait_for(stop.wait(), timeout=cfg.strategy.scan_interval_seconds)
            except asyncio.TimeoutError:
                pass
    finally:
        logger.info("Shutting down…")
        cancelled = await ctx.executor.cancel_all()
        logger.info("Cancelled %d open orders", cancelled)
        ctx.dash_state.connected = False
        dashboard.stop()
        await dash_task
        await ctx.close()
        logger.info("Clean shutdown complete")


async def _tick(ctx: BotContext) -> None:
    """Single strategy tick: gather signals, scan arb, check risk, execute."""
    # 1. Gather UW signals (best-effort)
    if ctx.flow_analyzer:
        try:
            analysis = await ctx.flow_analyzer.analyze()
            for sig in analysis.signals:
                row = SignalRow(
                    signal_type=sig.signal_type.value,
                    ticker=sig.ticker,
                    direction=sig.direction.value,
                    confidence=sig.confidence,
                )
                ctx.dash_state.signals = [row] + ctx.dash_state.signals[:19]
                import json as _json
                ctx.store.insert_signal(StoreSignalRow(
                    signal_type=sig.signal_type.value,
                    ticker=sig.ticker,
                    direction=sig.direction.value,
                    confidence=sig.confidence,
                    metadata_json=_json.dumps(sig.metadata) if sig.metadata else "{}",
                ))
        except Exception:
            logger.warning("Failed to fetch UW signals", exc_info=True)

    # 2. Scan for arbitrage opportunities
    # In a real deployment this would use the WebSocket-fed orderbook.
    # Here we demonstrate the structure.
    arb_opps = ctx.arb_detector.scan_orderbooks({})
    ctx.dash_state.arbitrage_opps = [
        ArbitrageRow(
            market=opp.market_id[:30],
            yes_price=opp.yes_price,
            no_price=opp.no_price,
            edge_pct=opp.edge * 100,
        )
        for opp in arb_opps[:10]
    ]

    # 3. Execute top opportunities that pass risk checks
    for opp in arb_opps[:3]:
        size_usd = opp.recommended_size_usd
        check = ctx.risk_manager.check_trade(opp.market_id, size_usd)
        if not check:
            logger.debug("Risk blocked: %s — %s", opp.market_id, check.reason)
            continue

        # Place buy-YES and buy-NO orders
        from src.constants import Side

        yes_order = await ctx.executor.place_order(
            market_id=opp.market_id,
            token_id=opp.yes_token_id,
            side=Side.BUY,
            price=opp.yes_price,
            size=size_usd / 2,
        )
        no_order = await ctx.executor.place_order(
            market_id=opp.market_id,
            token_id=opp.no_token_id,
            side=Side.BUY,
            price=opp.no_price,
            size=size_usd / 2,
        )

        # Record fills
        for order in (yes_order, no_order):
            if order.status.value == "FILLED":
                ctx.risk_manager.record_fill("BUY", order.filled_size * order.filled_price)

    # 4. Update dashboard risk and PnL
    ctx.dash_state.risk = RiskMetrics(
        vpin=ctx.risk_manager.vpin,
        var_95=ctx.risk_manager.var_95(),
        drawdown_pct=ctx.risk_manager.drawdown_pct,
        position_utilization=ctx.risk_manager.position_utilization,
    )
    try:
        summary = ctx.pnl_tracker.get_summary("today")
        ctx.dash_state.pnl = DashPnL(
            today_pnl=summary.total_pnl,
            total_pnl=ctx.pnl_tracker.get_total_pnl(),
            win_rate=summary.win_rate,
            sharpe=summary.sharpe_ratio,
            total_trades=summary.num_trades,
        )
    except Exception:
        pass  # PnL display is non-critical


# ── CLI ────────────────────────────────────────────────────────────────────


@click.group()
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=False),
    help="Path to YAML config file.",
)
@click.option(
    "--profile",
    default="default",
    help="Config profile name (default, paper).",
)
@click.pass_context
def cli(ctx: click.Context, config_path: str | None, profile: str) -> None:
    """Polymarket + Unusual Whales Trading Bot.

    Combines prediction-market arbitrage with institutional-grade risk
    management and Unusual Whales market intelligence signals.
    """
    ctx.ensure_object(dict)
    ctx.obj["config_path"] = config_path
    ctx.obj["profile"] = profile


@cli.command()
@click.option("--dry-run", "dry_run", is_flag=True, default=True, help="Run in simulation mode (default).")
@click.option("--live", "live", is_flag=True, default=False, help="Run in live trading mode.")
@click.option(
    "--strategy",
    type=click.Choice(["arbitrage", "spread-capture", "signal-trader", "all"], case_sensitive=False),
    default="all",
    help="Strategy to run.",
)
@click.pass_context
def run(ctx: click.Context, dry_run: bool, live: bool, strategy: str) -> None:
    """Start the trading bot.

    By default runs in dry-run mode with simulated order execution.
    Use --live to enable real trading (requires API credentials).
    """
    cfg = load_config(ctx.obj["config_path"], ctx.obj["profile"])
    if live:
        cfg.bot.dry_run = False
    else:
        cfg.bot.dry_run = True

    _setup_logging(cfg.bot.log_level)

    # Validate config
    issues = validate_config(cfg)
    if issues:
        for issue in issues:
            click.echo(click.style(f"  WARNING: {issue}", fg="yellow"), err=True)
        if not cfg.bot.dry_run:
            click.echo(click.style("Aborting: fix config issues for live mode.", fg="red"), err=True)
            raise SystemExit(1)

    mode_label = "DRY-RUN" if cfg.bot.dry_run else "LIVE"
    click.echo(f"Starting bot in {click.style(mode_label, bold=True)} mode (strategy={strategy})")

    bot_ctx = BotContext(cfg)
    asyncio.run(_run_bot(bot_ctx))


@cli.command()
@click.pass_context
def status(ctx: click.Context) -> None:
    """Show current positions and PnL."""
    cfg = load_config(ctx.obj["config_path"], ctx.obj["profile"])
    store = DataStore(cfg.bot.db_path)
    store.initialize()

    positions = store.get_all_positions()
    dash_state = DashboardState(mode=BotMode.DRY_RUN if cfg.bot.dry_run else BotMode.LIVE)
    dash_state.positions = [
        PositionRow(
            market=p.market_id[:30],
            side=p.side,
            entry_price=p.entry_price,
            current_price=p.current_price,
            size=p.size,
            unrealized_pnl=p.unrealized_pnl,
        )
        for p in positions
    ]

    dashboard = Dashboard(dash_state)
    dashboard.render_once()
    store.close()


@cli.command()
@click.pass_context
def scan(ctx: click.Context) -> None:
    """Show available arbitrage opportunities.

    Connects to the Polymarket WebSocket, scans all active markets,
    and displays any YES+NO < $1.00 arbitrage edges.
    """
    cfg = load_config(ctx.obj["config_path"], ctx.obj["profile"])
    click.echo("Scanning for arbitrage opportunities…")
    click.echo("(In production, this connects to the Polymarket WebSocket feed.)")

    detector = ArbitrageDetector(cfg)
    opps = detector.scan_orderbooks({})

    if not opps:
        click.echo("No arbitrage opportunities found.")
        return

    for opp in opps[:20]:
        click.echo(
            f"  {opp.market_id[:40]}  YES={opp.yes_price:.4f}  "
            f"NO={opp.no_price:.4f}  edge={opp.edge * 100:.2f}%"
        )


@cli.command()
@click.pass_context
def signals(ctx: click.Context) -> None:
    """Show current Unusual Whales market signals.

    Fetches options flow, dark pool, congressional, and insider data
    for crypto-correlated tickers and displays actionable signals.
    """
    cfg = load_config(ctx.obj["config_path"], ctx.obj["profile"])

    if not cfg.whales.api_key:
        click.echo(click.style("UW_API_KEY not set — cannot fetch signals.", fg="red"))
        raise SystemExit(1)

    async def _fetch() -> None:
        uw = UnusualWhalesClient(
            api_key=cfg.whales.api_key,
            base_url=cfg.whales.base_url,
            cache_ttl=cfg.whales.cache_ttl_seconds,
        )
        sig_gen = SignalGenerator(
            min_confidence=cfg.strategy.signal_confidence_threshold,
            tickers=cfg.whales.crypto_tickers,
        )
        analyzer = FlowAnalyzer(uw, sig_gen, cfg.whales.crypto_tickers)
        try:
            analysis = await analyzer.analyze()
            click.echo(
                f"\nDirection: {click.style(analysis.direction.value, bold=True)}  "
                f"Confidence: {analysis.confidence:.0%}  "
                f"Confluence: {analysis.confluence_count} sources"
            )
            click.echo()
            if analysis.signals:
                for sig in analysis.signals:
                    color = "green" if sig.direction.value == "UP" else "red"
                    click.echo(
                        f"  {sig.signal_type.value:20s}  {sig.ticker:6s}  "
                        f"{click.style(sig.direction.value, fg=color):>4s}  "
                        f"conf={sig.confidence:.0%}"
                    )
            else:
                click.echo("  No signals above confidence threshold.")
        finally:
            await uw.close()

    asyncio.run(_fetch())


@cli.command("config")
@click.pass_context
def show_config(ctx: click.Context) -> None:
    """Validate and display the current configuration."""
    cfg = load_config(ctx.obj["config_path"], ctx.obj["profile"])

    issues = validate_config(cfg)
    if issues:
        click.echo(click.style("Configuration issues:", fg="yellow"))
        for issue in issues:
            click.echo(f"  - {issue}")
    else:
        click.echo(click.style("Configuration valid.", fg="green"))

    click.echo()
    click.echo(f"Mode:            {'DRY-RUN' if cfg.bot.dry_run else 'LIVE'}")
    click.echo(f"Log level:       {cfg.bot.log_level}")
    click.echo(f"Polymarket host: {cfg.polymarket.host}")
    click.echo(f"UW base URL:     {cfg.whales.base_url}")
    click.echo(f"UW API key:      {'***' + cfg.whales.api_key[-4:] if len(cfg.whales.api_key) > 4 else '(not set)'}")
    click.echo(f"Min edge:        {cfg.strategy.min_edge * 100:.1f}%")
    click.echo(f"Max position:    ${cfg.strategy.max_position_size_usd:,.0f}")
    click.echo(f"Max drawdown:    {cfg.risk.max_drawdown_pct * 100:.1f}%")
    click.echo(f"Kelly fraction:  {cfg.risk.kelly_fraction}")
    click.echo(f"VPIN threshold:  {cfg.risk.vpin_threshold}")
    click.echo(f"Max positions:   {cfg.risk.max_open_positions}")


@cli.command()
@click.option("--days", default=7, help="Number of days of PnL history to show.")
@click.pass_context
def pnl(ctx: click.Context, days: int) -> None:
    """Show historical PnL and performance metrics."""
    cfg = load_config(ctx.obj["config_path"], ctx.obj["profile"])
    store = DataStore(cfg.bot.db_path)
    store.initialize()

    from datetime import datetime, timedelta, timezone
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    trades = store.get_trades(since=since, limit=10000)
    store.close()

    if not trades:
        click.echo(f"No trades in the last {days} days.")
        return

    total_pnl = sum(t.pnl for t in trades)
    wins = sum(1 for t in trades if t.pnl > 0)
    losses = sum(1 for t in trades if t.pnl < 0)
    win_rate = wins / len(trades) if trades else 0

    color = "green" if total_pnl >= 0 else "red"
    click.echo(f"\nPnL over last {days} days:")
    click.echo(f"  Total PnL:   {click.style(f'${total_pnl:+,.2f}', fg=color)}")
    click.echo(f"  Trades:      {len(trades)}")
    click.echo(f"  Win rate:    {win_rate:.0%}")
    click.echo(f"  Wins:        {wins}")
    click.echo(f"  Losses:      {losses}")

    if wins > 0:
        avg_win = sum(t.pnl for t in trades if t.pnl > 0) / wins
        click.echo(f"  Avg win:     ${avg_win:+,.2f}")
    if losses > 0:
        avg_loss = sum(t.pnl for t in trades if t.pnl < 0) / losses
        click.echo(f"  Avg loss:    ${avg_loss:+,.2f}")


@cli.command()
@click.option("--host", default="127.0.0.1", help="Bind address.")
@click.option("--port", default=lambda: int(os.environ.get("PORT", "8080")), type=int, help="Port to listen on.")
@click.pass_context
def dashboard(ctx: click.Context, host: str, port: int) -> None:
    """Launch the web dashboard.

    Starts a FastAPI server that serves a trading dashboard UI.
    Reads from the same SQLite database the bot writes to.
    """
    cfg = load_config(ctx.obj["config_path"], ctx.obj["profile"])

    try:
        import uvicorn

        from src.dashboard.web import create_app
    except ImportError:
        click.echo(
            click.style(
                "Missing dependencies: pip install fastapi uvicorn jinja2", fg="red"
            )
        )
        raise SystemExit(1)

    click.echo(f"Starting dashboard at http://{host}:{port}")
    app = create_app(cfg)
    uvicorn.run(app, host=host, port=port, log_level=cfg.bot.log_level.lower())


def main() -> None:
    """Entry point for python -m src.main."""
    cli()


if __name__ == "__main__":
    main()
