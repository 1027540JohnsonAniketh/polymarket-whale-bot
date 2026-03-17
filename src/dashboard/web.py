"""FastAPI web dashboard for the Polymarket Whale Bot.

Serves a single-page trading dashboard that reads from the same SQLite
database the bot writes to.  Runs independently of the trading bot process.

Usage::

    python -m src.main dashboard --port 8080
"""

from __future__ import annotations

import dataclasses
import logging
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from src.config import Config, load_config
from src.data.pnl import PnLTracker
from src.data.store import DataStore

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_TEMPLATES_DIR = _HERE / "templates"
_STATIC_DIR = _HERE / "static"


def create_app(cfg: Config | None = None) -> FastAPI:
    """Create and configure the FastAPI dashboard application."""
    if cfg is None:
        cfg = load_config()

    store = DataStore(cfg.bot.db_path)
    store.initialize()
    # Re-open with check_same_thread=False for FastAPI's threadpool
    store._conn = sqlite3.connect(cfg.bot.db_path, check_same_thread=False)
    store._conn.row_factory = sqlite3.Row
    pnl_tracker = PnLTracker(store)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        store.close()

    app = FastAPI(title="Whale Bot Dashboard", docs_url="/api/docs", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))
    app.state.store = store
    app.state.pnl_tracker = pnl_tracker
    app.state.config = cfg
    app.state.templates = templates

    _register_routes(app)
    return app


def _register_routes(app: FastAPI) -> None:
    templates: Jinja2Templates = app.state.templates

    # -- HTML ----------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        cfg: Config = app.state.config
        mode = "DRY-RUN" if cfg.bot.dry_run else "LIVE"
        return templates.TemplateResponse("base.html", {"request": request, "mode": mode})

    # -- API: Positions ------------------------------------------------------

    @app.get("/api/positions")
    def api_positions() -> dict[str, Any]:
        store: DataStore = app.state.store
        positions = store.get_open_positions()
        return {"positions": [dataclasses.asdict(p) for p in positions]}

    # -- API: Trades ---------------------------------------------------------

    @app.get("/api/trades")
    def api_trades(
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        strategy: str | None = Query(default=None),
        since: str | None = Query(default=None),
    ) -> dict[str, Any]:
        store: DataStore = app.state.store
        trades = store.get_trades(limit=limit, strategy=strategy or None, since=since)
        total = store.get_trade_count(since=since)
        return {
            "trades": [dataclasses.asdict(t) for t in trades],
            "total": total,
        }

    # -- API: Signals --------------------------------------------------------

    @app.get("/api/signals")
    def api_signals(
        limit: int = Query(default=50, ge=1, le=200),
        signal_type: str | None = Query(default=None),
    ) -> dict[str, Any]:
        store: DataStore = app.state.store
        signals = store.get_signals(limit=limit, signal_type=signal_type or None)
        return {"signals": [dataclasses.asdict(s) for s in signals]}

    # -- API: PnL ------------------------------------------------------------

    @app.get("/api/pnl/summary")
    def api_pnl_summary() -> dict[str, Any]:
        tracker: PnLTracker = app.state.pnl_tracker
        result = {}
        for period in ("today", "7d", "30d", "all"):
            summary = tracker.get_summary(period)
            result[period] = dataclasses.asdict(summary)
        return result

    @app.get("/api/pnl/daily")
    def api_pnl_daily(
        days: int = Query(default=30, ge=1, le=365),
    ) -> dict[str, Any]:
        tracker: PnLTracker = app.state.pnl_tracker
        daily = tracker.get_daily_pnl(days=days)
        return {"daily": [dataclasses.asdict(d) for d in daily]}

    # -- API: Risk -----------------------------------------------------------

    @app.get("/api/risk")
    def api_risk() -> dict[str, Any]:
        store: DataStore = app.state.store
        tracker: PnLTracker = app.state.pnl_tracker
        cfg: Config = app.state.config
        summary = tracker.get_summary("today")
        positions = store.get_open_positions()
        total_exposure = sum(p.size * p.current_price for p in positions)

        return {
            "total_exposure": round(total_exposure, 2),
            "open_positions": len(positions),
            "max_open_positions": cfg.risk.max_open_positions,
            "position_utilization": round(
                len(positions) / cfg.risk.max_open_positions, 4
            ) if cfg.risk.max_open_positions > 0 else 0.0,
            "max_drawdown_pct": cfg.risk.max_drawdown_pct,
            "current_drawdown_pct": round(summary.max_drawdown_pct, 4),
            "max_total_exposure_usd": cfg.risk.max_total_exposure_usd,
            "vpin_threshold": cfg.risk.vpin_threshold,
            "kelly_fraction": cfg.risk.kelly_fraction,
            "var_confidence": cfg.risk.var_confidence,
        }

    # -- API: Orderbook snapshots --------------------------------------------

    @app.get("/api/orderbook/latest")
    def api_orderbook_latest(
        limit: int = Query(default=20, ge=1, le=100),
    ) -> dict[str, Any]:
        store: DataStore = app.state.store
        rows = store.conn.execute(
            """SELECT os.* FROM orderbook_snapshots os
               INNER JOIN (
                   SELECT market_id, MAX(timestamp) as max_ts
                   FROM orderbook_snapshots
                   GROUP BY market_id
               ) latest ON os.market_id = latest.market_id
                   AND os.timestamp = latest.max_ts
               ORDER BY os.spread ASC
               LIMIT ?""",
            (limit,),
        ).fetchall()
        return {"snapshots": [dict(r) for r in rows]}

    # -- API: Config (secrets masked) ----------------------------------------

    @app.get("/api/config")
    def api_config() -> dict[str, Any]:
        cfg: Config = app.state.config
        return {
            "bot": dataclasses.asdict(cfg.bot),
            "strategy": dataclasses.asdict(cfg.strategy),
            "risk": dataclasses.asdict(cfg.risk),
            "execution": dataclasses.asdict(cfg.execution),
            "dashboard": dataclasses.asdict(cfg.dashboard),
            "polymarket": {
                "host": cfg.polymarket.host,
                "chain_id": cfg.polymarket.chain_id,
                "ws_url": cfg.polymarket.ws_url,
                "signature_type": cfg.polymarket.signature_type,
                "rate_limit_per_second": cfg.polymarket.rate_limit_per_second,
                "private_key": "***" if cfg.polymarket.private_key else "(not set)",
                "api_key": "***" if cfg.polymarket.api_key else "(not set)",
            },
            "whales": {
                "base_url": cfg.whales.base_url,
                "rate_limit_per_minute": cfg.whales.rate_limit_per_minute,
                "cache_ttl_seconds": cfg.whales.cache_ttl_seconds,
                "crypto_tickers": cfg.whales.crypto_tickers,
                "api_key": (
                    "***" + cfg.whales.api_key[-4:]
                    if len(cfg.whales.api_key) > 4
                    else "(not set)"
                ),
            },
        }

    # -- API: Health ---------------------------------------------------------

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        store: DataStore = app.state.store
        db_path = Path(store._db_path)
        return {
            "status": "ok",
            "db_path": str(db_path),
            "db_size_bytes": db_path.stat().st_size if db_path.exists() else 0,
            "trade_count": store.get_trade_count(),
        }
