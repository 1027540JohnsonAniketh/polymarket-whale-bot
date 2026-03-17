"""Structured logging with Rich console formatting and file output.

Provides:
- Rich-formatted console output (color, tables, panels)
- Rotating file handler for persistent logs
- Trade-specific log handler for audit trail
- Structured JSON log entries for machine parsing
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.logging import RichHandler
from rich.theme import Theme

# ---------------------------------------------------------------------------
# Custom theme for the trading bot
# ---------------------------------------------------------------------------

BOT_THEME = Theme(
    {
        "profit": "bold green",
        "loss": "bold red",
        "warn": "bold yellow",
        "info": "bold cyan",
        "signal": "bold magenta",
        "trade": "bold white on blue",
    }
)

console = Console(theme=BOT_THEME)

# ---------------------------------------------------------------------------
# JSON formatter for file logs
# ---------------------------------------------------------------------------


class JSONFormatter(logging.Formatter):
    """Emit each log record as a single JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info and record.exc_info[1]:
            entry["exception"] = self.formatException(record.exc_info)
        # Merge extra structured fields
        for key in ("trade_id", "market_id", "strategy", "side", "price", "size", "pnl"):
            val = getattr(record, key, None)
            if val is not None:
                entry[key] = val
        return json.dumps(entry)


# ---------------------------------------------------------------------------
# Trade logger adapter
# ---------------------------------------------------------------------------


class TradeLogger:
    """Convenience wrapper that logs trade events with structured context.

    Usage::

        tlog = TradeLogger(logger)
        tlog.trade_placed(market_id="abc", side="BUY", price=0.45, size=100)
        tlog.trade_filled(market_id="abc", pnl=2.50)
    """

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    def trade_placed(self, **kwargs: Any) -> None:
        self._logger.info(
            "Order placed: %(side)s %(size)s @ %(price)s on %(market_id)s",
            kwargs,
            extra=kwargs,
        )

    def trade_filled(self, **kwargs: Any) -> None:
        self._logger.info(
            "Order filled: %(market_id)s PnL=%(pnl)s",
            kwargs,
            extra=kwargs,
        )

    def trade_cancelled(self, **kwargs: Any) -> None:
        self._logger.warning(
            "Order cancelled: %(market_id)s reason=%(reason)s",
            {**kwargs, "reason": kwargs.get("reason", "unknown")},
            extra=kwargs,
        )

    def signal_detected(self, **kwargs: Any) -> None:
        self._logger.info(
            "Signal: %(signal_type)s %(ticker)s direction=%(direction)s confidence=%(confidence).2f",
            kwargs,
            extra=kwargs,
        )

    def risk_alert(self, message: str, **kwargs: Any) -> None:
        self._logger.warning("RISK: %s", message, extra=kwargs)

    def arbitrage_found(self, **kwargs: Any) -> None:
        self._logger.info(
            "Arbitrage: %(market_id)s edge=%(edge).4f yes=%(yes_price).2f no=%(no_price).2f",
            kwargs,
            extra=kwargs,
        )


# ---------------------------------------------------------------------------
# Setup function
# ---------------------------------------------------------------------------


def setup_logging(
    level: str = "INFO",
    log_dir: str = "./data/logs",
    *,
    enable_file: bool = True,
    enable_trade_log: bool = True,
) -> logging.Logger:
    """Configure the root ``whale_bot`` logger.

    Args:
        level: Log level string (DEBUG, INFO, WARNING, ERROR).
        log_dir: Directory for log files.
        enable_file: Write a rotating ``bot.log`` file.
        enable_trade_log: Write a separate ``trades.log`` with JSON entries.

    Returns:
        The configured ``whale_bot`` logger.
    """
    log_level = getattr(logging, level.upper(), logging.INFO)

    logger = logging.getLogger("whale_bot")
    logger.setLevel(log_level)
    logger.handlers.clear()

    # 1. Rich console handler
    rich_handler = RichHandler(
        console=console,
        rich_tracebacks=True,
        tracebacks_show_locals=False,
        show_time=True,
        show_path=False,
    )
    rich_handler.setLevel(log_level)
    logger.addHandler(rich_handler)

    if enable_file or enable_trade_log:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)

    # 2. Rotating file handler (all logs)
    if enable_file:
        file_handler = RotatingFileHandler(
            log_path / "bot.log",
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=5,
        )
        file_handler.setLevel(log_level)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        logger.addHandler(file_handler)

    # 3. Trade-specific JSON log
    if enable_trade_log:
        trade_handler = RotatingFileHandler(
            log_path / "trades.log",
            maxBytes=10 * 1024 * 1024,
            backupCount=10,
        )
        trade_handler.setLevel(logging.INFO)
        trade_handler.setFormatter(JSONFormatter())
        # Only write records that have a trade_id or signal_type extra
        trade_handler.addFilter(_TradeFilter())
        logger.addHandler(trade_handler)

    return logger


class _TradeFilter(logging.Filter):
    """Only pass records with trade/signal context to the trades.log handler."""

    def filter(self, record: logging.LogRecord) -> bool:
        return hasattr(record, "trade_id") or hasattr(record, "signal_type")


def get_logger(name: str = "whale_bot") -> logging.Logger:
    """Return a child logger under the ``whale_bot`` hierarchy."""
    return logging.getLogger(name)


def get_trade_logger(name: str = "whale_bot.trades") -> TradeLogger:
    """Return a :class:`TradeLogger` for structured trade event logging."""
    return TradeLogger(logging.getLogger(name))
