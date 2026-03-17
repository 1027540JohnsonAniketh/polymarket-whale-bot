"""SQLite data store for trades, positions, signals, and orderbook snapshots.

Uses aiosqlite for async operations and provides a synchronous fallback.
All timestamps are stored as ISO-8601 UTC strings.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Row dataclasses
# ---------------------------------------------------------------------------


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return uuid.uuid4().hex[:16]


@dataclass
class TradeRow:
    id: str = field(default_factory=_new_id)
    timestamp: str = field(default_factory=_utcnow)
    market_id: str = ""
    side: str = ""          # BUY / SELL
    price: float = 0.0
    size: float = 0.0
    pnl: float = 0.0
    strategy: str = ""
    is_simulated: bool = True
    metadata_json: str = "{}"


@dataclass
class PositionRow:
    id: str = field(default_factory=_new_id)
    market_id: str = ""
    token_id: str = ""
    side: str = ""          # YES / NO
    entry_price: float = 0.0
    size: float = 0.0
    current_price: float = 0.0
    unrealized_pnl: float = 0.0
    opened_at: str = field(default_factory=_utcnow)
    closed_at: str | None = None


@dataclass
class SignalRow:
    id: str = field(default_factory=_new_id)
    timestamp: str = field(default_factory=_utcnow)
    signal_type: str = ""
    market_id: str = ""
    ticker: str = ""
    direction: str = ""     # UP / DOWN / NEUTRAL
    confidence: float = 0.0
    value: float = 0.0
    metadata_json: str = "{}"


@dataclass
class OrderbookSnapshotRow:
    id: str = field(default_factory=_new_id)
    timestamp: str = field(default_factory=_utcnow)
    market_id: str = ""
    token_id: str = ""
    best_bid: float = 0.0
    best_ask: float = 0.0
    spread: float = 0.0
    bid_depth: float = 0.0
    ask_depth: float = 0.0


# ---------------------------------------------------------------------------
# Schema DDL
# ---------------------------------------------------------------------------

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS trades (
    id              TEXT PRIMARY KEY,
    timestamp       TEXT NOT NULL,
    market_id       TEXT NOT NULL,
    side            TEXT NOT NULL,
    price           REAL NOT NULL,
    size            REAL NOT NULL,
    pnl             REAL NOT NULL DEFAULT 0,
    strategy        TEXT NOT NULL DEFAULT '',
    is_simulated    INTEGER NOT NULL DEFAULT 1,
    metadata_json   TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS positions (
    id              TEXT PRIMARY KEY,
    market_id       TEXT NOT NULL,
    token_id        TEXT NOT NULL DEFAULT '',
    side            TEXT NOT NULL,
    entry_price     REAL NOT NULL,
    size            REAL NOT NULL,
    current_price   REAL NOT NULL DEFAULT 0,
    unrealized_pnl  REAL NOT NULL DEFAULT 0,
    opened_at       TEXT NOT NULL,
    closed_at       TEXT
);

CREATE TABLE IF NOT EXISTS signals (
    id              TEXT PRIMARY KEY,
    timestamp       TEXT NOT NULL,
    signal_type     TEXT NOT NULL,
    market_id       TEXT NOT NULL DEFAULT '',
    ticker          TEXT NOT NULL DEFAULT '',
    direction       TEXT NOT NULL DEFAULT '',
    confidence      REAL NOT NULL DEFAULT 0,
    value           REAL NOT NULL DEFAULT 0,
    metadata_json   TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS orderbook_snapshots (
    id              TEXT PRIMARY KEY,
    timestamp       TEXT NOT NULL,
    market_id       TEXT NOT NULL,
    token_id        TEXT NOT NULL DEFAULT '',
    best_bid        REAL NOT NULL,
    best_ask        REAL NOT NULL,
    spread          REAL NOT NULL DEFAULT 0,
    bid_depth       REAL NOT NULL DEFAULT 0,
    ask_depth       REAL NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_trades_timestamp ON trades(timestamp);
CREATE INDEX IF NOT EXISTS idx_trades_market ON trades(market_id);
CREATE INDEX IF NOT EXISTS idx_trades_strategy ON trades(strategy);
CREATE INDEX IF NOT EXISTS idx_positions_market ON positions(market_id);
CREATE INDEX IF NOT EXISTS idx_positions_closed ON positions(closed_at);
CREATE INDEX IF NOT EXISTS idx_signals_timestamp ON signals(timestamp);
CREATE INDEX IF NOT EXISTS idx_signals_type ON signals(signal_type);
CREATE INDEX IF NOT EXISTS idx_orderbook_timestamp ON orderbook_snapshots(timestamp);
CREATE INDEX IF NOT EXISTS idx_orderbook_market ON orderbook_snapshots(market_id);
"""


# ---------------------------------------------------------------------------
# DataStore (synchronous SQLite)
# ---------------------------------------------------------------------------


class DataStore:
    """Synchronous SQLite store for bot persistence.

    Usage::

        store = DataStore("./data/whale_bot.db")
        store.initialize()
        store.insert_trade(TradeRow(market_id="abc", side="BUY", price=0.45, size=100))
        trades = store.get_trades(limit=10)
        store.close()
    """

    def __init__(self, db_path: str = "./data/whale_bot.db") -> None:
        self._db_path = db_path
        self._conn: sqlite3.Connection | None = None

    # -- lifecycle -----------------------------------------------------------

    def initialize(self) -> None:
        """Create the database and tables."""
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("DataStore not initialized – call .initialize() first")
        return self._conn

    # -- trades --------------------------------------------------------------

    def insert_trade(self, trade: TradeRow) -> str:
        self.conn.execute(
            """INSERT INTO trades
               (id, timestamp, market_id, side, price, size, pnl, strategy, is_simulated, metadata_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                trade.id, trade.timestamp, trade.market_id, trade.side,
                trade.price, trade.size, trade.pnl, trade.strategy,
                int(trade.is_simulated), trade.metadata_json,
            ),
        )
        self.conn.commit()
        return trade.id

    def get_trades(
        self,
        *,
        limit: int = 100,
        strategy: str | None = None,
        market_id: str | None = None,
        since: str | None = None,
    ) -> list[TradeRow]:
        query = "SELECT * FROM trades WHERE 1=1"
        params: list[Any] = []
        if strategy:
            query += " AND strategy = ?"
            params.append(strategy)
        if market_id:
            query += " AND market_id = ?"
            params.append(market_id)
        if since:
            query += " AND timestamp >= ?"
            params.append(since)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        rows = self.conn.execute(query, params).fetchall()
        return [
            TradeRow(
                id=r["id"], timestamp=r["timestamp"], market_id=r["market_id"],
                side=r["side"], price=r["price"], size=r["size"], pnl=r["pnl"],
                strategy=r["strategy"], is_simulated=bool(r["is_simulated"]),
                metadata_json=r["metadata_json"],
            )
            for r in rows
        ]

    # -- positions -----------------------------------------------------------

    def upsert_position(self, pos: PositionRow) -> str:
        self.conn.execute(
            """INSERT OR REPLACE INTO positions
               (id, market_id, token_id, side, entry_price, size, current_price,
                unrealized_pnl, opened_at, closed_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                pos.id, pos.market_id, pos.token_id, pos.side, pos.entry_price,
                pos.size, pos.current_price, pos.unrealized_pnl,
                pos.opened_at, pos.closed_at,
            ),
        )
        self.conn.commit()
        return pos.id

    def get_open_positions(self) -> list[PositionRow]:
        rows = self.conn.execute(
            "SELECT * FROM positions WHERE closed_at IS NULL ORDER BY opened_at DESC"
        ).fetchall()
        return [self._row_to_position(r) for r in rows]

    def get_all_positions(self, *, limit: int = 100) -> list[PositionRow]:
        rows = self.conn.execute(
            "SELECT * FROM positions ORDER BY opened_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [self._row_to_position(r) for r in rows]

    def close_position(self, position_id: str) -> None:
        self.conn.execute(
            "UPDATE positions SET closed_at = ? WHERE id = ?",
            (_utcnow(), position_id),
        )
        self.conn.commit()

    @staticmethod
    def _row_to_position(r: sqlite3.Row) -> PositionRow:
        return PositionRow(
            id=r["id"], market_id=r["market_id"], token_id=r["token_id"],
            side=r["side"], entry_price=r["entry_price"], size=r["size"],
            current_price=r["current_price"], unrealized_pnl=r["unrealized_pnl"],
            opened_at=r["opened_at"], closed_at=r["closed_at"],
        )

    # -- signals -------------------------------------------------------------

    def insert_signal(self, sig: SignalRow) -> str:
        self.conn.execute(
            """INSERT INTO signals
               (id, timestamp, signal_type, market_id, ticker, direction,
                confidence, value, metadata_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                sig.id, sig.timestamp, sig.signal_type, sig.market_id,
                sig.ticker, sig.direction, sig.confidence, sig.value,
                sig.metadata_json,
            ),
        )
        self.conn.commit()
        return sig.id

    def get_signals(
        self,
        *,
        limit: int = 50,
        signal_type: str | None = None,
        since: str | None = None,
    ) -> list[SignalRow]:
        query = "SELECT * FROM signals WHERE 1=1"
        params: list[Any] = []
        if signal_type:
            query += " AND signal_type = ?"
            params.append(signal_type)
        if since:
            query += " AND timestamp >= ?"
            params.append(since)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        rows = self.conn.execute(query, params).fetchall()
        return [
            SignalRow(
                id=r["id"], timestamp=r["timestamp"], signal_type=r["signal_type"],
                market_id=r["market_id"], ticker=r["ticker"],
                direction=r["direction"], confidence=r["confidence"],
                value=r["value"], metadata_json=r["metadata_json"],
            )
            for r in rows
        ]

    # -- orderbook snapshots -------------------------------------------------

    def insert_orderbook_snapshot(self, snap: OrderbookSnapshotRow) -> str:
        self.conn.execute(
            """INSERT INTO orderbook_snapshots
               (id, timestamp, market_id, token_id, best_bid, best_ask, spread,
                bid_depth, ask_depth)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                snap.id, snap.timestamp, snap.market_id, snap.token_id,
                snap.best_bid, snap.best_ask, snap.spread,
                snap.bid_depth, snap.ask_depth,
            ),
        )
        self.conn.commit()
        return snap.id

    def get_orderbook_snapshots(
        self,
        market_id: str,
        *,
        limit: int = 100,
        since: str | None = None,
    ) -> list[OrderbookSnapshotRow]:
        query = "SELECT * FROM orderbook_snapshots WHERE market_id = ?"
        params: list[Any] = [market_id]
        if since:
            query += " AND timestamp >= ?"
            params.append(since)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        rows = self.conn.execute(query, params).fetchall()
        return [
            OrderbookSnapshotRow(
                id=r["id"], timestamp=r["timestamp"], market_id=r["market_id"],
                token_id=r["token_id"], best_bid=r["best_bid"],
                best_ask=r["best_ask"], spread=r["spread"],
                bid_depth=r["bid_depth"], ask_depth=r["ask_depth"],
            )
            for r in rows
        ]

    # -- aggregation helpers -------------------------------------------------

    def get_trade_count(self, *, since: str | None = None) -> int:
        query = "SELECT COUNT(*) FROM trades"
        params: list[Any] = []
        if since:
            query += " WHERE timestamp >= ?"
            params.append(since)
        row = self.conn.execute(query, params).fetchone()
        return row[0] if row else 0

    def get_total_pnl(self, *, since: str | None = None) -> float:
        query = "SELECT COALESCE(SUM(pnl), 0) FROM trades"
        params: list[Any] = []
        if since:
            query += " WHERE timestamp >= ?"
            params.append(since)
        row = self.conn.execute(query, params).fetchone()
        return float(row[0]) if row else 0.0

    def get_daily_pnl(self, days: int = 7) -> list[dict[str, Any]]:
        """Return daily PnL for the last *days* days."""
        rows = self.conn.execute(
            """SELECT DATE(timestamp) as day, SUM(pnl) as daily_pnl, COUNT(*) as num_trades
               FROM trades
               GROUP BY DATE(timestamp)
               ORDER BY day DESC
               LIMIT ?""",
            (days,),
        ).fetchall()
        return [
            {"day": r["day"], "daily_pnl": r["daily_pnl"], "num_trades": r["num_trades"]}
            for r in rows
        ]

    def prune_old_snapshots(self, older_than: str) -> int:
        """Delete orderbook snapshots older than the given ISO timestamp."""
        cur = self.conn.execute(
            "DELETE FROM orderbook_snapshots WHERE timestamp < ?", (older_than,)
        )
        self.conn.commit()
        return cur.rowcount
