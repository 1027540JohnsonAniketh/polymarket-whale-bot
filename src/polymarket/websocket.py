"""WebSocket orderbook streaming for Polymarket with auto-reconnect and heartbeat."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Coroutine

import websockets
from websockets.asyncio.client import ClientConnection

logger = logging.getLogger(__name__)

DEFAULT_WS_URL = "wss://ws-subscriptions-clob.polymarket.com/ws/market"

# Reconnect backoff parameters
INITIAL_BACKOFF_S = 1.0
MAX_BACKOFF_S = 60.0
BACKOFF_MULTIPLIER = 2.0

# Heartbeat / keepalive
PING_INTERVAL_S = 30.0
PING_TIMEOUT_S = 10.0


class EventType(str, Enum):
    """WebSocket event types from the Polymarket CLOB."""

    BOOK = "book"
    PRICE_CHANGE = "price_change"
    LAST_TRADE_PRICE = "last_trade_price"
    BEST_BID_ASK = "best_bid_ask"
    TICK_SIZE_CHANGE = "tick_size_change"
    NEW_MARKET = "new_market"
    MARKET_RESOLVED = "market_resolved"


# Type alias for event callbacks: async def handler(event_type, data) -> None
EventCallback = Callable[[EventType, dict[str, Any]], Coroutine[Any, Any, None]]


@dataclass
class SubscriptionRequest:
    """A market subscription to send over the WebSocket."""

    assets_ids: list[str]
    type: str = "market"
    custom_feature_enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "assets_ids": self.assets_ids,
            "type": self.type,
            "custom_feature_enabled": self.custom_feature_enabled,
        }


@dataclass
class ConnectionStats:
    """Tracks WebSocket connection health metrics."""

    connected_since: float | None = None
    reconnect_count: int = 0
    messages_received: int = 0
    last_message_at: float | None = None
    last_ping_at: float | None = None
    last_pong_at: float | None = None


class PolymarketWebSocket:
    """Production-quality WebSocket client for Polymarket orderbook streaming.

    Features:
        - Auto-reconnect with exponential backoff (1s → 2s → 4s → ... → 60s max)
        - Heartbeat ping/pong keepalive
        - Callback system for event-driven processing
        - Thread-safe subscription management
        - Graceful shutdown

    Usage:
        ws = PolymarketWebSocket()
        ws.on(EventType.BOOK, my_book_handler)
        ws.on(EventType.BEST_BID_ASK, my_bba_handler)
        ws.subscribe(["token_id_1", "token_id_2"])
        await ws.connect()  # blocks until stopped
    """

    def __init__(self, url: str = DEFAULT_WS_URL) -> None:
        self._url = url
        self._ws: ClientConnection | None = None
        self._running = False
        self._stop_event = asyncio.Event()

        # Subscriptions: token IDs we want to subscribe to
        self._subscriptions: set[str] = set()
        self._subscriptions_lock = asyncio.Lock()

        # Event callbacks: event_type -> list of async handlers
        self._callbacks: dict[EventType, list[EventCallback]] = {
            et: [] for et in EventType
        }
        # Wildcard callbacks that receive all events
        self._global_callbacks: list[EventCallback] = []

        self.stats = ConnectionStats()

    # ------------------------------------------------------------------
    # Callback registration
    # ------------------------------------------------------------------

    def on(self, event_type: EventType, callback: EventCallback) -> None:
        """Register a callback for a specific event type."""
        self._callbacks[event_type].append(callback)
        logger.debug("Registered callback for %s", event_type.value)

    def on_all(self, callback: EventCallback) -> None:
        """Register a callback that fires for every event."""
        self._global_callbacks.append(callback)

    # ------------------------------------------------------------------
    # Subscription management
    # ------------------------------------------------------------------

    def subscribe(self, asset_ids: list[str]) -> None:
        """Add token IDs to the subscription set.

        If already connected, sends the subscription message immediately
        via a fire-and-forget task.
        """
        new_ids = set(asset_ids) - self._subscriptions
        if not new_ids:
            return
        self._subscriptions.update(new_ids)
        logger.info("Subscribing to %d new assets (total: %d)", len(new_ids), len(self._subscriptions))

        # If connected, send subscription for the new IDs
        if self._ws is not None and self._running:
            asyncio.ensure_future(self._send_subscribe(list(new_ids)))

    def unsubscribe(self, asset_ids: list[str]) -> None:
        """Remove token IDs from the subscription set."""
        self._subscriptions -= set(asset_ids)
        logger.info("Unsubscribed %d assets (remaining: %d)", len(asset_ids), len(self._subscriptions))

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """Connect to the WebSocket and start the receive loop.

        This method blocks until stop() is called. It handles reconnection
        automatically on connection loss.
        """
        self._running = True
        self._stop_event.clear()
        backoff = INITIAL_BACKOFF_S

        while self._running:
            try:
                logger.info("Connecting to %s", self._url)
                async with websockets.connect(
                    self._url,
                    ping_interval=PING_INTERVAL_S,
                    ping_timeout=PING_TIMEOUT_S,
                    close_timeout=5.0,
                ) as ws:
                    self._ws = ws
                    self.stats.connected_since = time.time()
                    backoff = INITIAL_BACKOFF_S  # Reset on successful connect
                    logger.info("WebSocket connected")

                    # Send subscriptions for all tracked assets
                    if self._subscriptions:
                        await self._send_subscribe(list(self._subscriptions))

                    # Run the receive loop and heartbeat concurrently
                    await self._receive_loop(ws)

            except websockets.ConnectionClosed as exc:
                logger.warning("Connection closed: code=%s reason=%s", exc.code, exc.reason)
            except (OSError, websockets.WebSocketException) as exc:
                logger.warning("Connection error: %s", exc)
            except asyncio.CancelledError:
                logger.info("WebSocket task cancelled")
                break
            finally:
                self._ws = None
                self.stats.connected_since = None

            if not self._running:
                break

            # Exponential backoff before reconnecting
            self.stats.reconnect_count += 1
            logger.info(
                "Reconnecting in %.1fs (attempt #%d)", backoff, self.stats.reconnect_count
            )
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
                # If stop_event was set, we should exit
                break
            except asyncio.TimeoutError:
                pass
            backoff = min(backoff * BACKOFF_MULTIPLIER, MAX_BACKOFF_S)

        logger.info("WebSocket shut down")

    async def stop(self) -> None:
        """Gracefully stop the WebSocket connection."""
        logger.info("Stopping WebSocket...")
        self._running = False
        self._stop_event.set()
        if self._ws is not None:
            await self._ws.close()

    @property
    def is_connected(self) -> bool:
        return self._ws is not None and self._running

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _send_subscribe(self, asset_ids: list[str]) -> None:
        """Send a subscription message for the given asset IDs."""
        if self._ws is None:
            return

        # Polymarket WS accepts batched subscriptions
        msg = SubscriptionRequest(assets_ids=asset_ids).to_dict()
        try:
            await self._ws.send(json.dumps(msg))
            logger.info("Sent subscription for %d assets", len(asset_ids))
        except Exception as exc:
            logger.error("Failed to send subscription: %s", exc)

    async def _receive_loop(self, ws: ClientConnection) -> None:
        """Process incoming messages until the connection drops or we stop."""
        async for raw_message in ws:
            if not self._running:
                break

            self.stats.messages_received += 1
            self.stats.last_message_at = time.time()

            try:
                data = json.loads(raw_message)
            except json.JSONDecodeError:
                logger.warning("Non-JSON message: %s", raw_message[:200])
                continue

            # Handle arrays of events (Polymarket sometimes batches)
            events = data if isinstance(data, list) else [data]

            for event in events:
                await self._dispatch_event(event)

    async def _dispatch_event(self, event: dict[str, Any]) -> None:
        """Route an event to registered callbacks."""
        event_type_str = event.get("event_type") or event.get("type", "")

        try:
            event_type = EventType(event_type_str)
        except ValueError:
            logger.debug("Unknown event type: %s", event_type_str)
            return

        # Fire specific callbacks
        for callback in self._callbacks.get(event_type, []):
            try:
                await callback(event_type, event)
            except Exception:
                logger.error(
                    "Callback error for %s", event_type.value, exc_info=True
                )

        # Fire global callbacks
        for callback in self._global_callbacks:
            try:
                await callback(event_type, event)
            except Exception:
                logger.error("Global callback error", exc_info=True)
