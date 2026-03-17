"""Polymarket CLOB client wrapper with retry logic, rate limiting, and dry-run support."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

from py_clob_client.client import ClobClient
from py_clob_client.clob_types import OrderArgs, OrderType
from py_clob_client.order_builder.constants import BUY, SELL

logger = logging.getLogger(__name__)

# Side constants re-exported for convenience
SIDE_BUY = BUY
SIDE_SELL = SELL

DEFAULT_HOST = "https://clob.polymarket.com"
DEFAULT_CHAIN_ID = 137


class SignatureType(IntEnum):
    """Polymarket authentication signature types."""

    EMAIL = 1  # Email / Magic login
    BROWSER = 2  # Browser wallet


@dataclass
class RateLimiter:
    """Token-bucket rate limiter."""

    max_requests: int = 60
    window_seconds: float = 60.0
    _timestamps: list[float] = field(default_factory=list, repr=False)

    def _prune(self) -> None:
        cutoff = time.monotonic() - self.window_seconds
        self._timestamps = [t for t in self._timestamps if t > cutoff]

    async def acquire(self) -> None:
        """Block until a request slot is available."""
        while True:
            self._prune()
            if len(self._timestamps) < self.max_requests:
                self._timestamps.append(time.monotonic())
                return
            earliest = self._timestamps[0]
            wait = self.window_seconds - (time.monotonic() - earliest)
            if wait > 0:
                logger.debug("Rate limiter: waiting %.2fs", wait)
                await asyncio.sleep(wait)


@dataclass
class OrderResult:
    """Result of an order placement."""

    order_id: str | None
    success: bool
    side: str
    price: float
    size: float
    token_id: str
    dry_run: bool
    error: str | None = None
    timestamp: float = field(default_factory=time.time)


class PolymarketClient:
    """Wrapper around py-clob-client with retry, rate limiting, and dry-run mode.

    Args:
        private_key: Ethereum private key for signing.
        host: CLOB API host URL.
        chain_id: Polygon chain ID (137 for mainnet).
        signature_type: Auth signature type (1=email, 2=browser).
        funder: Proxy/funder address for funded accounts.
        dry_run: If True, log orders without executing.
        max_retries: Maximum retry attempts for transient errors.
        rate_limit_rpm: Maximum requests per minute.
    """

    def __init__(
        self,
        private_key: str,
        host: str = DEFAULT_HOST,
        chain_id: int = DEFAULT_CHAIN_ID,
        signature_type: int = SignatureType.BROWSER,
        funder: str | None = None,
        dry_run: bool = True,
        max_retries: int = 3,
        rate_limit_rpm: int = 60,
    ) -> None:
        self._private_key = private_key
        self._host = host
        self._chain_id = chain_id
        self._signature_type = signature_type
        self._funder = funder
        self.dry_run = dry_run
        self._max_retries = max_retries
        self._rate_limiter = RateLimiter(
            max_requests=rate_limit_rpm, window_seconds=60.0
        )

        self._client: ClobClient | None = None
        self._api_creds: dict[str, str] | None = None
        self._initialized = False

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    async def initialize(self) -> None:
        """Create the CLOB client and derive or create API credentials."""
        if self._initialized:
            return

        logger.info(
            "Initializing Polymarket client (host=%s, chain=%d, sig_type=%d, dry_run=%s)",
            self._host,
            self._chain_id,
            self._signature_type,
            self.dry_run,
        )

        self._client = ClobClient(
            self._host,
            key=self._private_key,
            chain_id=self._chain_id,
            signature_type=self._signature_type,
            funder=self._funder,
        )

        # Derive or create API credentials
        self._api_creds = await self._retry(self._derive_api_creds)
        if self._api_creds:
            self._client.set_api_creds(self._api_creds)
            logger.info("API credentials set successfully")
        else:
            logger.warning("Failed to derive API creds; creating new ones")
            self._api_creds = await self._retry(self._create_api_creds)
            if self._api_creds:
                self._client.set_api_creds(self._api_creds)
                logger.info("New API credentials created and set")
            else:
                raise RuntimeError("Could not establish API credentials")

        self._initialized = True
        logger.info("Polymarket client initialized")

    def _derive_api_creds(self) -> dict[str, str] | None:
        """Derive existing API credentials from the private key."""
        assert self._client is not None
        try:
            return self._client.derive_api_key()
        except Exception:
            logger.debug("derive_api_key failed", exc_info=True)
            return None

    def _create_api_creds(self) -> dict[str, str] | None:
        """Create new API credentials."""
        assert self._client is not None
        try:
            return self._client.create_api_key()
        except Exception:
            logger.debug("create_api_key failed", exc_info=True)
            return None

    def _ensure_initialized(self) -> ClobClient:
        if not self._initialized or self._client is None:
            raise RuntimeError("Client not initialized. Call initialize() first.")
        return self._client

    # ------------------------------------------------------------------
    # Retry helper
    # ------------------------------------------------------------------

    async def _retry(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Execute *fn* with exponential-backoff retries."""
        last_exc: Exception | None = None
        for attempt in range(1, self._max_retries + 1):
            await self._rate_limiter.acquire()
            try:
                result = fn(*args, **kwargs)
                return result
            except Exception as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    backoff = min(2 ** (attempt - 1), 30)
                    logger.warning(
                        "Retry %d/%d after error: %s (backoff=%ds)",
                        attempt,
                        self._max_retries,
                        exc,
                        backoff,
                    )
                    await asyncio.sleep(backoff)
                else:
                    logger.error(
                        "All %d retries exhausted for %s: %s",
                        self._max_retries,
                        fn.__name__,
                        exc,
                    )
        raise RuntimeError(
            f"Operation {fn.__name__} failed after {self._max_retries} retries"
        ) from last_exc

    # ------------------------------------------------------------------
    # Market data
    # ------------------------------------------------------------------

    async def get_markets(self, next_cursor: str = "") -> dict[str, Any]:
        """Fetch active markets from the CLOB.

        Returns the raw response dict with 'data' (list of markets) and 'next_cursor'.
        """
        client = self._ensure_initialized()
        return await self._retry(client.get_markets, next_cursor=next_cursor)

    async def get_all_markets(self) -> list[dict[str, Any]]:
        """Page through all markets and return the full list."""
        all_markets: list[dict[str, Any]] = []
        cursor = ""
        while True:
            resp = await self.get_markets(next_cursor=cursor)
            data = resp.get("data", [])
            all_markets.extend(data)
            cursor = resp.get("next_cursor", "")
            if not cursor or cursor == "LTE=":
                break
        logger.info("Fetched %d total markets", len(all_markets))
        return all_markets

    async def get_orderbook(self, token_id: str) -> dict[str, Any]:
        """Get the current orderbook snapshot for a token."""
        client = self._ensure_initialized()
        return await self._retry(client.get_order_book, token_id)

    # ------------------------------------------------------------------
    # Trading
    # ------------------------------------------------------------------

    async def place_limit_order(
        self,
        token_id: str,
        side: str,
        price: float,
        size: float,
    ) -> OrderResult:
        """Place a limit order. In dry-run mode, simulates and logs the order.

        Args:
            token_id: The YES or NO token ID.
            side: BUY or SELL constant.
            price: Limit price (0-1 range for prediction markets).
            size: Order size in number of contracts.

        Returns:
            OrderResult with order details.
        """
        side_label = "BUY" if side == BUY else "SELL"
        logger.info(
            "Order: %s %s %.4f @ $%.4f (token=%s, dry_run=%s)",
            side_label,
            size,
            price,
            price,
            token_id[:16] + "...",
            self.dry_run,
        )

        if self.dry_run:
            return OrderResult(
                order_id=f"dry-run-{int(time.time() * 1000)}",
                success=True,
                side=side_label,
                price=price,
                size=size,
                token_id=token_id,
                dry_run=True,
            )

        client = self._ensure_initialized()

        order_args = OrderArgs(
            price=price,
            size=size,
            side=side,
            token_id=token_id,
        )

        try:
            resp = await self._retry(
                client.create_and_post_order,
                order_args,
                OrderType.GTC,
            )
            order_id = resp.get("orderID") or resp.get("order_id")
            return OrderResult(
                order_id=order_id,
                success=True,
                side=side_label,
                price=price,
                size=size,
                token_id=token_id,
                dry_run=False,
            )
        except Exception as exc:
            logger.error("Order placement failed: %s", exc)
            return OrderResult(
                order_id=None,
                success=False,
                side=side_label,
                price=price,
                size=size,
                token_id=token_id,
                dry_run=False,
                error=str(exc),
            )

    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an open order by ID.

        Returns True if cancellation succeeded.
        """
        if self.dry_run:
            logger.info("Dry-run cancel order: %s", order_id)
            return True

        client = self._ensure_initialized()
        try:
            await self._retry(client.cancel, order_id)
            logger.info("Cancelled order %s", order_id)
            return True
        except Exception as exc:
            logger.error("Cancel failed for %s: %s", order_id, exc)
            return False

    async def cancel_all_orders(self) -> bool:
        """Cancel all open orders."""
        if self.dry_run:
            logger.info("Dry-run cancel all orders")
            return True

        client = self._ensure_initialized()
        try:
            await self._retry(client.cancel_all)
            logger.info("All orders cancelled")
            return True
        except Exception as exc:
            logger.error("Cancel all failed: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Account
    # ------------------------------------------------------------------

    async def get_positions(self) -> list[dict[str, Any]]:
        """Get current open positions."""
        client = self._ensure_initialized()
        return await self._retry(client.get_positions)

    async def get_balance(self) -> float:
        """Get USDC balance (allowance) on Polymarket."""
        client = self._ensure_initialized()
        resp = await self._retry(client.get_balance_allowance)
        if isinstance(resp, dict):
            # Balance returned in wei-like units; convert to USDC
            raw = float(resp.get("balance", 0))
            return raw / 1e6  # USDC has 6 decimals
        return float(resp) / 1e6

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def close(self) -> None:
        """Clean up client resources."""
        logger.info("Polymarket client closed")
        self._initialized = False
        self._client = None
