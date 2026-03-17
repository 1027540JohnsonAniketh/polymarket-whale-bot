"""Unusual Whales REST API client with rate limiting, retry, and circuit breaker."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import aiohttp

from src.constants import (
    DEFAULT_UW_BASE_URL,
    UW_CIRCUIT_BREAKER_PAUSE_SECONDS,
    UW_CIRCUIT_BREAKER_THRESHOLD,
    UW_RATE_LIMIT_PER_MINUTE,
)

logger = logging.getLogger(__name__)


@dataclass
class _CacheEntry:
    data: Any
    expires_at: float


class CircuitBreaker:
    """Simple circuit breaker: after N consecutive failures, pause for a duration."""

    def __init__(
        self,
        threshold: int = UW_CIRCUIT_BREAKER_THRESHOLD,
        pause_seconds: float = UW_CIRCUIT_BREAKER_PAUSE_SECONDS,
    ):
        self.threshold = threshold
        self.pause_seconds = pause_seconds
        self._failure_count = 0
        self._open_until: float = 0.0

    @property
    def is_open(self) -> bool:
        if self._open_until and time.monotonic() < self._open_until:
            return True
        if self._open_until and time.monotonic() >= self._open_until:
            # Half-open: allow a probe request
            self._open_until = 0.0
            self._failure_count = 0
        return False

    def record_success(self) -> None:
        self._failure_count = 0
        self._open_until = 0.0

    def record_failure(self) -> None:
        self._failure_count += 1
        if self._failure_count >= self.threshold:
            self._open_until = time.monotonic() + self.pause_seconds
            logger.warning(
                "Circuit breaker OPEN: %d failures, pausing %.0fs",
                self._failure_count,
                self.pause_seconds,
            )


class RateLimiter:
    """Token-bucket rate limiter for API calls."""

    def __init__(self, max_per_minute: int = UW_RATE_LIMIT_PER_MINUTE):
        self._max = max_per_minute
        self._tokens = float(max_per_minute)
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_refill
            self._tokens = min(self._max, self._tokens + elapsed * (self._max / 60.0))
            self._last_refill = now

            if self._tokens < 1.0:
                wait = (1.0 - self._tokens) / (self._max / 60.0)
                logger.debug("Rate limiter: waiting %.2fs", wait)
                await asyncio.sleep(wait)
                self._tokens = 0.0
            else:
                self._tokens -= 1.0


class UnusualWhalesClient:
    """Async REST client for the Unusual Whales API.

    Features:
        - Bearer token authentication
        - Token-bucket rate limiting (120 req/min)
        - Retry with exponential backoff
        - Circuit breaker (5 failures → 30s pause)
        - In-memory response caching with TTL
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_UW_BASE_URL,
        cache_ttl: int = 60,
        max_retries: int = 3,
    ):
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._cache_ttl = cache_ttl
        self._max_retries = max_retries
        self._session: aiohttp.ClientSession | None = None
        self._rate_limiter = RateLimiter()
        self._circuit_breaker = CircuitBreaker()
        self._cache: dict[str, _CacheEntry] = {}

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Accept": "application/json",
                }
            )
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    def _cache_key(self, path: str, params: dict[str, Any] | None) -> str:
        parts = [path]
        if params:
            parts.append(str(sorted(params.items())))
        return "|".join(parts)

    def _get_cached(self, key: str) -> Any | None:
        entry = self._cache.get(key)
        if entry and time.monotonic() < entry.expires_at:
            return entry.data
        if entry:
            del self._cache[key]
        return None

    def _set_cached(self, key: str, data: Any) -> None:
        self._cache[key] = _CacheEntry(
            data=data,
            expires_at=time.monotonic() + self._cache_ttl,
        )

    async def _request(
        self, method: str, path: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Make an API request with rate limiting, retry, and circuit breaker."""
        if self._circuit_breaker.is_open:
            raise ConnectionError(
                "Circuit breaker is open — Unusual Whales API temporarily unavailable"
            )

        cache_key = self._cache_key(path, params)
        if method == "GET":
            cached = self._get_cached(cache_key)
            if cached is not None:
                logger.debug("Cache hit: %s", path)
                return cached

        session = await self._ensure_session()
        url = f"{self._base_url}{path}"
        last_exc: Exception | None = None

        for attempt in range(self._max_retries):
            await self._rate_limiter.acquire()
            try:
                async with session.request(method, url, params=params) as resp:
                    if resp.status == 429:
                        retry_after = float(resp.headers.get("Retry-After", 2))
                        logger.warning("Rate limited, retrying after %.1fs", retry_after)
                        await asyncio.sleep(retry_after)
                        continue
                    resp.raise_for_status()
                    data = await resp.json()
                    self._circuit_breaker.record_success()
                    if method == "GET":
                        self._set_cached(cache_key, data)
                    return data
            except (aiohttp.ClientResponseError, aiohttp.ClientConnectionError) as exc:
                last_exc = exc
                self._circuit_breaker.record_failure()
                backoff = min(2**attempt, 16)
                logger.warning(
                    "Request %s failed (attempt %d/%d): %s — retrying in %ds",
                    path,
                    attempt + 1,
                    self._max_retries,
                    exc,
                    backoff,
                )
                await asyncio.sleep(backoff)

        raise ConnectionError(
            f"Failed after {self._max_retries} retries: {last_exc}"
        ) from last_exc

    # ── Public API Methods ──────────────────────────────────────────

    async def get_options_flow(
        self, ticker: str, **kwargs: Any
    ) -> dict[str, Any]:
        """GET /api/stock/{ticker}/options-flow — Options flow data for a ticker."""
        return await self._request(
            "GET", f"/api/stock/{ticker}/options-flow", params=kwargs or None
        )

    async def get_dark_pool_recent(self, **kwargs: Any) -> dict[str, Any]:
        """GET /api/darkpool/recent — Recent dark pool transactions."""
        return await self._request("GET", "/api/darkpool/recent", params=kwargs or None)

    async def get_congress_recent_trades(self, **kwargs: Any) -> dict[str, Any]:
        """GET /api/congress/recent-trades — Congressional trading activity."""
        return await self._request(
            "GET", "/api/congress/recent-trades", params=kwargs or None
        )

    async def get_flow_alerts(self, **kwargs: Any) -> dict[str, Any]:
        """GET /api/flow/alerts — Options flow alerts."""
        return await self._request("GET", "/api/flow/alerts", params=kwargs or None)

    async def get_market_overview(self) -> dict[str, Any]:
        """GET /api/market/overview — Market summary."""
        return await self._request("GET", "/api/market/overview")

    async def get_insider_recent(self, **kwargs: Any) -> dict[str, Any]:
        """GET /api/insider/recent — Insider transactions."""
        return await self._request("GET", "/api/insider/recent", params=kwargs or None)

    async def get_institutions_recent(self, **kwargs: Any) -> dict[str, Any]:
        """GET /api/institutions/recent — Institutional activity."""
        return await self._request(
            "GET", "/api/institutions/recent", params=kwargs or None
        )
