"""Market discovery and filtering via the Polymarket Gamma API."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import aiohttp

logger = logging.getLogger(__name__)

GAMMA_API_BASE = "https://gamma-api.polymarket.com"

# Crypto tickers whose short-duration up/down markets we target
CRYPTO_SYMBOLS = {"BTC", "ETH", "SOL", "XRP"}

# Slug pattern for crypto up/down markets:  btc-updown-15m-1710000000
CRYPTO_UPDOWN_PATTERN = re.compile(
    r"^(?P<symbol>[a-z]+)-updown-(?P<interval>\d+[mhd])-(?P<epoch>\d+)$",
    re.IGNORECASE,
)


class MarketStatus(str, Enum):
    ACTIVE = "active"
    RESOLVED = "resolved"
    CLOSED = "closed"


@dataclass
class Token:
    """A YES or NO outcome token."""

    token_id: str
    outcome: str  # "Yes" or "No"
    price: float = 0.0
    winner: bool = False


@dataclass
class Market:
    """A Polymarket prediction market."""

    condition_id: str
    question: str
    slug: str
    status: MarketStatus
    tokens: list[Token]
    volume: float = 0.0
    liquidity: float = 0.0
    end_date: str = ""
    category: str = ""
    description: str = ""
    is_crypto_updown: bool = False
    crypto_symbol: str | None = None
    interval: str | None = None
    created_at: str = ""

    @property
    def yes_token(self) -> Token | None:
        for t in self.tokens:
            if t.outcome.lower() == "yes":
                return t
        return None

    @property
    def no_token(self) -> Token | None:
        for t in self.tokens:
            if t.outcome.lower() == "no":
                return t
        return None

    @property
    def yes_token_id(self) -> str | None:
        t = self.yes_token
        return t.token_id if t else None

    @property
    def no_token_id(self) -> str | None:
        t = self.no_token
        return t.token_id if t else None


@dataclass
class MarketFilter:
    """Criteria for filtering markets."""

    active_only: bool = True
    min_volume: float = 0.0
    min_liquidity: float = 0.0
    crypto_only: bool = False
    categories: list[str] = field(default_factory=list)
    search_query: str = ""


class MarketDiscovery:
    """Discover and filter Polymarket prediction markets via the Gamma API.

    The Gamma API is the public REST API for querying Polymarket event
    and market metadata (distinct from the CLOB trading API).

    Usage:
        discovery = MarketDiscovery()
        markets = await discovery.fetch_active_markets()
        crypto = discovery.filter_crypto_updown(markets)
    """

    def __init__(
        self,
        base_url: str = GAMMA_API_BASE,
        request_timeout: float = 30.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = aiohttp.ClientTimeout(total=request_timeout)
        self._session: aiohttp.ClientSession | None = None
        self._cache: dict[str, tuple[float, Any]] = {}
        self._cache_ttl = 60.0  # seconds

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=self._timeout)
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    # ------------------------------------------------------------------
    # Raw API calls
    # ------------------------------------------------------------------

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        """GET request to Gamma API with caching."""
        cache_key = f"{path}:{params}"
        cached = self._cache.get(cache_key)
        if cached:
            ts, data = cached
            if time.time() - ts < self._cache_ttl:
                return data

        session = await self._get_session()
        url = f"{self._base_url}{path}"
        try:
            async with session.get(url, params=params) as resp:
                resp.raise_for_status()
                data = await resp.json()
                self._cache[cache_key] = (time.time(), data)
                return data
        except aiohttp.ClientError as exc:
            logger.error("Gamma API request failed: %s %s → %s", "GET", url, exc)
            raise

    # ------------------------------------------------------------------
    # Market fetching
    # ------------------------------------------------------------------

    async def fetch_markets(
        self,
        limit: int = 100,
        offset: int = 0,
        active: bool = True,
        closed: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch a page of markets from the Gamma API."""
        params: dict[str, Any] = {
            "limit": limit,
            "offset": offset,
            "active": str(active).lower(),
            "closed": str(closed).lower(),
        }
        data = await self._get("/markets", params=params)
        if isinstance(data, list):
            return data
        return data.get("data", data.get("markets", []))

    async def fetch_all_active_markets(self, max_pages: int = 20) -> list[dict[str, Any]]:
        """Page through all active markets."""
        all_markets: list[dict[str, Any]] = []
        offset = 0
        page_size = 100

        for _ in range(max_pages):
            page = await self.fetch_markets(limit=page_size, offset=offset, active=True)
            if not page:
                break
            all_markets.extend(page)
            if len(page) < page_size:
                break
            offset += page_size
            await asyncio.sleep(0.1)  # Be polite to the API

        logger.info("Fetched %d active markets from Gamma API", len(all_markets))
        return all_markets

    async def fetch_market_by_id(self, condition_id: str) -> dict[str, Any] | None:
        """Fetch a single market by condition ID."""
        try:
            data = await self._get(f"/markets/{condition_id}")
            return data
        except aiohttp.ClientError:
            return None

    async def fetch_events(
        self, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        """Fetch events (groups of related markets)."""
        params = {"limit": limit, "offset": offset, "active": "true"}
        data = await self._get("/events", params=params)
        if isinstance(data, list):
            return data
        return data.get("data", data.get("events", []))

    # ------------------------------------------------------------------
    # Parsing and filtering
    # ------------------------------------------------------------------

    def parse_market(self, raw: dict[str, Any]) -> Market:
        """Parse raw API response into a Market dataclass."""
        # Extract tokens
        tokens: list[Token] = []
        raw_tokens = raw.get("tokens", [])
        for rt in raw_tokens:
            tokens.append(
                Token(
                    token_id=rt.get("token_id", ""),
                    outcome=rt.get("outcome", ""),
                    price=float(rt.get("price", 0)),
                    winner=bool(rt.get("winner", False)),
                )
            )

        # If tokens are in a different format (clobTokenIds)
        if not tokens:
            clob_ids = raw.get("clobTokenIds", [])
            outcomes = raw.get("outcomes", [])
            prices = raw.get("outcomePrices", [])
            for i, tid in enumerate(clob_ids):
                outcome = outcomes[i] if i < len(outcomes) else f"Outcome_{i}"
                price = float(prices[i]) if i < len(prices) else 0.0
                tokens.append(Token(token_id=tid, outcome=outcome, price=price))

        slug = raw.get("slug", raw.get("market_slug", ""))

        # Detect crypto up/down markets
        is_crypto = False
        crypto_symbol = None
        interval = None
        match = CRYPTO_UPDOWN_PATTERN.match(slug)
        if match:
            sym = match.group("symbol").upper()
            if sym in CRYPTO_SYMBOLS:
                is_crypto = True
                crypto_symbol = sym
                interval = match.group("interval")

        # Determine status
        status_str = raw.get("active", raw.get("status", ""))
        if isinstance(status_str, bool):
            status = MarketStatus.ACTIVE if status_str else MarketStatus.CLOSED
        elif isinstance(status_str, str):
            status = MarketStatus(status_str) if status_str in MarketStatus.__members__.values() else MarketStatus.ACTIVE
        else:
            status = MarketStatus.ACTIVE

        if raw.get("closed", False) or raw.get("resolved", False):
            status = MarketStatus.RESOLVED if raw.get("resolved") else MarketStatus.CLOSED

        return Market(
            condition_id=raw.get("condition_id", raw.get("conditionId", "")),
            question=raw.get("question", raw.get("title", "")),
            slug=slug,
            status=status,
            tokens=tokens,
            volume=float(raw.get("volume", raw.get("volumeNum", 0))),
            liquidity=float(raw.get("liquidity", raw.get("liquidityNum", 0))),
            end_date=raw.get("end_date_iso", raw.get("endDate", "")),
            category=raw.get("category", raw.get("groupItemTitle", "")),
            description=raw.get("description", ""),
            is_crypto_updown=is_crypto,
            crypto_symbol=crypto_symbol,
            interval=interval,
            created_at=raw.get("created_at", raw.get("createdAt", "")),
        )

    def filter_markets(
        self, markets: list[Market], criteria: MarketFilter
    ) -> list[Market]:
        """Apply filter criteria to a list of parsed markets."""
        filtered: list[Market] = []
        for m in markets:
            if criteria.active_only and m.status != MarketStatus.ACTIVE:
                continue
            if m.volume < criteria.min_volume:
                continue
            if m.liquidity < criteria.min_liquidity:
                continue
            if criteria.crypto_only and not m.is_crypto_updown:
                continue
            if criteria.categories and m.category not in criteria.categories:
                continue
            if criteria.search_query:
                query = criteria.search_query.lower()
                if query not in m.question.lower() and query not in m.slug.lower():
                    continue
            # Must have both YES and NO tokens
            if not m.yes_token_id or not m.no_token_id:
                continue
            filtered.append(m)
        return filtered

    # ------------------------------------------------------------------
    # Convenience methods
    # ------------------------------------------------------------------

    async def discover_active_markets(
        self, criteria: MarketFilter | None = None
    ) -> list[Market]:
        """Fetch, parse, and filter all active markets.

        This is the main entry point for market discovery.
        """
        if criteria is None:
            criteria = MarketFilter()

        raw_markets = await self.fetch_all_active_markets()
        parsed = [self.parse_market(r) for r in raw_markets]
        filtered = self.filter_markets(parsed, criteria)
        logger.info(
            "Discovered %d markets (%d after filtering)",
            len(parsed),
            len(filtered),
        )
        return filtered

    async def discover_crypto_markets(
        self, min_volume: float = 0, min_liquidity: float = 0
    ) -> list[Market]:
        """Discover short-duration crypto up/down markets."""
        criteria = MarketFilter(
            crypto_only=True,
            min_volume=min_volume,
            min_liquidity=min_liquidity,
        )
        return await self.discover_active_markets(criteria)

    def get_token_ids_for_markets(self, markets: list[Market]) -> list[str]:
        """Extract all YES/NO token IDs from a list of markets (for WS subscription)."""
        ids: list[str] = []
        for m in markets:
            if m.yes_token_id:
                ids.append(m.yes_token_id)
            if m.no_token_id:
                ids.append(m.no_token_id)
        return ids

    def build_market_pairs(
        self, markets: list[Market]
    ) -> dict[str, tuple[str, str]]:
        """Build a mapping of condition_id -> (yes_token_id, no_token_id).

        Used by OrderBookManager.register_market().
        """
        pairs: dict[str, tuple[str, str]] = {}
        for m in markets:
            yes_id = m.yes_token_id
            no_id = m.no_token_id
            if yes_id and no_id:
                pairs[m.condition_id] = (yes_id, no_id)
        return pairs

    async def check_resolution_status(
        self, condition_id: str
    ) -> dict[str, Any] | None:
        """Check if a market has resolved and get outcome details."""
        raw = await self.fetch_market_by_id(condition_id)
        if not raw:
            return None
        market = self.parse_market(raw)
        return {
            "condition_id": market.condition_id,
            "question": market.question,
            "status": market.status.value,
            "resolved": market.status == MarketStatus.RESOLVED,
            "tokens": [
                {
                    "token_id": t.token_id,
                    "outcome": t.outcome,
                    "winner": t.winner,
                    "price": t.price,
                }
                for t in market.tokens
            ],
        }
