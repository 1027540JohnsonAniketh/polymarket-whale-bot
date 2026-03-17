"""
Calibration surface exploit strategy for Polymarket.

Core Insight:
    Prediction markets systematically overprice low-probability outcomes
    (the "longshot bias"). Markets priced at 5-15% historically resolve YES
    only ~4-9% of the time — overpriced by roughly 40%.

    By systematically selling (shorting) overpriced low-probability outcomes,
    we capture the calibration spread as expected profit.

Methodology:
    1. Track historical resolution rates for markets at each price level.
    2. Build a calibration surface: market_price → actual_resolution_rate.
    3. Identify systematic mispricing: when resolution_rate < market_price.
    4. Generate SHORT signals for overpriced outcomes.
    5. Calculate expected value: EV = (market_price - actual_rate) * position_size.

Calibration Database Schema:
    price_bucket: [0.00-0.05, 0.05-0.10, ..., 0.95-1.00]
    total_markets: count of markets that traded in this bucket
    resolved_yes: count that resolved YES
    resolution_rate: resolved_yes / total_markets
    mispricing: avg(market_price_in_bucket) - resolution_rate
"""

from __future__ import annotations

import logging
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# Default price bucket boundaries (5% increments)
DEFAULT_BUCKET_EDGES: list[float] = [
    0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
    0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85,
    0.90, 0.95, 1.00,
]


@dataclass
class CalibrationRecord:
    """A single market observation for calibration tracking.

    Attributes:
        market_id: Polymarket condition ID.
        market_slug: Human-readable identifier.
        observed_price: Market price at time of observation.
        price_bucket: Which bucket this price falls into (e.g., "0.05-0.10").
        resolved: Whether the market has resolved.
        resolved_yes: Whether it resolved YES (True) or NO (False).
        timestamp: Observation time.
    """

    market_id: str = ""
    market_slug: str = ""
    observed_price: float = 0.0
    price_bucket: str = ""
    resolved: bool = False
    resolved_yes: bool = False
    timestamp: float = field(default_factory=time.time)


@dataclass
class CalibrationBucket:
    """Aggregated calibration data for a price bucket.

    Attributes:
        bucket_label: e.g., "0.05-0.10".
        bucket_midpoint: Center of the bucket.
        total_markets: Number of markets observed in this bucket.
        resolved_yes: Number that resolved YES.
        resolution_rate: resolved_yes / total_markets.
        avg_market_price: Average observed price in this bucket.
        mispricing: avg_market_price - resolution_rate (positive = overpriced).
    """

    bucket_label: str = ""
    bucket_midpoint: float = 0.0
    total_markets: int = 0
    resolved_yes: int = 0
    resolution_rate: float = 0.0
    avg_market_price: float = 0.0
    mispricing: float = 0.0

    @property
    def is_overpriced(self) -> bool:
        """Whether the market price exceeds the actual resolution rate."""
        return self.mispricing > 0 and self.total_markets >= 10


@dataclass
class CalibrationSignal:
    """Signal to short an overpriced low-probability outcome.

    Attributes:
        signal_id: Unique identifier.
        market_id: Polymarket condition ID.
        market_slug: Human-readable identifier.
        token_id: Token to sell (short).
        current_price: Current market price for the outcome.
        estimated_fair_value: Fair value from calibration surface.
        mispricing: current_price - estimated_fair_value.
        expected_value: EV per unit = mispricing.
        recommended_size: Suggested position size.
        recommended_size_usd: Dollar value of position.
        bucket: The calibration bucket this falls into.
        confidence: Confidence based on sample size and mispricing magnitude.
        timestamp: Signal generation time.
    """

    signal_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    market_id: str = ""
    market_slug: str = ""
    token_id: str = ""
    current_price: float = 0.0
    estimated_fair_value: float = 0.0
    mispricing: float = 0.0
    expected_value: float = 0.0
    recommended_size: float = 0.0
    recommended_size_usd: float = 0.0
    bucket: str = ""
    confidence: float = 0.0
    timestamp: float = field(default_factory=time.time)

    @property
    def ev_per_dollar(self) -> float:
        """Expected value per dollar risked.

        Selling at current_price, expected payout = estimated_fair_value.
        EV = current_price - estimated_fair_value (per unit sold).
        Risk per unit = 1.0 - current_price (max loss if resolves YES).
        EV/risk = mispricing / (1.0 - current_price).
        """
        risk = 1.0 - self.current_price
        if risk <= 0:
            return 0.0
        return self.mispricing / risk


class CalibrationEngine:
    """Tracks calibration surface and exploits systematic mispricing.

    Builds a calibration database mapping market prices to actual resolution
    rates, identifies overpriced outcomes, and generates short signals.

    Args:
        bucket_edges: Price bucket boundaries.
        min_samples: Minimum observations per bucket before generating signals.
        min_mispricing: Minimum mispricing to generate a signal.
        max_position_usd: Maximum position size per signal.
        kelly_fraction: Kelly fraction for sizing.
    """

    def __init__(
        self,
        bucket_edges: list[float] | None = None,
        min_samples: int = 10,
        min_mispricing: float = 0.01,
        max_position_usd: float = 500.0,
        kelly_fraction: float = 0.25,
    ) -> None:
        self.bucket_edges = bucket_edges or DEFAULT_BUCKET_EDGES
        self.min_samples = min_samples
        self.min_mispricing = min_mispricing
        self.max_position_usd = max_position_usd
        self.kelly_fraction = kelly_fraction

        # Raw observations
        self._records: list[CalibrationRecord] = []

        # Aggregated buckets
        self._buckets: dict[str, CalibrationBucket] = {}

        # Initialize buckets
        self._initialize_buckets()

        # Stats
        self._total_observations: int = 0
        self._total_resolutions: int = 0
        self._signals_generated: int = 0

    def _initialize_buckets(self) -> None:
        """Create empty calibration buckets."""
        for i in range(len(self.bucket_edges) - 1):
            lo = self.bucket_edges[i]
            hi = self.bucket_edges[i + 1]
            label = f"{lo:.2f}-{hi:.2f}"
            midpoint = (lo + hi) / 2.0
            self._buckets[label] = CalibrationBucket(
                bucket_label=label,
                bucket_midpoint=midpoint,
            )

    def _price_to_bucket(self, price: float) -> str | None:
        """Map a price to its bucket label.

        Args:
            price: Market price (0.0 to 1.0).

        Returns:
            Bucket label string, or None if out of range.
        """
        for i in range(len(self.bucket_edges) - 1):
            lo = self.bucket_edges[i]
            hi = self.bucket_edges[i + 1]
            if lo <= price < hi:
                return f"{lo:.2f}-{hi:.2f}"
        # Handle price == 1.0
        if price == 1.0 and len(self.bucket_edges) >= 2:
            lo = self.bucket_edges[-2]
            hi = self.bucket_edges[-1]
            return f"{lo:.2f}-{hi:.2f}"
        return None

    def record_observation(
        self,
        market_id: str,
        market_slug: str,
        observed_price: float,
    ) -> CalibrationRecord:
        """Record a market price observation for calibration.

        Args:
            market_id: Polymarket condition ID.
            market_slug: Human-readable identifier.
            observed_price: Current YES price.

        Returns:
            The created CalibrationRecord.
        """
        bucket_label = self._price_to_bucket(observed_price)

        record = CalibrationRecord(
            market_id=market_id,
            market_slug=market_slug,
            observed_price=observed_price,
            price_bucket=bucket_label or "unknown",
        )

        self._records.append(record)
        self._total_observations += 1

        return record

    def record_resolution(
        self,
        market_id: str,
        resolved_yes: bool,
    ) -> int:
        """Record market resolution and update calibration buckets.

        Args:
            market_id: Polymarket condition ID.
            resolved_yes: Whether the market resolved YES.

        Returns:
            Number of records updated.
        """
        updated = 0
        for record in self._records:
            if record.market_id == market_id and not record.resolved:
                record.resolved = True
                record.resolved_yes = resolved_yes
                updated += 1

        if updated > 0:
            self._total_resolutions += 1
            self._rebuild_buckets()

        return updated

    def _rebuild_buckets(self) -> None:
        """Rebuild calibration buckets from all resolved records."""
        # Reset buckets
        for bucket in self._buckets.values():
            bucket.total_markets = 0
            bucket.resolved_yes = 0
            bucket.resolution_rate = 0.0
            bucket.avg_market_price = 0.0
            bucket.mispricing = 0.0

        # Group resolved records by bucket
        bucket_prices: dict[str, list[float]] = defaultdict(list)
        bucket_resolutions: dict[str, list[bool]] = defaultdict(list)

        for record in self._records:
            if not record.resolved:
                continue
            label = record.price_bucket
            if label not in self._buckets:
                continue
            bucket_prices[label].append(record.observed_price)
            bucket_resolutions[label].append(record.resolved_yes)

        # Compute statistics
        for label, bucket in self._buckets.items():
            prices = bucket_prices.get(label, [])
            resolutions = bucket_resolutions.get(label, [])

            if not prices:
                continue

            bucket.total_markets = len(prices)
            bucket.resolved_yes = sum(1 for r in resolutions if r)
            bucket.resolution_rate = bucket.resolved_yes / bucket.total_markets
            bucket.avg_market_price = sum(prices) / len(prices)
            bucket.mispricing = bucket.avg_market_price - bucket.resolution_rate

    async def scan_for_mispricing(
        self,
        market_id: str,
        market_slug: str,
        token_id: str,
        current_price: float,
    ) -> CalibrationSignal | None:
        """Check if a market outcome is mispriced based on calibration data.

        Compares the current market price against the calibration surface
        to determine if the outcome is systematically overpriced.

        Expected Value Calculation:
            fair_value = resolution_rate for the price bucket
            mispricing = current_price - fair_value
            EV per unit = mispricing  (profit from selling at current_price)
            Risk per unit = 1.0 - current_price  (max loss if resolves YES)

        Args:
            market_id: Polymarket condition ID.
            market_slug: Human-readable identifier.
            token_id: Token ID for the outcome.
            current_price: Current market price.

        Returns:
            CalibrationSignal if mispricing detected, None otherwise.
        """
        bucket_label = self._price_to_bucket(current_price)
        if bucket_label is None:
            return None

        bucket = self._buckets.get(bucket_label)
        if bucket is None:
            return None

        if bucket.total_markets < self.min_samples:
            return None

        fair_value = bucket.resolution_rate
        mispricing = current_price - fair_value

        if mispricing < self.min_mispricing:
            return None

        # Confidence based on sample size (saturates at ~100 samples)
        sample_confidence = min(bucket.total_markets / 100.0, 1.0)

        # Confidence based on mispricing magnitude
        magnitude_confidence = min(mispricing / 0.10, 1.0)  # 10% mispricing = max

        confidence = sample_confidence * magnitude_confidence

        # Position sizing using Kelly for statistical edge
        # Win prob = 1 - fair_value (prob it resolves NO, and we profit)
        # Odds = current_price / (1 - current_price) when selling
        recommended_size = self._calculate_size(
            win_prob=1.0 - fair_value,
            current_price=current_price,
        )
        recommended_size_usd = recommended_size * current_price

        signal = CalibrationSignal(
            market_id=market_id,
            market_slug=market_slug,
            token_id=token_id,
            current_price=current_price,
            estimated_fair_value=fair_value,
            mispricing=mispricing,
            expected_value=mispricing,
            recommended_size=recommended_size,
            recommended_size_usd=recommended_size_usd,
            bucket=bucket_label,
            confidence=confidence,
        )

        self._signals_generated += 1

        logger.info(
            "Calibration signal: %s price=%.4f fair=%.4f mispricing=%.4f confidence=%.4f",
            market_slug,
            current_price,
            fair_value,
            mispricing,
            confidence,
        )

        return signal

    def _calculate_size(self, win_prob: float, current_price: float) -> float:
        """Calculate position size using Kelly criterion for calibration trade.

        For selling an overpriced outcome:
            - We sell at current_price, receive current_price per unit
            - If resolves NO (win): profit = current_price per unit
            - If resolves YES (loss): loss = (1.0 - current_price) per unit
            - Odds b = current_price / (1.0 - current_price)
            - Kelly f* = (p * b - q) / b

        Args:
            win_prob: Probability of winning (market resolves NO).
            current_price: Price we sell at.

        Returns:
            Recommended number of units to sell.
        """
        if current_price <= 0 or current_price >= 1.0:
            return 0.0

        q = 1.0 - win_prob
        b = current_price / (1.0 - current_price)

        if b <= 0:
            return 0.0

        kelly = (win_prob * b - q) / b
        if kelly <= 0:
            return 0.0

        # Apply fraction for conservative sizing
        sized = kelly * self.kelly_fraction

        # Cap at max position
        max_units = self.max_position_usd / current_price
        return min(sized * max_units, max_units)

    def get_calibration_surface(self) -> list[CalibrationBucket]:
        """Return the full calibration surface.

        Returns:
            List of CalibrationBucket sorted by midpoint.
        """
        buckets = sorted(self._buckets.values(), key=lambda b: b.bucket_midpoint)
        return buckets

    def get_overpriced_buckets(self) -> list[CalibrationBucket]:
        """Return buckets where outcomes are systematically overpriced.

        Returns:
            List of overpriced CalibrationBucket.
        """
        return [
            b for b in self._buckets.values()
            if b.is_overpriced and b.mispricing >= self.min_mispricing
        ]

    def load_historical_data(self, records: list[dict[str, Any]]) -> int:
        """Bulk load historical calibration data.

        Args:
            records: List of dicts with keys: market_id, market_slug,
                     observed_price, resolved_yes.

        Returns:
            Number of records loaded.
        """
        loaded = 0
        for data in records:
            record = self.record_observation(
                market_id=data["market_id"],
                market_slug=data.get("market_slug", ""),
                observed_price=data["observed_price"],
            )
            if "resolved_yes" in data:
                record.resolved = True
                record.resolved_yes = data["resolved_yes"]
                loaded += 1

        self._rebuild_buckets()
        logger.info("Loaded %d historical calibration records", loaded)
        return loaded

    @property
    def stats(self) -> dict[str, Any]:
        """Return engine statistics."""
        overpriced = self.get_overpriced_buckets()
        return {
            "total_observations": self._total_observations,
            "total_resolutions": self._total_resolutions,
            "signals_generated": self._signals_generated,
            "overpriced_buckets": len(overpriced),
            "avg_mispricing": (
                sum(b.mispricing for b in overpriced) / len(overpriced)
                if overpriced else 0.0
            ),
            "buckets_with_data": sum(
                1 for b in self._buckets.values() if b.total_markets > 0
            ),
        }
