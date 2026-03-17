"""
Unusual Whales signal-based directional trading strategy.

Consumes signals from Unusual Whales (options flow, dark pool, congressional trades)
and generates directional biases for crypto-correlated Polymarket outcomes.

Signal Pipeline:
    1. UW API → Raw signals (options flow, dark pool prints, congress trades)
    2. Filter for crypto-correlated tickers (COIN, MSTR, MARA, RIOT, etc.)
    3. Score each signal based on type, magnitude, and recency
    4. Aggregate scores into directional bias (bullish/bearish)
    5. When bias exceeds confidence threshold → generate trade signal
    6. Optionally combine with arbitrage edge for higher conviction

Signal Scoring:
    Each signal type has a base weight:
        - Options flow (unusual volume): base 0.3
        - Dark pool large prints:       base 0.25
        - Congressional trades:          base 0.2
        - Flow alerts (sweeps):          base 0.25

    Score = base_weight * magnitude_multiplier * recency_decay

    magnitude_multiplier: Based on dollar volume relative to average
    recency_decay: exp(-lambda * hours_since_signal)

    Total confidence = sum(individual_scores) clamped to [-1.0, 1.0]
    Positive = bullish crypto, Negative = bearish crypto
"""

from __future__ import annotations

import logging
import math
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


# Crypto-correlated stock tickers
CRYPTO_CORRELATED_TICKERS: set[str] = {
    "COIN",  # Coinbase
    "MSTR",  # MicroStrategy
    "MARA",  # Marathon Digital
    "RIOT",  # Riot Platforms
    "CLSK",  # CleanSpark
    "HUT",   # Hut 8
    "BITF",  # Bitfarms
    "CIFR",  # Cipher Mining
    "BTBT",  # Bit Digital
    "SQ",    # Block (Square)
}


class SignalType(str, Enum):
    """Types of signals from Unusual Whales."""

    OPTIONS_FLOW = "options_flow"
    DARK_POOL = "dark_pool"
    CONGRESS = "congress"
    FLOW_ALERT = "flow_alert"


class SignalDirection(str, Enum):
    """Directional bias of a signal."""

    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


# Base weights for each signal type
SIGNAL_WEIGHTS: dict[SignalType, float] = {
    SignalType.OPTIONS_FLOW: 0.30,
    SignalType.DARK_POOL: 0.25,
    SignalType.CONGRESS: 0.20,
    SignalType.FLOW_ALERT: 0.25,
}


@dataclass
class UWSignal:
    """A raw signal from Unusual Whales.

    Attributes:
        signal_id: Unique identifier.
        signal_type: Type of UW signal.
        ticker: Stock ticker.
        direction: Bullish or bearish.
        volume_usd: Dollar volume associated with the signal.
        avg_volume_usd: Average dollar volume for this ticker (for magnitude calc).
        details: Raw signal details from the API.
        timestamp: When the signal occurred.
    """

    signal_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    signal_type: SignalType = SignalType.OPTIONS_FLOW
    ticker: str = ""
    direction: SignalDirection = SignalDirection.NEUTRAL
    volume_usd: float = 0.0
    avg_volume_usd: float = 1.0
    details: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass
class SignalScore:
    """Scored signal with confidence level.

    Attributes:
        signal: The original UW signal.
        base_weight: Weight from signal type.
        magnitude_multiplier: Based on volume relative to average.
        recency_factor: Decay based on signal age.
        score: Final computed score (positive = bullish, negative = bearish).
    """

    signal: UWSignal
    base_weight: float = 0.0
    magnitude_multiplier: float = 0.0
    recency_factor: float = 0.0
    score: float = 0.0


@dataclass
class TradeSignal:
    """Directional trade signal generated from aggregated UW signals.

    Attributes:
        signal_id: Unique identifier.
        direction: Bullish or bearish crypto bias.
        confidence: Aggregated confidence score (0.0 to 1.0).
        contributing_signals: Individual scored signals that contributed.
        recommended_market_bias: Which Polymarket side to favor.
        arb_edge_boost: Additional edge from combining with arbitrage.
        timestamp: Generation time.
    """

    signal_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    direction: SignalDirection = SignalDirection.NEUTRAL
    confidence: float = 0.0
    contributing_signals: list[SignalScore] = field(default_factory=list)
    recommended_market_bias: str = ""  # "YES" or "NO" for crypto-up markets
    arb_edge_boost: float = 0.0
    timestamp: float = field(default_factory=time.time)

    @property
    def is_actionable(self) -> bool:
        """Whether confidence meets minimum threshold for trading."""
        return self.confidence > 0.0  # Caller checks against their own threshold

    @property
    def total_signal_count(self) -> int:
        return len(self.contributing_signals)


class SignalTrader:
    """Generates directional trade signals from Unusual Whales data.

    Consumes raw UW signals, scores them individually, aggregates into
    a directional bias, and generates trade signals when confidence
    exceeds the configured threshold.

    Args:
        confidence_threshold: Minimum confidence to generate a trade signal (0.0-1.0).
        recency_decay_lambda: Decay rate for signal age (higher = faster decay).
        signal_window_hours: Only consider signals within this time window.
        max_signal_history: Maximum raw signals to retain.
        crypto_tickers: Set of crypto-correlated stock tickers.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.3,
        recency_decay_lambda: float = 0.1,
        signal_window_hours: float = 24.0,
        max_signal_history: int = 5000,
        crypto_tickers: set[str] | None = None,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.recency_decay_lambda = recency_decay_lambda
        self.signal_window_hours = signal_window_hours
        self.crypto_tickers = crypto_tickers or CRYPTO_CORRELATED_TICKERS

        # Raw signal history
        self._signals: deque[UWSignal] = deque(maxlen=max_signal_history)

        # Scored signals cache
        self._scored: list[SignalScore] = []

        # Stats
        self._total_received: int = 0
        self._total_crypto_relevant: int = 0
        self._total_trade_signals: int = 0

    async def ingest_signal(self, signal: UWSignal) -> SignalScore | None:
        """Ingest a raw signal from Unusual Whales and score it.

        Only processes signals for crypto-correlated tickers.

        Args:
            signal: Raw UW signal.

        Returns:
            SignalScore if the signal is crypto-relevant, None otherwise.
        """
        self._total_received += 1

        if signal.ticker.upper() not in self.crypto_tickers:
            return None

        self._total_crypto_relevant += 1
        self._signals.append(signal)

        scored = self._score_signal(signal)
        self._scored.append(scored)

        logger.info(
            "Signal scored: %s %s %s score=%.4f",
            signal.ticker,
            signal.signal_type.value,
            signal.direction.value,
            scored.score,
        )

        return scored

    async def ingest_options_flow(
        self,
        ticker: str,
        sentiment: str,
        volume_usd: float,
        avg_volume_usd: float = 1_000_000.0,
        details: dict[str, Any] | None = None,
    ) -> SignalScore | None:
        """Convenience method to ingest an options flow signal.

        Args:
            ticker: Stock ticker.
            sentiment: "bullish" or "bearish".
            volume_usd: Dollar volume of the flow.
            avg_volume_usd: Average volume for comparison.
            details: Additional details.

        Returns:
            SignalScore if crypto-relevant.
        """
        direction = (
            SignalDirection.BULLISH if sentiment.lower() == "bullish"
            else SignalDirection.BEARISH if sentiment.lower() == "bearish"
            else SignalDirection.NEUTRAL
        )
        signal = UWSignal(
            signal_type=SignalType.OPTIONS_FLOW,
            ticker=ticker.upper(),
            direction=direction,
            volume_usd=volume_usd,
            avg_volume_usd=avg_volume_usd,
            details=details or {},
        )
        return await self.ingest_signal(signal)

    async def ingest_dark_pool(
        self,
        ticker: str,
        side: str,
        volume_usd: float,
        avg_volume_usd: float = 1_000_000.0,
        details: dict[str, Any] | None = None,
    ) -> SignalScore | None:
        """Convenience method to ingest a dark pool print signal.

        Args:
            ticker: Stock ticker.
            side: "buy" or "sell" side of the print.
            volume_usd: Dollar volume.
            avg_volume_usd: Average volume for comparison.
            details: Additional details.

        Returns:
            SignalScore if crypto-relevant.
        """
        direction = (
            SignalDirection.BULLISH if side.lower() == "buy"
            else SignalDirection.BEARISH if side.lower() == "sell"
            else SignalDirection.NEUTRAL
        )
        signal = UWSignal(
            signal_type=SignalType.DARK_POOL,
            ticker=ticker.upper(),
            direction=direction,
            volume_usd=volume_usd,
            avg_volume_usd=avg_volume_usd,
            details=details or {},
        )
        return await self.ingest_signal(signal)

    async def ingest_congress_trade(
        self,
        ticker: str,
        action: str,
        volume_usd: float,
        details: dict[str, Any] | None = None,
    ) -> SignalScore | None:
        """Convenience method to ingest a congressional trade signal.

        Args:
            ticker: Stock ticker.
            action: "purchase" or "sale".
            volume_usd: Estimated dollar volume.
            details: Additional details (member, committee, etc.).

        Returns:
            SignalScore if crypto-relevant.
        """
        direction = (
            SignalDirection.BULLISH if action.lower() in ("purchase", "buy")
            else SignalDirection.BEARISH if action.lower() in ("sale", "sell")
            else SignalDirection.NEUTRAL
        )
        signal = UWSignal(
            signal_type=SignalType.CONGRESS,
            ticker=ticker.upper(),
            direction=direction,
            volume_usd=volume_usd,
            avg_volume_usd=1_000_000.0,
            details=details or {},
        )
        return await self.ingest_signal(signal)

    async def generate_trade_signal(
        self,
        arb_edge: float = 0.0,
    ) -> TradeSignal | None:
        """Aggregate recent scored signals into a directional trade signal.

        Combines all crypto-relevant signals within the time window,
        aggregates their scores, and generates a trade signal if
        confidence exceeds the threshold.

        Aggregation Formula:
            raw_confidence = sum(signed_scores) / max_possible_score
            confidence = clamp(abs(raw_confidence), 0.0, 1.0)
            direction = BULLISH if raw_confidence > 0 else BEARISH

        Args:
            arb_edge: Additional arbitrage edge to combine with signal.

        Returns:
            TradeSignal if confidence exceeds threshold, None otherwise.
        """
        now = time.time()
        window_seconds = self.signal_window_hours * 3600
        cutoff = now - window_seconds

        # Filter to recent scored signals
        recent = [s for s in self._scored if s.signal.timestamp >= cutoff]

        if not recent:
            return None

        # Aggregate scores (signed: positive = bullish, negative = bearish)
        total_score = sum(s.score for s in recent)

        # Normalize by number of signal types to prevent flooding
        max_possible = len(SignalType) * 1.0  # max score per type = 1.0
        raw_confidence = total_score / max_possible

        confidence = min(abs(raw_confidence), 1.0)
        direction = (
            SignalDirection.BULLISH if raw_confidence > 0
            else SignalDirection.BEARISH if raw_confidence < 0
            else SignalDirection.NEUTRAL
        )

        # Boost confidence if arbitrage edge aligns
        arb_boost = 0.0
        if arb_edge > 0:
            arb_boost = min(arb_edge * 2.0, 0.2)  # Cap boost at 20%
            confidence = min(confidence + arb_boost, 1.0)

        if confidence < self.confidence_threshold:
            return None

        # For crypto-UP markets: BULLISH → favor YES, BEARISH → favor NO
        market_bias = "YES" if direction == SignalDirection.BULLISH else "NO"

        trade_signal = TradeSignal(
            direction=direction,
            confidence=confidence,
            contributing_signals=recent,
            recommended_market_bias=market_bias,
            arb_edge_boost=arb_boost,
        )

        self._total_trade_signals += 1

        logger.info(
            "Trade signal: %s confidence=%.4f bias=%s signals=%d arb_boost=%.4f",
            direction.value,
            confidence,
            market_bias,
            len(recent),
            arb_boost,
        )

        return trade_signal

    def _score_signal(self, signal: UWSignal) -> SignalScore:
        """Score an individual signal.

        Scoring Formula:
            score = direction_sign * base_weight * magnitude_mult * recency_factor

            direction_sign: +1 for bullish, -1 for bearish, 0 for neutral
            base_weight: From SIGNAL_WEIGHTS lookup table
            magnitude_mult: min(volume_usd / avg_volume_usd, 3.0)
                            Capped at 3x to prevent single-signal domination
            recency_factor: exp(-lambda * hours_since_signal)
                            Exponential decay — recent signals count more

        Args:
            signal: The UW signal to score.

        Returns:
            SignalScore with computed components.
        """
        # Direction sign
        if signal.direction == SignalDirection.BULLISH:
            direction_sign = 1.0
        elif signal.direction == SignalDirection.BEARISH:
            direction_sign = -1.0
        else:
            direction_sign = 0.0

        # Base weight from signal type
        base_weight = SIGNAL_WEIGHTS.get(signal.signal_type, 0.1)

        # Magnitude multiplier: how unusual is this volume?
        if signal.avg_volume_usd > 0:
            magnitude = min(signal.volume_usd / signal.avg_volume_usd, 3.0)
        else:
            magnitude = 1.0

        # Recency decay: exponential with configurable lambda
        hours_ago = (time.time() - signal.timestamp) / 3600
        recency = math.exp(-self.recency_decay_lambda * hours_ago)

        score = direction_sign * base_weight * magnitude * recency

        return SignalScore(
            signal=signal,
            base_weight=base_weight,
            magnitude_multiplier=magnitude,
            recency_factor=recency,
            score=score,
        )

    def clear_old_signals(self) -> int:
        """Remove signals outside the active window.

        Returns:
            Number of signals removed.
        """
        cutoff = time.time() - (self.signal_window_hours * 3600)
        before = len(self._scored)
        self._scored = [s for s in self._scored if s.signal.timestamp >= cutoff]
        removed = before - len(self._scored)
        if removed > 0:
            logger.debug("Cleared %d old scored signals", removed)
        return removed

    @property
    def current_bias(self) -> tuple[SignalDirection, float]:
        """Return current aggregated directional bias without threshold check.

        Returns:
            Tuple of (direction, confidence).
        """
        now = time.time()
        cutoff = now - (self.signal_window_hours * 3600)
        recent = [s for s in self._scored if s.signal.timestamp >= cutoff]

        if not recent:
            return SignalDirection.NEUTRAL, 0.0

        total = sum(s.score for s in recent)
        max_possible = len(SignalType) * 1.0
        raw_conf = total / max_possible
        confidence = min(abs(raw_conf), 1.0)

        if raw_conf > 0:
            return SignalDirection.BULLISH, confidence
        elif raw_conf < 0:
            return SignalDirection.BEARISH, confidence
        return SignalDirection.NEUTRAL, 0.0

    @property
    def stats(self) -> dict[str, Any]:
        """Return trader statistics."""
        direction, confidence = self.current_bias
        return {
            "total_signals_received": self._total_received,
            "crypto_relevant_signals": self._total_crypto_relevant,
            "trade_signals_generated": self._total_trade_signals,
            "current_bias": direction.value,
            "current_confidence": confidence,
            "active_scored_signals": len(self._scored),
        }
