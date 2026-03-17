"""Signal generation from Unusual Whales data.

Converts raw UW API responses into actionable trading signals with
confidence scores for the Polymarket strategy layer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.constants import CRYPTO_CORRELATED_TICKERS, Direction

logger = logging.getLogger(__name__)


class SignalType(str, Enum):
    BULLISH_FLOW = "BULLISH_FLOW"
    BEARISH_FLOW = "BEARISH_FLOW"
    DARK_POOL_BUY = "DARK_POOL_BUY"
    DARK_POOL_SELL = "DARK_POOL_SELL"
    CONGRESS_BUY = "CONGRESS_BUY"
    CONGRESS_SELL = "CONGRESS_SELL"
    INSIDER_BUY = "INSIDER_BUY"
    INSIDER_SELL = "INSIDER_SELL"


# Default weights for each signal type when computing composite scores.
DEFAULT_SIGNAL_WEIGHTS: dict[SignalType, float] = {
    SignalType.BULLISH_FLOW: 0.30,
    SignalType.BEARISH_FLOW: 0.30,
    SignalType.DARK_POOL_BUY: 0.20,
    SignalType.DARK_POOL_SELL: 0.20,
    SignalType.CONGRESS_BUY: 0.15,
    SignalType.CONGRESS_SELL: 0.15,
    SignalType.INSIDER_BUY: 0.10,
    SignalType.INSIDER_SELL: 0.10,
}


@dataclass
class WhaleSignal:
    """A single signal produced from Unusual Whales data."""

    signal_type: SignalType
    ticker: str
    direction: Direction
    confidence: float  # 0.0 – 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.confidence = max(0.0, min(1.0, self.confidence))


class SignalGenerator:
    """Generates WhaleSignal objects from raw Unusual Whales API responses.

    Only emits signals for crypto-correlated tickers and only when
    the computed confidence exceeds *min_confidence*.
    """

    def __init__(
        self,
        min_confidence: float = 0.3,
        weights: dict[SignalType, float] | None = None,
        tickers: list[str] | None = None,
    ):
        self.min_confidence = min_confidence
        self.weights = weights or DEFAULT_SIGNAL_WEIGHTS
        self.tickers = {t.upper() for t in (tickers or CRYPTO_CORRELATED_TICKERS)}

    # ── Options Flow Signals ────────────────────────────────────────

    def signals_from_options_flow(
        self, ticker: str, flow_data: dict[str, Any]
    ) -> list[WhaleSignal]:
        """Analyse options flow for a single ticker and emit signals."""
        ticker = ticker.upper()
        if ticker not in self.tickers:
            return []

        signals: list[WhaleSignal] = []
        data = flow_data.get("data", flow_data)
        if isinstance(data, list):
            items = data
        else:
            items = [data]

        total_call_premium = 0.0
        total_put_premium = 0.0
        total_call_volume = 0
        total_put_volume = 0

        for item in items:
            if not isinstance(item, dict):
                continue
            option_type = str(item.get("option_type", "")).upper()
            premium = float(item.get("premium", 0))
            volume = int(item.get("volume", 0))

            if option_type == "CALL":
                total_call_premium += premium
                total_call_volume += volume
            elif option_type == "PUT":
                total_put_premium += premium
                total_put_volume += volume

        total_premium = total_call_premium + total_put_premium
        if total_premium == 0:
            return signals

        call_ratio = total_call_premium / total_premium
        put_ratio = total_put_premium / total_premium

        # Net premium bias → directional signal
        if call_ratio > 0.6:
            confidence = min(1.0, (call_ratio - 0.5) * 2.0)
            sig = WhaleSignal(
                signal_type=SignalType.BULLISH_FLOW,
                ticker=ticker,
                direction=Direction.UP,
                confidence=confidence,
                metadata={
                    "call_premium": total_call_premium,
                    "put_premium": total_put_premium,
                    "call_ratio": round(call_ratio, 4),
                    "call_volume": total_call_volume,
                    "put_volume": total_put_volume,
                },
            )
            if sig.confidence >= self.min_confidence:
                signals.append(sig)

        elif put_ratio > 0.6:
            confidence = min(1.0, (put_ratio - 0.5) * 2.0)
            sig = WhaleSignal(
                signal_type=SignalType.BEARISH_FLOW,
                ticker=ticker,
                direction=Direction.DOWN,
                confidence=confidence,
                metadata={
                    "call_premium": total_call_premium,
                    "put_premium": total_put_premium,
                    "put_ratio": round(put_ratio, 4),
                    "call_volume": total_call_volume,
                    "put_volume": total_put_volume,
                },
            )
            if sig.confidence >= self.min_confidence:
                signals.append(sig)

        return signals

    # ── Dark Pool Signals ───────────────────────────────────────────

    def signals_from_dark_pool(
        self, dark_pool_data: dict[str, Any]
    ) -> list[WhaleSignal]:
        """Parse recent dark pool transactions for crypto-correlated tickers."""
        signals: list[WhaleSignal] = []
        items = dark_pool_data.get("data", [])
        if not isinstance(items, list):
            return signals

        for tx in items:
            if not isinstance(tx, dict):
                continue
            ticker = str(tx.get("ticker", "")).upper()
            if ticker not in self.tickers:
                continue

            price = float(tx.get("price", 0))
            size = float(tx.get("size", 0))
            notional = price * size

            # Only care about large prints (>$500k notional)
            if notional < 500_000:
                continue

            tracking_type = str(tx.get("tracking_type", "")).upper()
            if tracking_type in ("BUY", "ABOVE_ASK", "AT_ASK"):
                direction = Direction.UP
                sig_type = SignalType.DARK_POOL_BUY
            elif tracking_type in ("SELL", "BELOW_BID", "AT_BID"):
                direction = Direction.DOWN
                sig_type = SignalType.DARK_POOL_SELL
            else:
                continue

            # Confidence scales with notional size ($500k → 0.3, $5M+ → 1.0)
            confidence = min(1.0, 0.3 + (notional - 500_000) / 6_500_000)

            sig = WhaleSignal(
                signal_type=sig_type,
                ticker=ticker,
                direction=direction,
                confidence=confidence,
                metadata={
                    "notional": notional,
                    "price": price,
                    "size": size,
                    "tracking_type": tracking_type,
                },
            )
            if sig.confidence >= self.min_confidence:
                signals.append(sig)

        return signals

    # ── Congressional Trade Signals ─────────────────────────────────

    def signals_from_congress(
        self, congress_data: dict[str, Any]
    ) -> list[WhaleSignal]:
        """Parse congressional trades for crypto-correlated tickers."""
        signals: list[WhaleSignal] = []
        items = congress_data.get("data", [])
        if not isinstance(items, list):
            return signals

        for trade in items:
            if not isinstance(trade, dict):
                continue
            ticker = str(trade.get("ticker", "")).upper()
            if ticker not in self.tickers:
                continue

            tx_type = str(trade.get("transaction_type", "")).upper()
            if "PURCHASE" in tx_type or "BUY" in tx_type:
                direction = Direction.UP
                sig_type = SignalType.CONGRESS_BUY
            elif "SALE" in tx_type or "SELL" in tx_type:
                direction = Direction.DOWN
                sig_type = SignalType.CONGRESS_SELL
            else:
                continue

            # Congress signals get moderate base confidence
            amount_str = str(trade.get("amount", "0"))
            amount = _parse_amount_range(amount_str)
            confidence = min(1.0, 0.4 + amount / 1_000_000)

            sig = WhaleSignal(
                signal_type=sig_type,
                ticker=ticker,
                direction=direction,
                confidence=confidence,
                metadata={
                    "representative": trade.get("representative", ""),
                    "amount": amount_str,
                    "transaction_type": tx_type,
                },
            )
            if sig.confidence >= self.min_confidence:
                signals.append(sig)

        return signals

    # ── Insider Trade Signals ───────────────────────────────────────

    def signals_from_insider(
        self, insider_data: dict[str, Any]
    ) -> list[WhaleSignal]:
        """Parse insider transactions for crypto-correlated tickers."""
        signals: list[WhaleSignal] = []
        items = insider_data.get("data", [])
        if not isinstance(items, list):
            return signals

        for trade in items:
            if not isinstance(trade, dict):
                continue
            ticker = str(trade.get("ticker", "")).upper()
            if ticker not in self.tickers:
                continue

            tx_type = str(trade.get("transaction_type", "")).upper()
            if "PURCHASE" in tx_type or "BUY" in tx_type:
                direction = Direction.UP
                sig_type = SignalType.INSIDER_BUY
            elif "SALE" in tx_type or "SELL" in tx_type:
                direction = Direction.DOWN
                sig_type = SignalType.INSIDER_SELL
            else:
                continue

            value = float(trade.get("value", 0))
            confidence = min(1.0, 0.35 + value / 5_000_000)

            sig = WhaleSignal(
                signal_type=sig_type,
                ticker=ticker,
                direction=direction,
                confidence=confidence,
                metadata={
                    "insider": trade.get("insider_name", ""),
                    "value": value,
                    "transaction_type": tx_type,
                },
            )
            if sig.confidence >= self.min_confidence:
                signals.append(sig)

        return signals

    # ── Composite Score ─────────────────────────────────────────────

    def composite_score(self, signals: list[WhaleSignal]) -> tuple[Direction, float]:
        """Combine multiple signals into a single directional bias and confidence.

        Returns:
            (direction, confidence) where confidence is the weighted average.
        """
        if not signals:
            return Direction.UP, 0.0

        up_score = 0.0
        down_score = 0.0

        for sig in signals:
            weight = self.weights.get(sig.signal_type, 0.1)
            weighted = sig.confidence * weight
            if sig.direction == Direction.UP:
                up_score += weighted
            else:
                down_score += weighted

        total = up_score + down_score
        if total == 0:
            return Direction.UP, 0.0

        if up_score >= down_score:
            return Direction.UP, min(1.0, up_score / max(total, 1e-9))
        else:
            return Direction.DOWN, min(1.0, down_score / max(total, 1e-9))


def _parse_amount_range(amount: str) -> float:
    """Parse congressional amount ranges like '$1,001 - $15,000' into a midpoint."""
    import re

    nums = re.findall(r"[\d,]+", amount.replace(",", ""))
    values = [float(n) for n in nums if n]
    if not values:
        return 0.0
    return sum(values) / len(values)
