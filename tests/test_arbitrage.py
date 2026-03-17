"""Tests for arbitrage detection logic."""

from __future__ import annotations

import pytest

from src.strategy.arbitrage import ArbitrageDetector, ArbitrageSignal
from src.config import Config


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cfg() -> Config:
    cfg = Config()
    cfg.strategy.min_edge = 0.02  # 2%
    cfg.risk.kelly_fraction = 0.25
    cfg.strategy.max_position_size_usd = 1000.0
    return cfg


@pytest.fixture
def detector(cfg: Config) -> ArbitrageDetector:
    return ArbitrageDetector(cfg)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_orderbook(yes_best_ask: float, no_best_ask: float) -> dict:
    """Build a minimal orderbook dict for the detector."""
    return {
        "market_001": {
            "market_id": "market_001",
            "slug": "will-btc-reach-100k",
            "yes_token_id": "yes_001",
            "no_token_id": "no_001",
            "yes_best_ask": yes_best_ask,
            "no_best_ask": no_best_ask,
            "yes_best_bid": yes_best_ask - 0.01,
            "no_best_bid": no_best_ask - 0.01,
        }
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestArbitrageDetection:
    """Test suite for the ArbitrageDetector.scan_orderbooks method."""

    def test_detects_arbitrage_when_sum_below_one(self, detector: ArbitrageDetector) -> None:
        """YES=0.45 + NO=0.50 = 0.95 → 5% edge, should be detected."""
        orderbooks = _make_orderbook(0.45, 0.50)
        opps = detector.scan_orderbooks(orderbooks)
        assert len(opps) == 1
        opp = opps[0]
        assert opp.market_id == "market_001"
        assert abs(opp.edge - 0.05) < 1e-6
        assert opp.yes_price == 0.45
        assert opp.no_price == 0.50

    def test_no_arbitrage_when_sum_equals_one(self, detector: ArbitrageDetector) -> None:
        """YES=0.50 + NO=0.50 = 1.00 → no edge."""
        orderbooks = _make_orderbook(0.50, 0.50)
        opps = detector.scan_orderbooks(orderbooks)
        assert len(opps) == 0

    def test_no_arbitrage_when_sum_above_one(self, detector: ArbitrageDetector) -> None:
        """YES=0.55 + NO=0.50 = 1.05 → overpriced, no arb."""
        orderbooks = _make_orderbook(0.55, 0.50)
        opps = detector.scan_orderbooks(orderbooks)
        assert len(opps) == 0

    def test_ignores_edge_below_minimum(self, detector: ArbitrageDetector) -> None:
        """YES=0.49 + NO=0.50 = 0.99 → 1% edge, below 2% min."""
        orderbooks = _make_orderbook(0.49, 0.50)
        opps = detector.scan_orderbooks(orderbooks)
        assert len(opps) == 0

    def test_detects_large_edge(self, detector: ArbitrageDetector) -> None:
        """YES=0.40 + NO=0.50 = 0.90 → 10% edge."""
        orderbooks = _make_orderbook(0.40, 0.50)
        opps = detector.scan_orderbooks(orderbooks)
        assert len(opps) == 1
        assert opps[0].edge > 0.09  # ~10%

    def test_recommended_size_respects_max(self, detector: ArbitrageDetector) -> None:
        """Recommended size should never exceed max_position_size_usd."""
        orderbooks = _make_orderbook(0.30, 0.30)  # 40% edge
        opps = detector.scan_orderbooks(orderbooks)
        assert len(opps) == 1
        assert opps[0].recommended_size_usd <= 1000.0

    def test_multiple_markets_sorted_by_edge(self, detector: ArbitrageDetector) -> None:
        """When multiple arbs exist they should be sorted by edge descending."""
        orderbooks = {
            "m1": {
                "market_id": "m1",
                "slug": "market-1",
                "yes_token_id": "y1",
                "no_token_id": "n1",
                "yes_best_ask": 0.45,
                "no_best_ask": 0.50,
                "yes_best_bid": 0.44,
                "no_best_bid": 0.49,
            },
            "m2": {
                "market_id": "m2",
                "slug": "market-2",
                "yes_token_id": "y2",
                "no_token_id": "n2",
                "yes_best_ask": 0.40,
                "no_best_ask": 0.45,
                "yes_best_bid": 0.39,
                "no_best_bid": 0.44,
            },
        }
        opps = detector.scan_orderbooks(orderbooks)
        assert len(opps) == 2
        assert opps[0].edge >= opps[1].edge

    def test_empty_orderbook_returns_no_opps(self, detector: ArbitrageDetector) -> None:
        opps = detector.scan_orderbooks({})
        assert opps == []


class TestArbitrageSignal:
    """Test the ArbitrageSignal dataclass."""

    def test_edge_calculation(self) -> None:
        sig = ArbitrageSignal(
            market_id="m1",
            market_slug="test-market",
            yes_token_id="y1",
            no_token_id="n1",
            yes_price=0.45,
            no_price=0.50,
            edge=0.05,
            recommended_size_usd=100.0,
        )
        assert sig.edge == pytest.approx(0.05)
        assert sig.yes_price + sig.no_price == pytest.approx(0.95)
