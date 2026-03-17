"""Tests for risk management: Kelly criterion, VPIN, VaR, and RiskManager."""

from __future__ import annotations

import math

import pytest

from src.config import Config
from src.risk.kelly import kelly_size
from src.risk.manager import PositionInfo, RiskManager
from src.risk.var import value_at_risk
from src.risk.vpin import calculate_vpin


# ---------------------------------------------------------------------------
# Kelly Criterion
# ---------------------------------------------------------------------------


class TestKelly:
    """Test kelly_size function."""

    def test_even_money_50pct_win(self) -> None:
        """50% win rate at even odds → full Kelly = 0, quarter Kelly = 0."""
        result = kelly_size(win_prob=0.5, odds=1.0, fraction=0.25)
        assert result == 0.0

    def test_60pct_win_even_odds(self) -> None:
        """60% win at even money → full Kelly = 0.2, quarter = 0.05."""
        result = kelly_size(win_prob=0.6, odds=1.0, fraction=0.25)
        assert result == pytest.approx(0.05)

    def test_high_edge(self) -> None:
        """90% win at even money → full Kelly = 0.8, quarter = 0.2."""
        result = kelly_size(win_prob=0.9, odds=1.0, fraction=0.25)
        assert result == pytest.approx(0.2)

    def test_negative_edge_returns_zero(self) -> None:
        """30% win at even money → negative Kelly → returns 0."""
        result = kelly_size(win_prob=0.3, odds=1.0, fraction=0.25)
        assert result == 0.0

    def test_zero_win_prob(self) -> None:
        result = kelly_size(win_prob=0.0, odds=1.0, fraction=0.25)
        assert result == 0.0

    def test_full_kelly(self) -> None:
        result = kelly_size(win_prob=0.6, odds=1.0, fraction=1.0)
        assert result == pytest.approx(0.2)

    def test_invalid_odds_zero(self) -> None:
        result = kelly_size(win_prob=0.6, odds=0.0, fraction=0.25)
        assert result == 0.0

    def test_high_odds(self) -> None:
        """70% win at 2:1 odds → generous Kelly."""
        result = kelly_size(win_prob=0.7, odds=2.0, fraction=0.25)
        assert result > 0.0


# ---------------------------------------------------------------------------
# VPIN
# ---------------------------------------------------------------------------


class TestVPIN:
    """Test the VPIN calculation."""

    def test_balanced_volume(self) -> None:
        """Equal buy and sell → VPIN = 0."""
        assert calculate_vpin(1000, 1000) == 0.0

    def test_all_buy(self) -> None:
        """All buy volume → VPIN = 1.0."""
        assert calculate_vpin(1000, 0) == 1.0

    def test_all_sell(self) -> None:
        """All sell volume → VPIN = 1.0."""
        assert calculate_vpin(0, 1000) == 1.0

    def test_no_volume(self) -> None:
        """No volume → VPIN = 0."""
        assert calculate_vpin(0, 0) == 0.0

    def test_moderate_imbalance(self) -> None:
        """700 buy, 300 sell → VPIN = 0.4."""
        assert calculate_vpin(700, 300) == pytest.approx(0.4)

    def test_high_toxicity(self) -> None:
        """900 buy, 100 sell → VPIN = 0.8."""
        assert calculate_vpin(900, 100) == pytest.approx(0.8)


# ---------------------------------------------------------------------------
# VaR
# ---------------------------------------------------------------------------


class TestVaR:
    """Test parametric Value-at-Risk."""

    def test_basic_var(self) -> None:
        """$10,000 portfolio, 25% vol, 95% confidence, 1 day."""
        var = value_at_risk(10000, 0.25, confidence=0.95, days=1)
        assert var > 0
        # Rough check: z=1.645, 10000 * 1.645 * 0.25 * sqrt(1/252) ≈ 259
        assert 200 < var < 350

    def test_zero_portfolio(self) -> None:
        assert value_at_risk(0, 0.25) == 0.0

    def test_zero_volatility(self) -> None:
        assert value_at_risk(10000, 0) == 0.0

    def test_longer_horizon(self) -> None:
        """VaR should increase with horizon."""
        var_1d = value_at_risk(10000, 0.25, days=1)
        var_5d = value_at_risk(10000, 0.25, days=5)
        assert var_5d > var_1d

    def test_higher_confidence(self) -> None:
        """99% confidence → larger VaR than 95%."""
        var_95 = value_at_risk(10000, 0.25, confidence=0.95)
        var_99 = value_at_risk(10000, 0.25, confidence=0.99)
        assert var_99 > var_95


# ---------------------------------------------------------------------------
# RiskManager
# ---------------------------------------------------------------------------


class TestRiskManager:
    """Test the integrated RiskManager."""

    @pytest.fixture
    def cfg(self) -> Config:
        cfg = Config()
        cfg.risk.max_open_positions = 3
        cfg.risk.max_drawdown_pct = 0.05
        cfg.risk.vpin_threshold = 0.6
        cfg.risk.max_total_exposure_usd = 5000.0
        cfg.risk.kelly_fraction = 0.25
        cfg.strategy.max_position_size_usd = 1000.0
        cfg.strategy.max_daily_volume = 10000.0
        return cfg

    @pytest.fixture
    def rm(self, cfg: Config) -> RiskManager:
        rm = RiskManager(cfg)
        rm.update_equity(10000.0)
        return rm

    def test_allows_trade_within_limits(self, rm: RiskManager) -> None:
        check = rm.check_trade("market_1", 500.0)
        assert check.allowed is True

    def test_blocks_when_max_positions_reached(self, rm: RiskManager) -> None:
        rm.state.open_positions = [
            PositionInfo("m1", 100, 0.5, 0.5),
            PositionInfo("m2", 100, 0.5, 0.5),
            PositionInfo("m3", 100, 0.5, 0.5),
        ]
        check = rm.check_trade("m4", 100.0)
        assert check.allowed is False
        assert "positions" in check.reason.lower()

    def test_blocks_when_position_size_exceeded(self, rm: RiskManager) -> None:
        rm.state.open_positions = [PositionInfo("m1", 900, 0.5, 0.5)]
        check = rm.check_trade("m1", 200.0)
        assert check.allowed is False

    def test_blocks_when_total_exposure_exceeded(self, rm: RiskManager) -> None:
        rm.state.open_positions = [PositionInfo("m1", 4500, 0.5, 0.5)]
        check = rm.check_trade("m2", 600.0)
        assert check.allowed is False

    def test_blocks_when_drawdown_exceeded(self, rm: RiskManager) -> None:
        rm.state.peak_equity = 10000.0
        rm.state.current_equity = 9400.0  # 6% drawdown > 5% limit
        check = rm.check_trade("m1", 100.0)
        assert check.allowed is False
        assert "drawdown" in check.reason.lower()

    def test_blocks_when_vpin_high(self, rm: RiskManager) -> None:
        rm.state.buy_volume = 900
        rm.state.sell_volume = 100  # VPIN = 0.8
        check = rm.check_trade("m1", 100.0)
        assert check.allowed is False
        assert "vpin" in check.reason.lower()

    def test_record_fill_updates_volume(self, rm: RiskManager) -> None:
        rm.record_fill("BUY", 500.0)
        assert rm.state.daily_volume == 500.0
        assert rm.state.buy_volume == 500.0

    def test_reset_daily(self, rm: RiskManager) -> None:
        rm.record_fill("BUY", 500.0)
        rm.reset_daily()
        assert rm.state.daily_volume == 0.0

    def test_optimal_size(self, rm: RiskManager) -> None:
        size = rm.optimal_size(win_prob=0.7, odds=1.5)
        assert size > 0
        assert size <= 1000.0  # max_position_size_usd
