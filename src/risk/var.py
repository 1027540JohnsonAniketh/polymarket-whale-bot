"""
Value-at-Risk (VaR) calculator for prediction market portfolios.

Parametric VaR (Variance-Covariance):
    VaR = Portfolio_Value * Z_alpha * sigma * sqrt(T / 252)

    Where:
        Z_alpha = Z-score for confidence level (1.645 for 95%, 2.326 for 99%)
        sigma   = annualized portfolio volatility
        T       = time horizon in trading days

Historical VaR:
    Sort returns ascending, VaR = -(percentile at 1-alpha).
    No distributional assumptions; captures fat tails and skewness.

Prediction Market Notes:
    - Prices bounded [0, 1] with heteroskedastic volatility
    - Binary payoffs: non-normal return distribution
    - Historical VaR may be more appropriate than parametric
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from scipy.stats import norm

logger = logging.getLogger(__name__)

Z_SCORES: dict[float, float] = {
    0.90: 1.282,
    0.95: 1.645,
    0.99: 2.326,
}

TRADING_DAYS_PER_YEAR: int = 252


class VaRMethod(str, Enum):
    PARAMETRIC = "parametric"
    HISTORICAL = "historical"


@dataclass
class VaRResult:
    """Result of a VaR calculation.

    Attributes:
        var_amount: VaR in USD (max expected loss at confidence level).
        var_pct: VaR as percentage of portfolio value.
        confidence: Confidence level used.
        time_horizon_days: Time horizon in days.
        method: Calculation method.
        portfolio_value: Total portfolio value.
        volatility: Portfolio volatility (annualized).
        z_score: Z-score used (parametric).
        n_observations: Number of historical observations.
        component_vars: Per-position VaR breakdown.
    """

    var_amount: float = 0.0
    var_pct: float = 0.0
    confidence: float = 0.95
    time_horizon_days: int = 1
    method: VaRMethod = VaRMethod.PARAMETRIC
    portfolio_value: float = 0.0
    volatility: float = 0.0
    z_score: float = 1.645
    n_observations: int = 0
    component_vars: dict[str, float] = field(default_factory=dict)


@dataclass
class PositionData:
    """Position data for VaR calculation.

    Attributes:
        market_id: Market identifier.
        value_usd: Current position value.
        returns: Historical return observations.
        volatility: Annualized volatility.
    """

    market_id: str = ""
    value_usd: float = 0.0
    returns: list[float] = field(default_factory=list)
    volatility: float = 0.0


class VaRCalculator:
    """Calculates VaR using parametric or historical methods.

    Args:
        confidence: Default confidence level (0.90, 0.95, or 0.99).
        time_horizon_days: Default time horizon in trading days.
        method: Default calculation method.
        trading_days_per_year: Annualization convention.
    """

    def __init__(
        self,
        confidence: float = 0.95,
        time_horizon_days: int = 1,
        method: VaRMethod = VaRMethod.PARAMETRIC,
        trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
    ) -> None:
        if confidence not in (0.90, 0.95, 0.99):
            raise ValueError(f"confidence must be 0.90, 0.95, or 0.99, got {confidence}")
        self.confidence = confidence
        self.time_horizon_days = time_horizon_days
        self.method = method
        self.trading_days_per_year = trading_days_per_year

    def parametric_var(
        self,
        portfolio_value: float,
        volatility: float,
        confidence: float | None = None,
        time_horizon_days: int | None = None,
    ) -> VaRResult:
        """Parametric VaR = Portfolio * Z * sigma * sqrt(T/252).

        Args:
            portfolio_value: Portfolio value in USD.
            volatility: Annualized volatility.
            confidence: Override confidence level.
            time_horizon_days: Override time horizon.

        Returns:
            VaRResult with parametric estimate.
        """
        conf = confidence or self.confidence
        horizon = time_horizon_days or self.time_horizon_days

        z = Z_SCORES.get(conf)
        if z is None:
            z = float(norm.ppf(conf))

        time_factor = math.sqrt(horizon / self.trading_days_per_year)
        var_amount = portfolio_value * z * volatility * time_factor
        var_pct = (var_amount / portfolio_value * 100) if portfolio_value > 0 else 0.0

        return VaRResult(
            var_amount=var_amount,
            var_pct=var_pct,
            confidence=conf,
            time_horizon_days=horizon,
            method=VaRMethod.PARAMETRIC,
            portfolio_value=portfolio_value,
            volatility=volatility,
            z_score=z,
        )

    def historical_var(
        self,
        portfolio_value: float,
        returns: list[float],
        confidence: float | None = None,
        time_horizon_days: int | None = None,
    ) -> VaRResult:
        """Historical VaR from realized returns.

        VaR = |percentile(returns, 1-conf)| * portfolio * sqrt(T).

        Args:
            portfolio_value: Portfolio value in USD.
            returns: Historical returns (decimals).
            confidence: Override confidence level.
            time_horizon_days: Override time horizon.

        Returns:
            VaRResult with historical estimate.
        """
        conf = confidence or self.confidence
        horizon = time_horizon_days or self.time_horizon_days

        if not returns:
            return VaRResult(
                confidence=conf, time_horizon_days=horizon,
                method=VaRMethod.HISTORICAL, portfolio_value=portfolio_value,
            )

        arr = np.array(returns, dtype=np.float64)
        pctile = (1.0 - conf) * 100
        var_return = float(np.percentile(arr, pctile))

        time_scale = math.sqrt(horizon) if horizon > 1 else 1.0
        var_amount = abs(var_return) * portfolio_value * time_scale

        vol = float(np.std(arr)) * math.sqrt(self.trading_days_per_year)
        var_pct = (var_amount / portfolio_value * 100) if portfolio_value > 0 else 0.0

        return VaRResult(
            var_amount=var_amount,
            var_pct=var_pct,
            confidence=conf,
            time_horizon_days=horizon,
            method=VaRMethod.HISTORICAL,
            portfolio_value=portfolio_value,
            volatility=vol,
            n_observations=len(returns),
        )

    def portfolio_var(
        self,
        positions: list[PositionData],
        confidence: float | None = None,
        time_horizon_days: int | None = None,
    ) -> VaRResult:
        """Portfolio-level VaR with per-position breakdown.

        Parametric: assumes independence, VaR = sqrt(sum(VaR_i^2)).
        Historical: sums individual VaRs (conservative upper bound).

        Args:
            positions: Position data for each holding.
            confidence: Override confidence level.
            time_horizon_days: Override time horizon.

        Returns:
            VaRResult with portfolio VaR and component breakdown.
        """
        conf = confidence or self.confidence
        horizon = time_horizon_days or self.time_horizon_days

        if not positions:
            return VaRResult(confidence=conf, time_horizon_days=horizon, method=self.method)

        total_value = sum(p.value_usd for p in positions)
        component_vars: dict[str, float] = {}

        if self.method == VaRMethod.HISTORICAL:
            position_vars: list[float] = []
            for pos in positions:
                if pos.returns:
                    r = self.historical_var(pos.value_usd, pos.returns, conf, horizon)
                elif pos.volatility > 0:
                    r = self.parametric_var(pos.value_usd, pos.volatility, conf, horizon)
                else:
                    continue
                component_vars[pos.market_id] = r.var_amount
                position_vars.append(r.var_amount)

            portfolio_var_val = sum(position_vars)
            all_rets = [r for p in positions for r in p.returns]
            portfolio_vol = (
                float(np.std(all_rets)) * math.sqrt(self.trading_days_per_year)
                if all_rets else 0.0
            )
        else:
            position_vars_sq: list[float] = []
            for pos in positions:
                if pos.volatility > 0:
                    pvar = self.parametric_var(pos.value_usd, pos.volatility, conf, horizon)
                    component_vars[pos.market_id] = pvar.var_amount
                    position_vars_sq.append(pvar.var_amount ** 2)

            portfolio_var_val = math.sqrt(sum(position_vars_sq)) if position_vars_sq else 0.0
            portfolio_vol = (
                sum((p.value_usd / total_value) * p.volatility for p in positions if p.volatility > 0)
                if total_value > 0 else 0.0
            )

        var_pct = (portfolio_var_val / total_value * 100) if total_value > 0 else 0.0

        return VaRResult(
            var_amount=portfolio_var_val,
            var_pct=var_pct,
            confidence=conf,
            time_horizon_days=horizon,
            method=self.method,
            portfolio_value=total_value,
            volatility=portfolio_vol,
            z_score=Z_SCORES.get(conf, float(norm.ppf(conf))),
            n_observations=sum(len(p.returns) for p in positions),
            component_vars=component_vars,
        )

    def compute_volatility(self, returns: list[float], annualize: bool = True) -> float:
        """Compute volatility from return series.

        Args:
            returns: Periodic returns as decimals.
            annualize: Whether to annualize.

        Returns:
            Standard deviation, optionally annualized.
        """
        if len(returns) < 2:
            return 0.0
        arr = np.array(returns, dtype=np.float64)
        vol = float(np.std(arr, ddof=1))
        if annualize:
            vol *= math.sqrt(self.trading_days_per_year)
        return vol

    @staticmethod
    def returns_from_prices(prices: list[float]) -> list[float]:
        """Compute log returns: r_t = ln(P_t / P_{t-1}).

        Args:
            prices: Chronological price series.

        Returns:
            Log returns (length = len(prices) - 1).
        """
        if len(prices) < 2:
            return []
        returns: list[float] = []
        for i in range(1, len(prices)):
            if prices[i - 1] > 0 and prices[i] > 0:
                returns.append(math.log(prices[i] / prices[i - 1]))
        return returns


def value_at_risk(
    portfolio_value: float,
    volatility: float,
    confidence: float = 0.95,
    days: int = 1,
) -> float:
    """Standalone parametric VaR calculation.

    VaR = Portfolio * Z_alpha * sigma * sqrt(T / 252)

    Args:
        portfolio_value: Portfolio value in USD.
        volatility: Annualized volatility.
        confidence: Confidence level (e.g. 0.95, 0.99).
        days: Time horizon in trading days.

    Returns:
        VaR amount in USD.
    """
    if portfolio_value <= 0 or volatility <= 0:
        return 0.0

    z = Z_SCORES.get(confidence)
    if z is None:
        z = float(norm.ppf(confidence))

    time_factor = math.sqrt(days / TRADING_DAYS_PER_YEAR)
    return portfolio_value * z * volatility * time_factor
