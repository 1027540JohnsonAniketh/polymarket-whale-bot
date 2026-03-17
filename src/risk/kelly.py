"""
Kelly criterion position sizing for Polymarket trades.

Standard Kelly Formula:
    f* = (p * b - q) / b

    Where:
        f* = optimal fraction of capital to bet
        p  = probability of winning
        q  = probability of losing (1 - p)
        b  = odds received on the bet (net payout per dollar wagered)

For prediction markets:
    - Buying YES at price P: b = (1-P)/P, win if resolves YES
    - Buying NO at price P:  b = (1-P)/P, win if resolves NO
    - Selling YES at price P: b = P/(1-P), win if resolves NO

Empirical Kelly with Uncertainty Adjustment:
    f_empirical = f_kelly * (1 - CV_edge)
    CV_edge = std(edge_samples) / mean(edge_samples)

Quarter-Kelly (default):
    f = 0.25 * f* → ~75% of growth rate, ~50% of drawdown vs full Kelly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class KellyResult:
    """Result of Kelly criterion calculation.

    Attributes:
        full_kelly: Full Kelly fraction (aggressive).
        fractional_kelly: Adjusted Kelly fraction (conservative).
        position_size_usd: Recommended position size in dollars.
        fraction_used: The Kelly fraction multiplier applied.
        edge: The edge used in calculation.
        win_probability: Estimated win probability.
        odds: The odds (b) used in calculation.
        expected_value: Expected value per dollar wagered.
        uncertainty_adjustment: Discount applied for edge uncertainty.
    """

    full_kelly: float = 0.0
    fractional_kelly: float = 0.0
    position_size_usd: float = 0.0
    fraction_used: float = 0.25
    edge: float = 0.0
    win_probability: float = 0.0
    odds: float = 0.0
    expected_value: float = 0.0
    uncertainty_adjustment: float = 1.0


class KellyCriterion:
    """Kelly criterion position sizing calculator.

    Supports standard Kelly, empirical Kelly with uncertainty adjustment,
    and Monte Carlo simulation for edge uncertainty estimation.

    Args:
        fraction: Kelly fraction to apply (default 0.25 = quarter Kelly).
        max_position_pct: Maximum position as fraction of bankroll.
        min_edge: Minimum edge required for non-zero recommendation.
        bankroll: Current bankroll in USD.
    """

    def __init__(
        self,
        fraction: float = 0.25,
        max_position_pct: float = 0.10,
        min_edge: float = 0.005,
        bankroll: float = 10000.0,
    ) -> None:
        if not 0 < fraction <= 1.0:
            raise ValueError(f"fraction must be in (0, 1.0], got {fraction}")
        self.fraction = fraction
        self.max_position_pct = max_position_pct
        self.min_edge = min_edge
        self.bankroll = bankroll

    def kelly_size(self, win_prob: float, odds: float) -> KellyResult:
        """Calculate Kelly criterion position size.

        Formula: f* = (p * b - q) / b

        Args:
            win_prob: Probability of winning (0.0 to 1.0).
            odds: Net payout ratio (e.g., 2.0 = win $2 per $1 bet).

        Returns:
            KellyResult with sizing recommendation.
        """
        if win_prob <= 0 or win_prob >= 1.0 or odds <= 0:
            return KellyResult(fraction_used=self.fraction)

        q = 1.0 - win_prob
        full_kelly = (win_prob * odds - q) / odds
        edge = win_prob * odds - q

        if full_kelly <= 0 or edge < self.min_edge:
            return KellyResult(
                full_kelly=max(0, full_kelly),
                edge=edge,
                win_probability=win_prob,
                odds=odds,
                expected_value=edge,
                fraction_used=self.fraction,
            )

        fractional = min(full_kelly * self.fraction, self.max_position_pct)

        return KellyResult(
            full_kelly=full_kelly,
            fractional_kelly=fractional,
            position_size_usd=fractional * self.bankroll,
            fraction_used=self.fraction,
            edge=edge,
            win_probability=win_prob,
            odds=odds,
            expected_value=edge,
        )

    def kelly_from_price(
        self,
        market_price: float,
        estimated_true_prob: float,
    ) -> KellyResult:
        """Kelly size for buying YES at price P when true prob is p_true.

        Odds b = (1 - P) / P, Edge = p_true - P.

        Args:
            market_price: Current market price (cost per token).
            estimated_true_prob: Our estimate of true probability.

        Returns:
            KellyResult with sizing recommendation.
        """
        if market_price <= 0 or market_price >= 1.0:
            return KellyResult(fraction_used=self.fraction)

        odds = (1.0 - market_price) / market_price
        return self.kelly_size(win_prob=estimated_true_prob, odds=odds)

    def kelly_for_arbitrage(
        self,
        yes_price: float,
        no_price: float,
    ) -> KellyResult:
        """Kelly size for guaranteed arb (YES+NO < $1).

        Total cost = yes + no < $1. Payout = $1. Edge = 1 - total_cost.
        Uses win_prob=0.99 to account for execution risk.

        Args:
            yes_price: Best ask for YES.
            no_price: Best ask for NO.

        Returns:
            KellyResult with sizing recommendation.
        """
        total_cost = yes_price + no_price
        if total_cost >= 1.0 or total_cost <= 0:
            return KellyResult(fraction_used=self.fraction)

        edge = 1.0 - total_cost
        odds = edge / total_cost
        return self.kelly_size(win_prob=0.99, odds=odds)

    def empirical_kelly(
        self,
        win_prob: float,
        odds: float,
        edge_samples: list[float],
    ) -> KellyResult:
        """Empirical Kelly with uncertainty adjustment.

        Formula:
            f_empirical = f_kelly * (1 - CV_edge)
            CV_edge = std(edge_samples) / mean(edge_samples)

        Reduces position size when edge confidence is low.

        Args:
            win_prob: Estimated win probability.
            odds: Payout odds.
            edge_samples: Historical edge observations.

        Returns:
            KellyResult with uncertainty-adjusted sizing.
        """
        base_result = self.kelly_size(win_prob, odds)

        if not edge_samples or base_result.full_kelly <= 0:
            return base_result

        arr = np.array(edge_samples, dtype=np.float64)
        mean_edge = float(np.mean(arr))
        std_edge = float(np.std(arr))

        if mean_edge <= 0:
            base_result.fractional_kelly = 0.0
            base_result.position_size_usd = 0.0
            base_result.uncertainty_adjustment = 0.0
            return base_result

        cv_edge = std_edge / mean_edge
        uncertainty_discount = max(0.0, 1.0 - cv_edge)

        adjusted_full = base_result.full_kelly * uncertainty_discount
        adjusted_frac = min(adjusted_full * self.fraction, self.max_position_pct)

        base_result.full_kelly = adjusted_full
        base_result.fractional_kelly = adjusted_frac
        base_result.position_size_usd = adjusted_frac * self.bankroll
        base_result.uncertainty_adjustment = uncertainty_discount

        return base_result

    def monte_carlo_kelly(
        self,
        win_prob: float,
        odds: float,
        prob_std: float = 0.05,
        n_simulations: int = 10000,
        rng_seed: int | None = None,
    ) -> KellyResult:
        """Monte Carlo estimation of Kelly under win probability uncertainty.

        Procedure:
            1. Draw n samples: p ~ N(win_prob, prob_std), clip to [0.01, 0.99]
            2. Compute f*(p, odds) for each sample
            3. Return 25th percentile as conservative estimate

        Args:
            win_prob: Central estimate of win probability.
            odds: Payout odds.
            prob_std: Uncertainty in win probability.
            n_simulations: Number of MC draws.
            rng_seed: Random seed for reproducibility.

        Returns:
            KellyResult from conservative MC estimate.
        """
        rng = np.random.default_rng(rng_seed)

        p_samples = np.clip(rng.normal(win_prob, prob_std, n_simulations), 0.01, 0.99)
        q_samples = 1.0 - p_samples
        kelly_samples = np.maximum((p_samples * odds - q_samples) / odds, 0.0)

        conservative_kelly = float(np.percentile(kelly_samples, 25))
        mean_edge = float(np.mean(p_samples * odds - q_samples))

        fractional = min(conservative_kelly * self.fraction, self.max_position_pct)

        base = self.kelly_size(win_prob, odds)
        ratio = conservative_kelly / base.full_kelly if base.full_kelly > 0 else 0.0

        return KellyResult(
            full_kelly=conservative_kelly,
            fractional_kelly=fractional,
            position_size_usd=fractional * self.bankroll,
            fraction_used=self.fraction,
            edge=mean_edge,
            win_probability=win_prob,
            odds=odds,
            expected_value=mean_edge,
            uncertainty_adjustment=ratio,
        )

    def update_bankroll(self, new_bankroll: float) -> None:
        """Update the bankroll for sizing calculations."""
        self.bankroll = max(0.0, new_bankroll)


def kelly_size(win_prob: float, odds: float, fraction: float = 0.25) -> float:
    """Standalone Kelly sizing function.

    Returns the fractional Kelly bet size (fraction of bankroll).

    Formula: f* = (p * b - q) / b, then multiply by fraction.
    Returns 0.0 if edge is non-positive or inputs are invalid.

    Args:
        win_prob: Probability of winning (0.0 to 1.0).
        odds: Net payout ratio (e.g., 1.0 = even money).
        fraction: Kelly fraction to apply (default 0.25 = quarter Kelly).

    Returns:
        Recommended fraction of bankroll to wager.
    """
    if win_prob <= 0 or win_prob >= 1.0 or odds <= 0:
        return 0.0

    q = 1.0 - win_prob
    full_kelly = (win_prob * odds - q) / odds

    if full_kelly <= 0:
        return 0.0

    return full_kelly * fraction
