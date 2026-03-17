"""Trading strategy modules for Polymarket arbitrage, spread capture, and signal-based trading."""

from src.strategy.arbitrage import ArbitrageDetector, ArbitrageSignal
from src.strategy.spread_capture import SpreadCaptureEngine, SpreadState
from src.strategy.signal_trader import SignalTrader, SignalScore
from src.strategy.calibration import CalibrationEngine, CalibrationRecord

__all__ = [
    "ArbitrageDetector",
    "ArbitrageSignal",
    "SpreadCaptureEngine",
    "SpreadState",
    "SignalTrader",
    "SignalScore",
    "CalibrationEngine",
    "CalibrationRecord",
]
