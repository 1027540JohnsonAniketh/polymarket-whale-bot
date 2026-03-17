"""Constants and enumerations for the trading bot."""

from enum import Enum


# ---------------------------------------------------------------------------
# Trading enums
# ---------------------------------------------------------------------------


class Side(str, Enum):
    """Order / position side."""
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    """Supported order types."""
    LIMIT = "LIMIT"
    MARKET = "MARKET"


class OrderStatus(str, Enum):
    """Lifecycle of an order."""
    PENDING = "PENDING"
    OPEN = "OPEN"
    FILLED = "FILLED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"
    FAILED = "FAILED"
    REJECTED = "REJECTED"


class PositionSide(str, Enum):
    """Which outcome token is held."""
    YES = "YES"
    NO = "NO"


class Direction(str, Enum):
    """Directional bias."""
    UP = "UP"
    DOWN = "DOWN"
    NEUTRAL = "NEUTRAL"


class StrategyType(str, Enum):
    """Available trading strategies."""
    ARBITRAGE = "arbitrage"
    SPREAD_CAPTURE = "spread-capture"
    SIGNAL_TRADER = "signal-trader"
    CALIBRATION = "calibration"


class SignalType(str, Enum):
    """Unusual Whales signal categories."""
    BULLISH_FLOW = "BULLISH_FLOW"
    BEARISH_FLOW = "BEARISH_FLOW"
    DARK_POOL_BUY = "DARK_POOL_BUY"
    DARK_POOL_SELL = "DARK_POOL_SELL"
    CONGRESS_BUY = "CONGRESS_BUY"
    CONGRESS_SELL = "CONGRESS_SELL"
    INSIDER_BUY = "INSIDER_BUY"
    INSIDER_SELL = "INSIDER_SELL"


class BotMode(str, Enum):
    """Operational mode of the bot."""
    LIVE = "LIVE"
    DRY_RUN = "DRY-RUN"


class MarketStatus(str, Enum):
    """Polymarket market lifecycle state."""
    ACTIVE = "ACTIVE"
    CLOSED = "CLOSED"
    RESOLVED = "RESOLVED"


class WebSocketEventType(str, Enum):
    """Polymarket WebSocket event types."""
    BOOK = "book"
    PRICE_CHANGE = "price_change"
    LAST_TRADE_PRICE = "last_trade_price"
    BEST_BID_ASK = "best_bid_ask"
    TICK_SIZE_CHANGE = "tick_size_change"
    NEW_MARKET = "new_market"
    MARKET_RESOLVED = "market_resolved"


class CircuitBreakerState(str, Enum):
    """Circuit breaker states for external API calls."""
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


# ---------------------------------------------------------------------------
# Signal weights (used by whales/signals.py scoring)
# ---------------------------------------------------------------------------

SIGNAL_WEIGHTS: dict[SignalType, float] = {
    SignalType.BULLISH_FLOW: 0.30,
    SignalType.BEARISH_FLOW: 0.30,
    SignalType.DARK_POOL_BUY: 0.20,
    SignalType.DARK_POOL_SELL: 0.20,
    SignalType.CONGRESS_BUY: 0.15,
    SignalType.CONGRESS_SELL: 0.15,
    SignalType.INSIDER_BUY: 0.25,
    SignalType.INSIDER_SELL: 0.25,
}

# ---------------------------------------------------------------------------
# Crypto-correlated tickers monitored from Unusual Whales
# ---------------------------------------------------------------------------

CRYPTO_CORRELATED_TICKERS: list[str] = [
    "COIN", "MSTR", "MARA", "RIOT", "BITF", "CLSK", "HUT",
]

CRYPTO_SYMBOLS: list[str] = ["BTC", "ETH", "SOL", "XRP"]
CRYPTO_SLUG_INTERVALS: list[str] = ["5m", "15m", "1h", "4h", "1d"]

# ---------------------------------------------------------------------------
# Polymarket defaults
# ---------------------------------------------------------------------------

DEFAULT_POLYMARKET_HOST = "https://clob.polymarket.com"
DEFAULT_POLYMARKET_WS = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
DEFAULT_GAMMA_API_URL = "https://gamma-api.polymarket.com"
DEFAULT_CHAIN_ID = 137
POLYMARKET_RESOLUTION_VALUE = 1.0  # Winning outcome pays $1.00

# ---------------------------------------------------------------------------
# Unusual Whales defaults
# ---------------------------------------------------------------------------

DEFAULT_UW_BASE_URL = "https://api.unusualwhales.com"
UW_RATE_LIMIT_PER_MINUTE = 120
UW_CIRCUIT_BREAKER_THRESHOLD = 5
UW_CIRCUIT_BREAKER_PAUSE_SECONDS = 30

# ---------------------------------------------------------------------------
# Risk defaults
# ---------------------------------------------------------------------------

DEFAULT_MIN_EDGE = 0.02
DEFAULT_MAX_POSITION_SIZE_USD = 1000.0
DEFAULT_MAX_DAILY_VOLUME = 10000.0
DEFAULT_MAX_DRAWDOWN_PCT = 0.05
DEFAULT_KELLY_FRACTION = 0.25
DEFAULT_VPIN_THRESHOLD = 0.6
DEFAULT_MAX_OPEN_POSITIONS = 10
DEFAULT_VAR_CONFIDENCE = 0.95

# ---------------------------------------------------------------------------
# WebSocket
# ---------------------------------------------------------------------------

WS_PING_INTERVAL_SECONDS = 20
WS_RECONNECT_BASE_DELAY = 1.0
WS_RECONNECT_MAX_DELAY = 60.0

# ---------------------------------------------------------------------------
# Execution defaults
# ---------------------------------------------------------------------------

DEFAULT_PRICE_IMPROVEMENT = 0.01
DEFAULT_ORDER_TIMEOUT_SEC = 30
