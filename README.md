# Polymarket Whale Bot 🐋

A production-grade automated trading system for **Polymarket prediction markets** enhanced with **Unusual Whales** market intelligence. Built in Python with real-time WebSocket streaming, institutional-grade risk management, and multiple trading strategies.

## What This Bot Does

- **Arbitrage Detection** — Scans hundreds of Polymarket markets in real-time via WebSocket, finding opportunities where YES + NO prices sum to less than $1.00 (guaranteed profit)
- **Spread Capture / Market Making** — Splits USDC into YES+NO token pairs and sells both sides at prices summing > $1.00
- **Signal-Enhanced Trading** — Uses Unusual Whales options flow, dark pool, and congressional trade data to identify directional opportunities
- **Calibration Surface Exploit** — Systematically shorts overpriced low-probability outcomes based on historical resolution patterns
- **DRY-RUN Mode** — Trade real markets with fake money to validate performance before risking real capital

## Architecture

```
polymarket-whale-bot/
├── config/
│   ├── default.yaml          # Default configuration
│   ├── paper.yaml            # Dry-run / paper trading config
│   └── .env.example          # Environment variable template
├── src/
│   ├── main.py               # CLI entry point (Click)
│   ├── config.py             # YAML + env var config loader
│   ├── constants.py          # Enums, constants, signal weights
│   │
│   ├── polymarket/           # Polymarket CLOB integration
│   │   ├── client.py         # py-clob-client wrapper with retry/rate-limit
│   │   ├── websocket.py      # WebSocket orderbook streaming (auto-reconnect)
│   │   ├── orderbook.py      # Thread-safe local orderbook management
│   │   └── markets.py        # Market discovery via Gamma API
│   │
│   ├── whales/               # Unusual Whales integration
│   │   ├── client.py         # REST API client with circuit breaker
│   │   ├── signals.py        # Signal generation & scoring
│   │   └── flow_analyzer.py  # Options flow + dark pool analysis
│   │
│   ├── strategy/             # Trading strategies
│   │   ├── arbitrage.py      # YES+NO < $1 pure arbitrage
│   │   ├── spread_capture.py # Market making / liquidity provision
│   │   ├── signal_trader.py  # UW-signal directional trades
│   │   └── calibration.py    # Longshot bias exploitation
│   │
│   ├── execution/            # Order execution
│   │   ├── executor.py       # Limit-order execution engine
│   │   ├── vwap.py           # VWAP order splitting algorithm
│   │   └── order_manager.py  # Order tracking & reconciliation
│   │
│   ├── risk/                 # Risk management
│   │   ├── manager.py        # Central risk controller (kill switch)
│   │   ├── kelly.py          # Kelly criterion position sizing
│   │   ├── vpin.py           # VPIN informed-trading detection
│   │   └── var.py            # Value-at-Risk calculation
│   │
│   ├── data/                 # Data persistence
│   │   ├── store.py          # SQLite trade/position/signal store
│   │   ├── pnl.py            # PnL tracking + Sharpe/drawdown
│   │   └── logger.py         # Structured logging (Rich + file)
│   │
│   └── dashboard/
│       └── terminal.py       # Rich terminal monitoring dashboard
│
└── tests/
    ├── test_arbitrage.py     # Arbitrage detection tests
    ├── test_risk.py          # Kelly, VPIN, VaR tests
    └── test_execution.py     # Execution engine tests
```

## Trading Strategies

### 1. Pure Arbitrage (Guaranteed Profit)
When YES ask + NO ask < $1.00, buy both sides. Since one must resolve to $1 and the other to $0, profit is guaranteed.

```
Example: YES = $0.30, NO = $0.64 → Total = $0.94
Buy both → Guaranteed profit = $0.06 (6.4%)
```

### 2. Spread Capture / Market Making
Split USDC into YES+NO pairs ($1/pair), sell both at combined price > $1.

```
Example: Sell YES at $0.54, Sell NO at $0.49 → Total = $1.03
Profit = $0.03 per pair (3%)
```

### 3. Signal-Enhanced (Unusual Whales)
Use options flow, dark pool, and congressional trading data to identify directional bias on crypto-correlated assets (COIN, MSTR, MARA), then trade corresponding Polymarket crypto markets.

### 4. Calibration Surface
Markets priced at 5-15% historically resolve YES only 4-9% of the time. Systematically short overpriced low-probability outcomes.

## Quick Start

### Prerequisites
- Python 3.9+
- A Polymarket account with USDC on Polygon
- (Optional) Unusual Whales API key

### 1. Clone and Install

```bash
git clone <your-repo>
cd polymarket-whale-bot
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure

```bash
# Copy environment template
cp config/.env.example .env

# Edit with your keys
nano .env
```

Required environment variables:
```env
# Polymarket (required for live trading)
POLYMARKET_PRIVATE_KEY=your_private_key_here
POLYMARKET_PROXY_ADDRESS=your_proxy_address_here

# Unusual Whales (optional, enhances signals)
UW_API_KEY=your_unusual_whales_api_key
```

**How to get your Polymarket private key:**
1. Go to https://reveal.polymarket.com
2. Follow the instructions to export your private key
3. Your proxy address is the address you deposit USDC to

**How to get Unusual Whales API key:**
1. Sign up at https://unusualwhales.com
2. Navigate to API settings
3. Generate an API key

### 3. Run in Dry-Run Mode (Recommended First)

```bash
# Start with paper trading (default)
python -m src.main run --dry-run

# Or use the paper config
python -m src.main run --config config/paper.yaml
```

### 4. Available Commands

```bash
# Start bot in dry-run mode (default, safe)
python -m src.main run --dry-run

# Start bot in live mode (real money!)
python -m src.main run --live

# Run specific strategy only
python -m src.main run --strategy arbitrage --dry-run
python -m src.main run --strategy spread-capture --dry-run
python -m src.main run --strategy signal-trader --dry-run
python -m src.main run --strategy calibration --dry-run

# Scan for arbitrage opportunities (no trading)
python -m src.main scan

# Show current Unusual Whales signals
python -m src.main signals

# Show current positions and PnL
python -m src.main status

# Show historical PnL
python -m src.main pnl --days 7

# Validate configuration
python -m src.main config
```

## Configuration

### default.yaml

```yaml
bot:
  dry_run: true
  log_level: INFO
  data_dir: ./data

polymarket:
  host: https://clob.polymarket.com
  chain_id: 137
  ws_url: wss://ws-subscriptions-clob.polymarket.com/ws/market
  gamma_url: https://gamma-api.polymarket.com
  signature_type: 1  # 1=email, 2=browser wallet
  rate_limit_per_minute: 60

whales:
  base_url: https://api.unusualwhales.com
  rate_limit_per_minute: 120
  cache_ttl_seconds: 60

strategy:
  min_edge: 0.02               # 2% minimum arbitrage edge
  max_position_size_usd: 1000  # Max per-market position
  max_daily_volume: 10000      # Max daily volume
  enabled:
    - arbitrage
    - spread_capture
    - signal_trader
    - calibration

risk:
  max_drawdown_pct: 0.05       # 5% max drawdown → halt
  kelly_fraction: 0.25          # Quarter-Kelly sizing
  vpin_threshold: 0.6           # Halt above this VPIN
  max_open_positions: 10
  max_portfolio_exposure: 50000
```

### Environment Variable Overrides

Any config value can be overridden with `WHALE_BOT_` prefix:
```bash
export WHALE_BOT_STRATEGY__MIN_EDGE=0.03
export WHALE_BOT_RISK__MAX_OPEN_POSITIONS=5
```

## Risk Management

### Kelly Criterion Position Sizing
```
f* = (p × b − q) / b
f_empirical = f_kelly × (1 − CV_edge) × kelly_fraction
```
Default: Quarter-Kelly (25% of full Kelly) for conservative sizing.

### VPIN (Volume-Synchronized Probability of Informed Trading)
```
VPIN = |V_buy − V_sell| / (V_buy + V_sell)
```
When VPIN > 0.6: Trading is automatically halted (informed traders detected).

### Value-at-Risk
```
VaR = Portfolio × Z-score × σ × √T
```
95% confidence level. Trading halts if drawdown approaches VaR threshold.

### Safety Features
- **Dry-run mode** — Default on. Test with real data, fake money
- **Position limits** — Per-market and portfolio-wide caps
- **Daily volume limits** — Prevents runaway trading
- **Drawdown kill switch** — Halts all trading if losses exceed threshold
- **VPIN detection** — Stops trading when informed traders are active
- **Order timeouts** — Auto-cancels stale orders
- **Circuit breaker** — Pauses API calls after repeated failures

## How the Arbitrage Works

```
1. Bot connects to Polymarket WebSocket
2. Subscribes to all active markets
3. For each market, tracks YES and NO orderbooks
4. When YES_best_ask + NO_best_ask < $1.00:
   a. Calculate edge = $1.00 - total_cost
   b. Check risk limits (position size, exposure, VPIN)
   c. Calculate position size via Kelly criterion
   d. Place limit buy orders for both YES and NO
   e. Wait for resolution → one token pays $1
   f. Guaranteed profit = edge × position_size
5. Uses limit orders only → zero fees on Polymarket
```

## Running Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test suite
python -m pytest tests/test_arbitrage.py -v
python -m pytest tests/test_risk.py -v
python -m pytest tests/test_execution.py -v
```

## Important Disclaimers

⚠️ **RISK WARNING**: Trading prediction markets involves substantial risk. This bot is provided as-is for educational and research purposes.

- **Always start with dry-run mode** to validate strategy performance
- **Never invest more than you can afford to lose**
- **Arbitrage opportunities may be fleeting** — by the time orders fill, prices may have moved
- **Polymarket operates on Polygon** — you need USDC on Polygon network
- **The Unusual Whales API requires a paid subscription** for full access
- **Past performance is not indicative of future results**

## Credits & References

- [Polymarket CLOB Documentation](https://docs.polymarket.com)
- [py-clob-client (Official Python SDK)](https://github.com/Polymarket/py-clob-client)
- [Unusual Whales MCP Server](https://github.com/erikmaday/unusual-whales-mcp)
- [Polymarket Trading Bot by Gabagool](https://github.com/Gabagool2-2/polymarket-trading-bot-python)

## License

MIT — Use at your own risk.
