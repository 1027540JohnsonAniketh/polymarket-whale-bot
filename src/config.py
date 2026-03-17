"""Configuration loader with YAML + environment variable overrides.

Supports:
- YAML config files with profile inheritance (paper.yaml merges on top of default.yaml)
- Environment variable overrides with WHALE_BOT_ prefix (double-underscore for nesting)
- Typed dataclass access to all settings
- Validation of required fields
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from src.constants import (
    DEFAULT_CHAIN_ID,
    DEFAULT_GAMMA_API_URL,
    DEFAULT_KELLY_FRACTION,
    DEFAULT_MAX_DAILY_VOLUME,
    DEFAULT_MAX_DRAWDOWN_PCT,
    DEFAULT_MAX_OPEN_POSITIONS,
    DEFAULT_MAX_POSITION_SIZE_USD,
    DEFAULT_MIN_EDGE,
    DEFAULT_POLYMARKET_HOST,
    DEFAULT_POLYMARKET_WS,
    DEFAULT_UW_BASE_URL,
    DEFAULT_VPIN_THRESHOLD,
    DEFAULT_VAR_CONFIDENCE,
)

# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------


@dataclass
class BotConfig:
    dry_run: bool = True
    log_level: str = "INFO"
    data_dir: str = "./data"
    db_path: str = "./data/whale_bot.db"
    tick_interval_seconds: float = 1.0


@dataclass
class PolymarketConfig:
    host: str = DEFAULT_POLYMARKET_HOST
    chain_id: int = DEFAULT_CHAIN_ID
    ws_url: str = DEFAULT_POLYMARKET_WS
    gamma_api_url: str = DEFAULT_GAMMA_API_URL
    signature_type: int = 2
    private_key: str = ""
    api_key: str = ""
    api_secret: str = ""
    api_passphrase: str = ""
    funder: str = ""
    rate_limit_per_second: int = 10
    order_timeout_seconds: int = 30


@dataclass
class WhalesConfig:
    api_key: str = ""
    base_url: str = DEFAULT_UW_BASE_URL
    rate_limit_per_minute: int = 120
    cache_ttl_seconds: int = 60
    circuit_breaker_threshold: int = 5
    circuit_breaker_pause_seconds: int = 30
    crypto_tickers: list[str] = field(
        default_factory=lambda: ["COIN", "MSTR", "MARA", "RIOT", "BITF", "CLSK", "HUT"]
    )


@dataclass
class StrategyConfig:
    min_edge: float = DEFAULT_MIN_EDGE
    max_position_size_usd: float = DEFAULT_MAX_POSITION_SIZE_USD
    max_daily_volume: float = DEFAULT_MAX_DAILY_VOLUME
    enabled_strategies: list[str] = field(
        default_factory=lambda: ["arbitrage", "spread_capture", "signal_trader"]
    )
    scan_interval_seconds: float = 5.0
    signal_confidence_threshold: float = 0.6
    spread_target: float = 0.03
    calibration_lookback_days: int = 30
    longshot_bias_threshold: float = 0.15


@dataclass
class RiskConfig:
    max_drawdown_pct: float = DEFAULT_MAX_DRAWDOWN_PCT
    kelly_fraction: float = DEFAULT_KELLY_FRACTION
    vpin_threshold: float = DEFAULT_VPIN_THRESHOLD
    max_open_positions: int = DEFAULT_MAX_OPEN_POSITIONS
    max_total_exposure_usd: float = 10000.0
    var_confidence: float = DEFAULT_VAR_CONFIDENCE
    var_horizon_days: int = 1
    max_correlation: float = 0.8
    cooldown_after_loss_seconds: int = 60


@dataclass
class ExecutionConfig:
    vwap_num_slices: int = 5
    vwap_interval_seconds: int = 10
    price_improvement: float = 0.01
    max_retries: int = 3
    retry_delay_seconds: float = 1.0
    order_timeout_seconds: int = 30


@dataclass
class DashboardConfig:
    refresh_interval_seconds: float = 1.0
    max_trade_log_rows: int = 50
    max_signal_rows: int = 20


@dataclass
class Config:
    bot: BotConfig = field(default_factory=BotConfig)
    polymarket: PolymarketConfig = field(default_factory=PolymarketConfig)
    whales: WhalesConfig = field(default_factory=WhalesConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge *override* dict into *base* dict recursively."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _coerce_value(value: str) -> bool | int | float | str:
    """Best-effort coerce a string env var to a Python type."""
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def _apply_env_overrides(data: dict[str, Any]) -> dict[str, Any]:
    """Apply ``WHALE_BOT_`` prefixed environment variables as overrides.

    Nesting is expressed with double underscores::

        WHALE_BOT_RISK__MAX_DRAWDOWN_PCT=0.03
        → data["risk"]["max_drawdown_pct"] = 0.03
    """
    prefix = "WHALE_BOT_"
    for key, value in os.environ.items():
        if not key.startswith(prefix):
            continue
        parts = key[len(prefix):].lower().split("__")
        target = data
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = _coerce_value(value)
    return data


def _safe_dataclass(cls: type, data: dict[str, Any]) -> Any:
    """Instantiate *cls* from *data*, silently dropping unknown keys."""
    import dataclasses

    valid_keys = {f.name for f in dataclasses.fields(cls)}
    filtered = {k: v for k, v in data.items() if k in valid_keys}
    return cls(**filtered)


def _dict_to_config(data: dict[str, Any]) -> Config:
    """Convert a nested dict into the typed Config tree."""
    return Config(
        bot=_safe_dataclass(BotConfig, data.get("bot", {})),
        polymarket=_safe_dataclass(PolymarketConfig, data.get("polymarket", {})),
        whales=_safe_dataclass(WhalesConfig, data.get("whales", {})),
        strategy=_safe_dataclass(StrategyConfig, data.get("strategy", {})),
        risk=_safe_dataclass(RiskConfig, data.get("risk", {})),
        execution=_safe_dataclass(ExecutionConfig, data.get("execution", {})),
        dashboard=_safe_dataclass(DashboardConfig, data.get("dashboard", {})),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class ConfigValidationError(Exception):
    """Raised when the loaded configuration is invalid."""


def validate_config(cfg: Config) -> list[str]:
    """Return a list of validation warnings/errors (empty = all good)."""
    issues: list[str] = []

    if not cfg.bot.dry_run:
        # Live-mode checks
        if not cfg.polymarket.private_key:
            issues.append("polymarket.private_key is required for live trading")
        if not cfg.whales.api_key:
            issues.append("whales.api_key is required for live signal data")

    if cfg.strategy.min_edge <= 0:
        issues.append("strategy.min_edge must be positive")
    if cfg.risk.max_drawdown_pct <= 0 or cfg.risk.max_drawdown_pct > 1:
        issues.append("risk.max_drawdown_pct must be between 0 and 1")
    if cfg.risk.kelly_fraction <= 0 or cfg.risk.kelly_fraction > 1:
        issues.append("risk.kelly_fraction must be between 0 and 1")
    if cfg.risk.vpin_threshold <= 0 or cfg.risk.vpin_threshold > 1:
        issues.append("risk.vpin_threshold must be between 0 and 1")
    if cfg.risk.max_open_positions < 1:
        issues.append("risk.max_open_positions must be >= 1")

    return issues


def load_config(
    config_path: str | None = None,
    profile: str = "default",
    *,
    strict: bool = False,
) -> Config:
    """Load configuration from YAML file(s) with env var overrides.

    Resolution order (later wins):
        1. ``config/default.yaml`` (always loaded as base)
        2. ``config/<profile>.yaml`` if profile != "default"
        3. Environment variables with ``WHALE_BOT_`` prefix
        4. Well-known secret env vars (``POLYMARKET_PRIVATE_KEY``, etc.)

    Args:
        config_path: Explicit path to a YAML config file (skips profile logic).
        profile: Config profile name ("default", "paper").
        strict: If True, raise :class:`ConfigValidationError` on validation failures.

    Returns:
        Populated :class:`Config` dataclass.
    """
    load_dotenv()

    data: dict[str, Any] = {}

    if config_path:
        path = Path(config_path)
        if path.exists():
            with open(path) as f:
                data = yaml.safe_load(f) or {}
    else:
        # Always load default.yaml as the base
        default_path = _CONFIG_DIR / "default.yaml"
        if default_path.exists():
            with open(default_path) as f:
                data = yaml.safe_load(f) or {}

        # Overlay profile-specific config
        if profile != "default":
            profile_path = _CONFIG_DIR / f"{profile}.yaml"
            if profile_path.exists():
                with open(profile_path) as f:
                    overlay = yaml.safe_load(f) or {}
                data = _deep_merge(data, overlay)

    # Inject secrets from well-known env vars (backwards compat)
    env_secrets: dict[str, dict[str, str]] = {
        "polymarket": {
            "private_key": os.getenv("POLYMARKET_PRIVATE_KEY", ""),
            "api_key": os.getenv("POLYMARKET_API_KEY", ""),
            "api_secret": os.getenv("POLYMARKET_API_SECRET", ""),
            "api_passphrase": os.getenv("POLYMARKET_API_PASSPHRASE", ""),
            "funder": os.getenv("POLYMARKET_FUNDER", ""),
        },
        "whales": {
            "api_key": os.getenv("UW_API_KEY", ""),
        },
    }
    for section, secrets in env_secrets.items():
        for k, v in secrets.items():
            if v:
                data.setdefault(section, {})[k] = v

    # Apply WHALE_BOT_ overrides last (highest precedence)
    data = _apply_env_overrides(data)

    cfg = _dict_to_config(data)

    # Ensure data directory exists
    Path(cfg.bot.data_dir).mkdir(parents=True, exist_ok=True)

    # Validate
    issues = validate_config(cfg)
    if issues and strict:
        raise ConfigValidationError(
            "Configuration validation failed:\n  - " + "\n  - ".join(issues)
        )

    return cfg
