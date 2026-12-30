"""Read the trading configuration: t2-d2's stocks and modes, and t2-k2's strategy.

The files are in the private configuration folder or, before that, in each droid's ``config/``.

t2-3po only reads these files. Changes reach them as suggestions that the operator applies.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeGuard

import yaml
from pydantic import ValidationError

from .stocks import Stock
from .t2config import STOCKS, STRATEGY, ConfigFolder

# Instrument currencies that belong to each t2-d2 market.
MARKET_CURRENCIES: dict[str, frozenset[str]] = {
    "uk": frozenset({"GBX", "GBP"}),
    "us": frozenset({"USD"}),
    "europe": frozenset({"EUR"}),
}

D2_STOCKS_FILE = "config/stocks.yaml"
D2_STRATEGY_FILE = "config/strategy.yaml"
K2_STRATEGY_FILE = "config/strategy.yaml"

# Settings a suggestion may change. Anything else (order types, schedules, global limits,
# analysis windows) is out of scope for automated advice.
_D2_MODE_KEYS = (
    "min_daily_dip_pct",
    "min_weekly_dip_pct",
    "max_position_increase_pct",
    "max_cash_deploy_pct",
    "limit_discount_pct",
    "max_portfolio_weight_pct",
    "max_pct_above_52w_low",
    "min_quarter_change_pct",
    "min_half_year_change_pct",
)
_K2_KEYS = (
    "overbought.rsi_min",
    "overbought.min_pct_above_sma",
    "overbought.min_run_up_pct",
    "overbought.min_signals",
    "harvest.min_gain_pct",
    "harvest.gain_fraction",
    "harvest.max_position_sell_pct",
)


class ConfigReadError(Exception):
    """A droid's configuration file is missing or malformed."""


@dataclass(frozen=True)
class TradedStock:
    """A stock t2-d2 trades, with the market it is listed under."""

    stock: Stock
    market: str


@dataclass(frozen=True)
class D2Config:
    stocks: list[TradedStock]
    watchlist: list[str]
    modes: dict[str, dict[str, Any]]

    def find(self, name: str | None) -> TradedStock | None:
        """Find a traded stock by symbol or Trading212 code, ignoring case and a trailing dot."""
        if not name:
            return None
        wanted = name.rstrip(".").upper()
        for traded in self.stocks:
            stock = traded.stock
            if wanted in (stock.symbol.rstrip(".").upper(), stock.t212_ticker.upper()):
                return traded
        return None

    def lists(self, symbol: str, t212_ticker: str) -> bool:
        """Whether the stock is already traded or on the watchlist."""
        watch = {s.rstrip(".").upper() for s in self.watchlist}
        return (
            self.find(t212_ticker) is not None
            or self.find(symbol) is not None
            or symbol.rstrip(".").upper() in watch
        )

    def tunables(self) -> dict[str, float]:
        """Adjustable numeric settings, as ``modes.<mode>.<key>``, with current values."""
        values: dict[str, float] = {}
        for mode, settings in self.modes.items():
            for key in _D2_MODE_KEYS:
                value = settings.get(key)
                if _is_number(value):
                    values[f"modes.{mode}.{key}"] = float(value)
        return values


@dataclass(frozen=True)
class K2Config:
    settings: dict[str, Any]

    def sells(self, mode: str) -> str | None:
        """How much t2-k2 sells of an overbought stock on this t2-d2 mode, in words.

        ``None`` if the settings don't say. t2-k2 checks them properly before it trades.
        """
        by_strategy = self.settings.get("by_strategy")
        amounts = by_strategy.get(mode) if isinstance(by_strategy, dict) else None
        if amounts is None:
            amounts = self.settings.get("harvest")
        if not isinstance(amounts, dict):
            return None
        share, cap = amounts.get("gain_fraction"), amounts.get("max_position_sell_pct")
        if not _is_number(share) or not _is_number(cap):
            return None
        return f"{share * 100:g}% of the gain, at most {cap:g}% of the holding"

    def tunables(self) -> dict[str, float]:
        """Adjustable numeric settings, as ``<section>.<key>``, with current values."""
        values: dict[str, float] = {}
        for dotted in _K2_KEYS:
            section, key = dotted.split(".")
            value = (self.settings.get(section) or {}).get(key)
            if _is_number(value):
                values[dotted] = float(value)
        return values


def _is_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ConfigReadError(f"{path}: can't read ({type(exc).__name__})") from exc
    if not isinstance(data, dict):
        raise ConfigReadError(f"{path}: expected a mapping at the top level")
    return data


def _strategy(source: Path | ConfigFolder, own: str, section: str) -> tuple[Path, dict[str, Any]]:
    """One droid's strategy: its own file, or its section of the folder's."""
    if isinstance(source, Path):
        return source / own, _load_yaml(source / own)
    path = source.file(STRATEGY)
    settings = _load_yaml(path).get(section)
    if not isinstance(settings, dict):
        raise ConfigReadError(f"{path}: no {section} section")
    return path, settings


def load_d2(source: Path | ConfigFolder) -> D2Config:
    """Read t2-d2's traded stocks, watchlist and strategy modes.

    Args:
        source: The configuration folder, or t2-d2's directory for its own files.

    Raises:
        ConfigReadError: If either file is missing or malformed.
    """
    stocks_path = source / D2_STOCKS_FILE if isinstance(source, Path) else source.file(STOCKS)
    stocks_data = _load_yaml(stocks_path)
    strategy_path, strategy_data = _strategy(source, D2_STRATEGY_FILE, "buy")
    stocks: list[TradedStock] = []
    try:
        for market, section in (stocks_data.get("markets") or {}).items():
            for item in (section or {}).get("tickers") or []:
                stocks.append(TradedStock(Stock.model_validate(item), market))
    except (AttributeError, ValidationError) as exc:
        raise ConfigReadError(f"{stocks_path}: malformed stock entry") from exc
    watchlist = [
        str(item["symbol"])
        for item in stocks_data.get("watchlist") or []
        if isinstance(item, dict) and "symbol" in item
    ]
    return D2Config(stocks, watchlist, _modes(strategy_path, strategy_data))


def load_modes(source: Path | ConfigFolder) -> dict[str, dict[str, Any]]:
    """Read only t2-d2's strategy modes.

    Raises:
        ConfigReadError: If the file is missing or malformed.
    """
    return _modes(*_strategy(source, D2_STRATEGY_FILE, "buy"))


def _modes(path: Path, settings: dict[str, Any]) -> dict[str, dict[str, Any]]:
    modes = settings.get("modes")
    if not isinstance(modes, dict) or not modes:
        raise ConfigReadError(f"{path}: no strategy modes")
    if not all(isinstance(name, str) and isinstance(mode, dict) for name, mode in modes.items()):
        raise ConfigReadError(f"{path}: malformed strategy mode")
    return modes


def load_k2(source: Path | ConfigFolder) -> K2Config:
    """Read t2-k2's strategy, from the configuration folder or t2-k2's directory.

    Raises:
        ConfigReadError: If the file is missing or malformed.
    """
    return K2Config(_strategy(source, K2_STRATEGY_FILE, "sell")[1])
