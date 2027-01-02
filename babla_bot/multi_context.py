"""Closed request and response contracts for the batched Demo prompt."""
import json
import re

from .models import D

VERSION = "spot-v2-multi"
HYBRID = "spot-v3-hybrid"
FLEX = "spot-v4-flex"
EXPERIMENTAL = "spot-v5-experimental"
HYBRID_MARKET = {"symbol", "eligible", "regime", "close", "ema9", "ema21", "ema50",
                 "rsi14", "atr14", "macd", "signal", "relative_volume", "volatility_bps",
                 "spread_bps", "limit_usdt", "entry_cost_usdt", "exit_cost_usdt", "min_usdt"}
SETUPS = ("continuation", "pullback", "breakout", "range_recovery")
FLEX_MARKET = HYBRID_MARKET | {"setups", "prior_high", "prior_low", "previous_close", "last_open"}
PAIR = re.compile(r"[A-Z0-9]{2,12}USDT")
FIELDS = {"schema", "minutes", "closed_ms", "markets", "positions", "cash_usdt",
          "equity_usdt", "fee_rate", "slippage_bps", "stop_pct", "active", "entries_left"}
MARKET = {"symbol", "bid", "ask", "spread_bps", "turnover_24h", "change_pct",
          "range_pct", "min_qty", "min_usdt", "ohlcv", "eligible"}


def unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Повтор поля JSON")
    return result


def decision(raw, symbols, active):
    if type(raw) is not str or len(raw) > 160:
        raise ValueError("invalid JSON")
    obj = json.loads(raw, object_pairs_hook=unique)
    if type(obj) is not dict or set(obj) != {"action", "symbol"}:
        raise ValueError("invalid fields")
    action, symbol = obj["action"], obj["symbol"]
    if action == "HOLD" and symbol is None:
        return action, None
    if action not in ("BUY", "SELL") or type(symbol) is not str or symbol not in symbols:
        raise ValueError("invalid action or symbol")
    if action == "SELL" and symbol != active:
        raise ValueError("foreign position")
    return action, symbol


def numbers(values):
    for value in values:
        if type(value) is not str or not re.fullmatch(r"-?\d{1,40}(?:\.\d{1,40})?(?:E[+-]?\d{1,2})?", value):
            raise ValueError("invalid decimal")
        D(value)


def validate(context):
    if not isinstance(context, str) or (isinstance(context, HybridBatch) and len(context) > 512_000):
        raise ValueError("invalid batch")
    hybrid = isinstance(context, HybridBatch)
    flex = isinstance(context, FlexBatch)
    experimental = isinstance(context, ExperimentalBatch)
    schema = EXPERIMENTAL if experimental else FLEX if flex else HYBRID if hybrid else VERSION
    limit = 5 if experimental else (3 if hybrid else 10)
    market_fields = FLEX_MARKET if flex else HYBRID_MARKET
    doc = json.loads(context, object_pairs_hook=unique)
    if (type(doc) is not dict or set(doc) != FIELDS or doc["schema"] != schema
            or type(doc["minutes"]) is not int or doc["minutes"] not in (5, 15, 30, 60)
            or type(doc["closed_ms"]) is not int or doc["closed_ms"] % (60000 * doc["minutes"])
            or type(doc["entries_left"]) is not int or doc["entries_left"] < 0
            or type(doc["markets"]) is not list or not 1 <= len(doc["markets"]) <= limit
            or type(doc["positions"]) is not dict):
        raise ValueError("invalid batch")
    numbers(doc[k] for k in FIELDS - {"schema", "minutes", "closed_ms", "entries_left",
                                      "markets", "active", "positions"})
    seen = set()
    for row in doc["markets"]:
        if hybrid:
            if (type(row) is not dict or set(row) != market_fields
                    or type(row["symbol"]) is not str or not PAIR.fullmatch(row["symbol"])
                    or row["symbol"] in seen or type(row["eligible"]) is not bool
                    or row["regime"] not in ("up", "down", "range", "shock")
                    or row["eligible"] != (doc["active"] is None)):
                raise ValueError("invalid hybrid market")
            if flex:
                setups = row["setups"]
                if (type(setups) is not list or any(s not in SETUPS for s in setups)
                        or len(setups) != len(set(setups)) or (doc["active"] and setups)):
                    raise ValueError("invalid setup")
            numbers(row[k] for k in market_fields - {"symbol", "regime", "eligible", "setups"})
            seen.add(row["symbol"])
            continue
        if (type(row) is not dict or set(row) != MARKET or type(row["symbol"]) is not str
                or not PAIR.fullmatch(row["symbol"]) or row["symbol"] in seen
                or type(row["eligible"]) is not bool or type(row["ohlcv"]) is not list
                or not 2 <= len(row["ohlcv"]) <= 100):
            raise ValueError("invalid market")
        seen.add(row["symbol"])
        numbers(row[k] for k in MARKET - {"symbol", "eligible", "ohlcv"})
        for bar in row["ohlcv"]:
            if type(bar) is not list or len(bar) != 5:
                raise ValueError("invalid OHLCV")
            numbers(bar)
    if (doc["active"] is not None and (type(doc["active"]) is not str or doc["active"] not in seen)
            or (not hybrid and not doc["positions"].keys() <= seen)
            or (hybrid and (len(doc["positions"]) > 10
                            or any(not PAIR.fullmatch(k) for k in doc["positions"])
                            or (doc["active"] and (len(seen) != 1 or doc["active"] not in doc["positions"]))))):
        raise ValueError("invalid holdings")
    for position in doc["positions"].values():
        if type(position) is not list or len(position) != 2:
            raise ValueError("invalid position")
        numbers(position)


class Batch(str):
    """Explicit opt-in carried from Demo reservation through the SDK boundary."""

    def __new__(cls, context):
        if not isinstance(context, str):
            raise ValueError("invalid batch")
        batch = super().__new__(cls, context)
        validate(batch)
        return batch


class HybridBatch(Batch):
    """Shortlist with numeric indicators, including the active market on exit."""


class FlexBatch(HybridBatch):
    """Flexible prompt and extended evidence."""


class ExperimentalBatch(FlexBatch):
    """Five ranked markets or one active position."""


class PromptTrialBatch(HybridBatch):
    """Same v3 payload and selection, changing only the system message."""
