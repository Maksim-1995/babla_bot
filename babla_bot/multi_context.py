"""Closed request and response contracts for the batched Demo prompt."""
import json
import re

from .models import D

VERSION = "spot-v2-multi"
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
    doc = json.loads(context, object_pairs_hook=unique)
    if (type(doc) is not dict or set(doc) != FIELDS or doc["schema"] != VERSION
            or type(doc["minutes"]) is not int or doc["minutes"] not in (5, 15, 30, 60)
            or type(doc["closed_ms"]) is not int or doc["closed_ms"] % (60000 * doc["minutes"])
            or type(doc["entries_left"]) is not int or doc["entries_left"] < 0
            or type(doc["markets"]) is not list or not 1 <= len(doc["markets"]) <= 10
            or type(doc["positions"]) is not dict):
        raise ValueError("invalid batch")
    numbers(doc[k] for k in FIELDS - {"schema", "minutes", "closed_ms", "entries_left",
                                      "markets", "active", "positions"})
    seen = set()
    for row in doc["markets"]:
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
    if (doc["active"] is not None and doc["active"] not in seen
            or not doc["positions"].keys() <= seen):
        raise ValueError("invalid holdings")
    for position in doc["positions"].values():
        if type(position) is not list or len(position) != 2:
            raise ValueError("invalid position")
        numbers(position)


class Batch(str):
    """Explicit opt-in carried from Demo reservation through the SDK boundary."""

    def __new__(cls, context):
        validate(context)
        return super().__new__(cls, context)
