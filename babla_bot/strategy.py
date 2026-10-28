"""Experimental EMA crossover. Call only with closed candles."""

from decimal import Decimal

from .models import Candle


def ema_values(values: list[Decimal], period: int) -> list[Decimal]:
    if period < 1:
        raise ValueError("Период EMA должен быть положительным")
    if not values:
        return []
    alpha = Decimal(2) / (period + 1)
    result = [values[0]]
    for value in values[1:]:
        result.append(alpha * value + (1 - alpha) * result[-1])
    return result


def crossover(previous_fast: Decimal, previous_slow: Decimal, fast: Decimal, slow: Decimal) -> str:
    """The same causal crossover rule for streaming and vector backtests."""
    if previous_fast <= previous_slow and fast > slow:
        return "buy"
    if previous_fast >= previous_slow and fast < slow:
        return "sell"
    return "hold"


def signal(candles: list[Candle], fast=20, slow=50) -> str:
    if not 1 <= fast < slow:
        raise ValueError("Некорректные периоды EMA")
    if len(candles) < slow + 1:
        return "hold"
    closes = [c.close for c in candles]
    fast_values, slow_values = ema_values(closes, fast), ema_values(closes, slow)
    return crossover(fast_values[-2], slow_values[-2], fast_values[-1], slow_values[-1])
