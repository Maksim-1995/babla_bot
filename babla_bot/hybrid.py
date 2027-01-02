"""Deterministic spot screening. Input is a continuous window of closed OHLCV rows."""
from decimal import Decimal

from .models import D, ZERO
from .multi_context import EXPERIMENTAL, FLEX, FLEX_MARKET, HYBRID, HYBRID_MARKET
from .strategy import ema_values

MIN_BARS = 60


def features(bars):
    if len(bars) < MIN_BARS:
        raise ValueError("Недостаточно закрытых свечей")
    prices = [b[3] for b in bars]
    if any(b[4] < 0 or not ZERO < b[2] <= min(b[0], b[3]) <= max(b[0], b[3]) <= b[1]
           for b in bars):
        raise ValueError("Недостоверные OHLCV")
    fast, mid, slow = (ema_values(prices, n)[-1] for n in (9, 21, 50))
    macd = [a - b for a, b in zip(ema_values(prices, 12), ema_values(prices, 26))]
    signal = ema_values(macd, 9)[-1]
    changes = [b - a for a, b in zip(prices, prices[1:])]
    gains = sum(max(x, ZERO) for x in changes[:14]) / 14
    losses = sum(max(-x, ZERO) for x in changes[:14]) / 14
    ranges = [max(bar[1], prev) - min(bar[2], prev) for prev, bar in zip(prices, bars[1:])]
    atr = sum(ranges[:14]) / 14
    for change, width in zip(changes[14:], ranges[14:]):
        gains = (13 * gains + max(change, ZERO)) / 14
        losses = (13 * losses + max(-change, ZERO)) / 14
        atr = (13 * atr + width) / 14
    rsi = 100 * gains / (gains + losses) if gains + losses else D(50)
    volume = sum(b[4] for b in bars[-21:-1]) / 20
    returns = [(b / a - 1) * 10000 for a, b in zip(prices[-21:], prices[-20:])]
    mean = sum(returns) / 20
    volatility = (sum((r - mean) ** 2 for r in returns) / 20).sqrt()
    regime = "range"
    if fast > mid > slow:
        regime = "up"
    elif fast < mid < slow:
        regime = "down"
    if ranges[-1] > 3 * atr:
        regime = "shock"
    return dict(ema9=fast, ema21=mid, ema50=slow, rsi14=rsi, atr14=atr,
                macd=macd[-1], signal=signal, relative_volume=bars[-1][4] / volume if volume else ZERO,
                volatility_bps=volatility, regime=regime, close=prices[-1])


def screen(row, amount, rejection, fee, slippage, *, active=False, holding=ZERO,
           flexible=False, legacy_selection=False, experimental=False):
    """Risk eligibility comes from the executor. Ranking never raises its cap."""
    ask, bid = D(row["ask"]), D(row["bid"])
    spread = (ask - bid) * 20000 / (ask + bid)
    friction = spread / 20000 + fee + slippage / 10000
    size = holding * bid if active else amount
    info = dict(symbol=row["symbol"], eligible=bool(amount), reason=rejection,
                limit_usdt=amount, spread_bps=spread, min_usdt=D(row["min_usdt"]),
                entry_cost_usdt=amount * friction, exit_cost_usdt=size * friction,
                active=active, regime="unknown")
    if len(row["ohlcv"]) < MIN_BARS:
        info["reason"] = rejection or ("warmup" if flexible or experimental else None)
        info["indicator_status"] = "warmup"
        return info
    f = features(row["ohlcv"])
    info.update(f)
    if not amount and active:
        info["reason"] = "exit review"
    if flexible or experimental:
        original_reason = info["reason"]
        flex_screen(info, row["ohlcv"], friction)
        if experimental:
            if amount and not active and not original_reason:
                # Strategy annotations never veto a technically valid entry.
                info["reason"] = None
                close = info["close"]
                impulse = (close - info["previous_close"]) / close
                trend = (close - info["ema9"]) / close
                info["score"] = impulse + trend - 2 * friction
            return info
        if not legacy_selection:
            return info
        # The control arm exposes the same fields but applies v3 eligibility.
        info["reason"] = original_reason
        info.pop("score", None)
    if amount and not active:
        if f["regime"] != "up":
            info["reason"] = f["regime"]
        elif f["macd"] <= f["signal"]:
            info["reason"] = "momentum"
        elif f["relative_volume"] < 1:
            info["reason"] = "low volume"
    info["score"] = (f["ema9"] - f["ema50"]) / f["close"] - 2 * friction
    return info


def flex_screen(info, bars, friction):
    """Prior bounds and participation baseline exclude the signal bar."""
    prior = bars[-21:-1]
    high = max(b[1] for b in prior)
    low = min(b[2] for b in prior)
    previous = prior[-1][3]
    close = info["close"]
    info.update(prior_high=high, prior_low=low, previous_close=previous,
                last_open=bars[-1][0], setups=[])
    if not info["eligible"] or info["active"] or info["reason"]:
        return info
    if info["regime"] == "shock":
        info["reason"] = "shock"
        return info
    if not info["relative_volume"]:
        info["reason"] = "missing participation"
        return info

    # Each hypothesis has independent evidence. The score is a sorting key,
    # never a forecast, order size or override of risk eligibility.
    fast, mid, slow = info["ema9"], info["ema21"], info["ema50"]
    rising = close > previous and close > info["last_open"]
    evidence = {}
    if close >= fast > mid > slow and info["macd"] > info["signal"]:
        evidence["continuation"] = fast - slow
    if mid > slow and prior[-2][3] > previous >= slow and previous < fast and rising and close > mid:
        evidence["pullback"] = mid - slow
    if high > low and close > high and info["relative_volume"] > 1:
        evidence["breakout"] = close - high
    # Require an oscillating range with repeated visits to both outer thirds.
    width = high - low
    if (info["regime"] == "range" and width > 0 and low < close <= low + width / 2
            and previous <= low + width / 3 and rising):
        zones = []
        for bar in prior:
            if bar[3] <= low + width / 3:
                zone = "low"
            elif bar[3] >= high - width / 3:
                zone = "high"
            else:
                continue
            if not zones or zones[-1] != zone:
                zones.append(zone)
        if len(zones) >= 4:
            evidence["range_recovery"] = high - close
    info["setups"] = list(evidence)
    if evidence:
        info["score"] = max(evidence.values()) / close - 2 * friction
    else:
        info["reason"] = "no setup"
    return info


def shortlist(rows, active, limit=3):
    if active:
        return [r for r in rows if r["symbol"] == active]
    ranked = sorted((r for r in rows if r["eligible"] and not r["reason"]),
                    key=lambda r: (-r["score"], r["symbol"]))
    for rank, row in enumerate(ranked, 1):
        row["rank"] = rank
    for row in ranked[limit:]:
        row["reason"] = "rank"
    return ranked[:limit]


def compact(doc, selected, schema=HYBRID):
    fields = FLEX_MARKET if schema in (FLEX, EXPERIMENTAL) else HYBRID_MARKET

    def summary(row):
        return {key: (round(value, 10) if isinstance(value, Decimal) else value)
                for key, value in row.items() if key in fields}

    return dict(doc, schema=schema, markets=[summary(row) for row in selected])
