"""Build matched offline requests. No SDK, trading account or paid reservation."""
import argparse
import json
from collections import Counter

from . import arena, arena_ai, hybrid, multi_context
from .hybrid_replay import SYMBOL, inputs
from .models import D, HOUR_MS, Portfolio
from .multi_demo import select_batch
from .risk import RiskRejected, size_buy


def scenarios():
    """Sixty closed hourly bars per snapshot. No future outcome is passed to the selector."""
    def bars(prices):
        previous = prices[0]
        rows = []
        for close in prices:
            rows.append([D(previous), D(max(previous, close)) + D(".25"),
                         D(min(previous, close)) - D(".25"), D(close), D(10)])
            previous = close
        return rows

    trend = list(range(100, 160))
    sideways = [100, 102, 100, 98] * 15
    yield "uptrend", bars(trend)
    yield "pullback", bars(trend[:-4] + [155, 153, 151, 154])
    breakout = bars(sideways[:-1] + [103])
    breakout[-1][4] = D(20)
    yield "breakout", breakout
    failed = bars(sideways[:-1] + [100])
    failed[-1][1] = D(103)
    failed[-1][4] = D(20)
    yield "false_breakout", failed
    yield "range", bars([99] * 40 + sideways[40:-2] + [98, 99])
    yield "downtrend", bars(trend[::-1])
    yield "shock", bars(trend[:-1] + [180])


def paired(doc, screened):
    """Reuse the risk snapshot, never buy or reserve. None is an explicit skip."""
    batches = {}
    for mode, rows in screened.items():
        selected, payload, batch = select_batch(doc, rows, mode)
        batches[mode] = batch(arena.encode(payload)) if selected else None
    return {"prompt": (batches[multi_context.HYBRID], batches["prompt"]),
            "selection": (batches["selection"], batches[multi_context.FLEX])}


def snapshot(bars, instrument, settings, *, closed_ms=None):
    state = Portfolio(settings.initial_capital, peak_equity=settings.initial_capital)
    price = bars[-1][3]
    half = settings.simulation_spread_bps / 20000
    market = dict(symbol=SYMBOL, ask=price * (1 + half), bid=price * (1 - half),
                  min_usdt=instrument.min_notional, ohlcv=bars)
    try:
        amount = size_buy(state, market["ask"], instrument, settings, settings.simulation_spread_bps)
        rejection = None
    except RiskRejected as exc:
        amount, rejection = D(0), str(exc)
    doc = dict(minutes=60, closed_ms=closed_ms if closed_ms is not None else len(bars) * HOUR_MS, positions={}, active=None,
               cash_usdt=state.cash, equity_usdt=state.cash, entries_left=settings.max_trades_per_day // 2,
               fee_rate=settings.fee_rate, slippage_bps=settings.max_slippage_bps, stop_pct=settings.stop_pct)
    screened = {}
    for mode in (multi_context.HYBRID, "selection", multi_context.FLEX):
        screened[mode] = [hybrid.screen(market, amount, rejection, settings.fee_rate,
                                        settings.max_slippage_bps, flexible=mode in ("selection", multi_context.FLEX),
                                        legacy_selection=mode == "selection")]
    screened["prompt"] = [dict(row) for row in screened[multi_context.HYBRID]]
    return paired(doc, screened), screened[multi_context.FLEX][0]


def describe(context):
    if context is None:
        return None
    return dict(prompt_sha256=arena.digest(arena_ai.system_prompt(context)),
                context_sha256=arena.digest(context), input_bound=arena_ai.input_bound(context))


def compare_flat(candles, start, instrument, settings):
    """Fixed HOLD state for every arm. Count skips and payload bounds before any limits."""
    from .backtest import validate_candles

    if not hybrid.MIN_BARS <= start < len(candles):
        raise ValueError("Недостаточно данных")
    validate_candles(candles[start - hybrid.MIN_BARS:])
    coverage, total_bytes = Counter(), Counter()
    for i in range(start, len(candles)):
        bars = [[b.open, b.high, b.low, b.close, b.volume] for b in candles[i - hybrid.MIN_BARS:i]]
        pairs, _ = snapshot(bars, instrument, settings, closed_ms=candles[i].timestamp)
        a, b = pairs["prompt"]
        if a != b:
            raise ValueError("Разные входные контексты A/B")
        old, new = pairs["selection"]
        if old is not None and new is not None and arena_ai.system_prompt(old) != arena_ai.system_prompt(new):
            raise ValueError("Разные промпты при сравнении отбора")
        key = ("both" if old and new else "legacy_only" if old else "flex_only" if new else "neither")
        coverage[key] += 1
        for arm, ctx in (("v3", a), ("prompt", b), ("selection", old), ("v4", new)):
            if ctx:
                total_bytes[arm] += len((arena_ai.system_prompt(ctx) + ctx).encode("utf-8"))
    return dict(windows=len(candles) - start, coverage=coverage, input_bytes=total_bytes, sent=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true", help="Парные окна последней части BTCUSDT")
    args = parser.parse_args()
    candles, instrument, settings = inputs()
    if args.history:
        print(json.dumps(compare_flat(candles, len(candles) * 7 // 10, instrument, settings)))
        return
    for name, bars in scenarios():
        pairs, row = snapshot(bars, instrument, settings)
        print(json.dumps(dict(scenario=name, regime=row["regime"], setups=row["setups"],
                              reason=row["reason"], sent=False, model_action=None,
                              pairs={test: [describe(ctx) for ctx in pair] for test, pair in pairs.items()})))


if __name__ == "__main__":
    main()
