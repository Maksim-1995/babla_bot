"""Offline BTCUSDT replay. No client, environment, journal or provider."""
import argparse
import json
from collections import Counter
from pathlib import Path

from . import hybrid, multi_context
from .backtest import _buy, _execution_price, _sell, load_candles, run_backtest, validate_candles
from .config import Settings
from .models import D, Instrument, Portfolio, ZERO
from .risk import RiskRejected, is_unsellable_dust, size_buy, update_day

SYMBOL = "BTCUSDT"


def stub(context):
    """Same explicit stub policy on both lists, irrespective of model quality."""
    if context["active"]:
        action = "SELL" if context["markets"][0]["regime"] == "down" else "HOLD"
    else:
        action = "BUY" if any(r["eligible"] and r["regime"] == "up"
                              for r in context["markets"]) else "HOLD"
    raw = json.dumps(dict(action=action, symbol=None if action == "HOLD" else SYMBOL))
    return multi_context.decision(raw, [SYMBOL], context["active"])[0]


def simulate(candles, start, end, instrument, settings, hybrid_filter, decide=stub, *,
             version=None, trace=None):
    """Boolean filter retained for callers of the original two-profile replay."""
    version = version or (multi_context.HYBRID if hybrid_filter else multi_context.VERSION)
    if version not in (multi_context.VERSION, multi_context.HYBRID, multi_context.FLEX):
        raise ValueError("Неизвестный профиль replay")
    if not hybrid.MIN_BARS <= start < end <= len(candles):
        raise ValueError("Требуются прогрев и непустой период replay")
    validate_candles(candles[start - hybrid.MIN_BARS:end])
    state = Portfolio(settings.initial_capital, peak_equity=settings.initial_capital)
    active = False
    equity = state.cash
    calls = entries = exits = stops = eligible = 0
    drawdown = ZERO
    rejected_at_open = 0
    rejected = Counter()
    regimes, exclusions, setups, decisions = Counter(), Counter(), Counter(), Counter()
    fees = ZERO
    potential = 0
    for i in range(start, end):
        previous, bar = candles[i - 1], candles[i]
        update_day(state, bar.timestamp, previous.close)
        half = settings.simulation_spread_bps / 20000
        ask = previous.close * (1 + half)
        amount, reason = ZERO, "position"
        # This one-position simulation has one normal or protective exit per entry.
        if not active and state.trades_today + 2 > settings.max_trades_per_day:
            reason = "exit reserve"
        elif not active:
            try:
                amount = size_buy(state, ask, instrument, settings, settings.simulation_spread_bps)
                reason = None
                eligible += 1
            except RiskRejected as exc:
                reason = str(exc)
        if not active and reason:
            rejected[reason] += 1
        market = dict(symbol=SYMBOL, ask=ask, bid=previous.close * (1 - half),
                      min_usdt=instrument.min_notional,
                      ohlcv=[[c.open, c.high, c.low, c.close, c.volume]
                             for c in candles[i - hybrid.MIN_BARS:i]])
        row = hybrid.screen(market, amount, reason, settings.fee_rate,
                            settings.max_slippage_bps, active=active, holding=state.btc,
                            flexible=version == multi_context.FLEX)
        position = SYMBOL if active else None
        row["risk_rejection"] = reason
        if version == multi_context.VERSION:
            row["reason"] = reason
            candidates = [row]  # v2 sends the whole packet even when blocked
        else:
            candidates = hybrid.shortlist([row], position)
        entry = bool(amount and candidates and not active)
        potential += entry
        regimes[row["regime"]] += 1
        if entry:
            setups.update(row.get("setups", ["unfiltered" if version == multi_context.VERSION else "continuation"]))
        elif not active:
            exclusions[row["reason"]] += 1
        action = None
        rejection = reason if not active else None
        if candidates:
            calls += 1
            action = decide(dict(markets=candidates, active=position))
            decisions[action] += 1
            if action == "BUY" and not amount:
                rejection = reason
        if active and action == "SELL":
            price = _execution_price(bar.open, "Sell", settings)
            sale = _sell(state, price, instrument, settings)
            if sale:
                fees += sale[1]
                exits += 1
                active = not is_unsellable_dust(state.btc, price, instrument, settings.fee_rate)
        elif not active and action == "BUY" and amount:
            try:
                current = size_buy(state, bar.open * (1 + half), instrument, settings,
                                   settings.simulation_spread_bps, max_notional=amount)
                price = _execution_price(bar.open, "Buy", settings)
                _, fee = _buy(state, current, price, instrument, settings)
                fees += fee * price
                entries += 1
                active = True
            except RiskRejected as exc:
                # The opening gap may invalidate the previous close's size.
                rejected_at_open += 1
                rejection = str(exc)
        if active:
            stop = state.cost_basis / state.btc * (1 - settings.stop_pct)
            if bar.low <= stop:
                price = _execution_price(min(stop, bar.open), "Sell", settings)
                sale = _sell(state, price, instrument, settings)
                if sale:
                    fees += sale[1]
                    exits += 1
                    stops += 1
                    active = not is_unsellable_dust(state.btc, price, instrument, settings.fee_rate)
        if trace:
            trace(dict(closed_ms=bar.timestamp, version=version, checked=1, eligible=int(bool(amount)),
                       candidates=int(entry), markets=[row], listed=[r["symbol"] for r in candidates],
                       would_request=bool(candidates), sent=False, model_action=None, stub_action=action,
                       risk_rejection=rejection, regime=row["regime"], setups=row.get("setups", []),
                       exclusion_reason=(row["reason"] if (not entry and not active) else None),
                       score=row.get("score"), rank=row.get("rank")))
        equity = state.equity(bar.close)
        state.peak_equity = max(state.peak_equity, equity)
        drawdown = max(drawdown, 1 - equity / state.peak_equity)
    return dict(windows=end - start, eligible=eligible, calls=calls, buys=entries,
                sells=exits, stops=stops, equity=equity, pnl=equity - settings.initial_capital,
                realized=state.realized_pnl, drawdown=drawdown, active=active,
                rejected_at_open=rejected_at_open, rejections=rejected, fees_usdt=fees,
                potential_entries=potential, checked=end-start, excluded=sum(exclusions.values()),
                exclusions=exclusions, regimes=regimes, setups=setups, stub_actions=decisions,
                sent=0, model_actions={})


def inputs():
    bars = load_candles("data/btcusdt-1h.csv")
    raw = json.loads(Path("data/instrument.json").read_text())
    if raw["symbol"] != SYMBOL or raw["category"] != "spot":
        raise ValueError("Требуются фильтры спота BTCUSDT")
    instrument = Instrument(**{k: D(v) for k, v in raw.items() if k in Instrument.__dataclass_fields__})
    settings = Settings(mode="backtest", max_trades_per_day=12)
    return bars, instrument, settings


def log(event):
    print(json.dumps(event, default=str, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", action="store_true", help="JSON для каждого окна")
    args = parser.parse_args()
    bars, instrument, settings = inputs()
    baseline = run_backtest(bars, settings, instrument)
    split = len(bars) * 7 // 10
    for name, start, end in (("development", hybrid.MIN_BARS, split), ("validation", split, len(bars))):
        print(name, "USDT", settings.initial_capital, bars[start].timestamp, bars[end - 1].timestamp)
        print(name, "EMA", baseline[name]["net_profit_usdt"], baseline[name]["trade_count"],
              baseline[name]["max_drawdown_pct"], baseline[name]["benchmarks"])
        for version in (multi_context.VERSION, multi_context.HYBRID, multi_context.FLEX):
            result = simulate(bars, start, end, instrument, settings, False,
                              version=version, trace=log if args.trace else None)
            flat = simulate(bars, start, end, instrument, settings, False, lambda _: "HOLD", version=version)
            result.update(hold_calls=flat["calls"], hold_entries=flat["potential_entries"],
                          hold_setups=flat["setups"])
            print(name, version, json.dumps(result, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
