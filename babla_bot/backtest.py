"""Chronological hourly spot simulation with next-open execution."""

from __future__ import annotations

import csv
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

from .models import Candle, D, HOUR_MS, Instrument, ONE, Portfolio, ZERO, floor_step
from .reporting import build_report, json_ready
from .risk import RiskRejected, buy_fill, check_buy_exit, sell_quantity, size_buy, update_day
from .strategy import crossover, ema_values

if TYPE_CHECKING:
    from .config import Settings


def validate_candles(candles: list[Candle]) -> None:
    if not candles:
        raise ValueError("Нет свечей")
    previous = None
    for candle in candles:
        if candle.timestamp < 0 or candle.timestamp % HOUR_MS:
            raise ValueError("Время свечи должно быть началом часа UTC в миллисекундах")
        values = (candle.open, candle.high, candle.low, candle.close)
        if any(not value.is_finite() or value <= ZERO for value in values):
            raise ValueError("OHLC должны быть конечными положительными Decimal")
        if candle.low > min(candle.open, candle.close) or candle.high < max(candle.open, candle.close) or candle.low > candle.high:
            raise ValueError("Нарушены ограничения OHLC")
        if not candle.volume.is_finite() or candle.volume < ZERO:
            raise ValueError("Объём свечи не может быть отрицательным")
        if previous is not None and candle.timestamp - previous != HOUR_MS:
            raise ValueError("Свечи должны строго возрастать с шагом один час, без дублей и пропусков")
        previous = candle.timestamp


def load_candles(path: str | Path) -> list[Candle]:
    """Read strict CSV; do not silently sort, fill gaps or discard invalid rows."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"timestamp", "open", "high", "low", "close", "volume"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("CSV должен содержать timestamp,open,high,low,close,volume")
        candles = []
        for number, row in enumerate(reader, start=2):
            try:
                candles.append(Candle(int(row["timestamp"]), *(D(row[key]) for key in ("open", "high", "low", "close", "volume"))))
            except (ValueError, ArithmeticError, TypeError, KeyError) as exc:
                raise ValueError(f"Некорректная строка CSV {number}") from exc
    validate_candles(candles)
    return candles


def save_candles(path: str | Path, candles: list[Candle]) -> None:
    validate_candles(candles)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("timestamp", "open", "high", "low", "close", "volume"))
        for candle in candles:
            writer.writerow((candle.timestamp, candle.open, candle.high, candle.low, candle.close, candle.volume))


def _execution_price(price: Decimal, side: str, settings: Settings) -> Decimal:
    half_spread = settings.simulation_spread_bps / D("20000")
    slippage = settings.max_slippage_bps / D("10000")
    if side == "Buy":
        return price * (ONE + half_spread) * (ONE + slippage)
    return price * (ONE - half_spread) * (ONE - slippage)


def _buy(state: Portfolio, notional: Decimal, price: Decimal, instrument: Instrument, settings: Settings) -> tuple[Decimal, Decimal]:
    quantity, spent = buy_fill(notional, price, instrument)
    if (quantity <= ZERO or quantity < instrument.min_qty or quantity > instrument.max_qty
            or notional < instrument.min_notional or spent < instrument.min_notional):
        raise RiskRejected("Размер покупки после округления ниже минимума биржи или выше максимума")
    if spent > state.cash:
        raise RiskRejected("Недостаточно выделенного виртуального баланса")
    # Typical spot buy fee is charged in received BTC. The actual adapter reads
    # exchange-provided fee currency; this is an explicit simulation assumption.
    fee = quantity * settings.fee_rate
    received = quantity - fee
    state.cash -= spent
    state.btc += received
    state.cost_basis += spent
    state.trades_today += 1
    return quantity, fee


def _sell(state: Portfolio, price: Decimal, instrument: Instrument, settings: Settings) -> tuple[Decimal, Decimal] | None:
    quantity = sell_quantity(state.btc, price, instrument, settings.fee_rate,
                             reserve_base_fee=True)
    if quantity is None:
        return None
    proceeds = quantity * price
    fee = proceeds * settings.fee_rate
    allocated_cost = state.cost_basis * quantity / state.btc
    state.cash += proceeds - fee
    state.realized_pnl += proceeds - fee - allocated_cost
    state.cost_basis -= allocated_cost
    state.btc -= quantity
    state.trades_today += 1
    return quantity, fee


def _point(state: Portfolio, timestamp: int, price: Decimal) -> dict:
    return {
        "timestamp": timestamp,
        "cash": state.cash,
        "btc": state.btc,
        "equity": state.equity(price),
        "realized_pnl": state.realized_pnl,
    }


def _benchmark(candles: list[Candle], settings: Settings, instrument: Instrument) -> dict:
    state = Portfolio(cash=settings.initial_capital)
    buy_price = _execution_price(candles[0].open, "Buy", settings)
    buy_notional = floor_step(settings.initial_capital, instrument.quote_step)
    try:
        _buy(state, buy_notional, buy_price, instrument, settings)
    except RiskRejected:
        return {"buy_and_hold_profit_usdt": ZERO, "buy_and_hold_mark_to_market_profit_usdt": ZERO,
                "hold_usdt_profit_usdt": ZERO, "buy_and_hold_executed": False,
                "note": "Бюджет buy-and-hold ниже биржевого минимума после округления."}
    mark_to_market_profit = state.equity(candles[-1].close) - settings.initial_capital
    final_price = _execution_price(candles[-1].close, "Sell", settings)
    sold = _sell(state, final_price, instrument, settings)
    # Residual dust remains marked at the simulated bid, fee reserved on the
    # hypothetical dust conversion. It cannot be assumed actually sellable.
    residual = state.btc * final_price * (ONE - settings.fee_rate)
    return {
        "buy_and_hold_profit_usdt": state.cash + residual - settings.initial_capital,
        "buy_and_hold_mark_to_market_profit_usdt": mark_to_market_profit,
        "hold_usdt_profit_usdt": ZERO,
        "buy_and_hold_executed": True,
        "buy_and_hold_exit_executed": sold is not None,
        "buy_and_hold_dust_btc": state.btc,
        "note": "Включены комиссии BTC при покупке и USDT при продаже, спред, проскальзывание; остаток dust оценён модельно.",
    }


def _simulate(candles: list[Candle], warmup: list[Candle], settings: Settings, instrument: Instrument) -> dict:
    state = Portfolio(cash=settings.initial_capital, peak_equity=settings.initial_capital)
    points = [_point(state, candles[0].timestamp, candles[0].open)]
    trades = []
    skipped = []
    all_candles = warmup + candles
    closes = [candle.close for candle in all_candles]
    fast_values = ema_values(closes, settings.fast_ema)
    slow_values = ema_values(closes, settings.slow_ema)
    position_open = False
    for offset, candle in enumerate(candles, start=len(warmup)):
        update_day(state, candle.timestamp, candle.open)
        decision = "hold"
        # EMA values at indexes <= offset-1 use only closed candles. Computing
        # the arrays once is O(n) and cannot let future values change a prefix.
        if offset >= settings.slow_ema + 1:
            decision = crossover(fast_values[offset - 2], slow_values[offset - 2], fast_values[offset - 1], slow_values[offset - 1])
        previous_timestamp = all_candles[offset - 1].timestamp + HOUR_MS if offset else None
        if decision == "sell" and position_open:
            price = _execution_price(candle.open, "Sell", settings)
            sale = _sell(state, price, instrument, settings)
            if sale is not None:
                qty, fee = sale
                trades.append({"side": "Sell", "timestamp": candle.timestamp, "signal_timestamp": previous_timestamp,
                               "qty": qty, "price": price, "fee": fee, "fee_coin": "USDT", "reason": "EMA"})
                remaining = state.btc
                sellable = (remaining > ZERO and sell_quantity(
                    remaining, price, instrument, settings.fee_rate,
                    reserve_base_fee=True) is not None)
                position_open = bool(sellable)
            else:
                skipped.append({"timestamp": candle.timestamp, "reason": "Продажа ниже биржевого минимума; BTC остаётся на балансе"})
        elif decision == "buy" and not position_open:
            price = _execution_price(candle.open, "Buy", settings)
            reference = candle.open * (ONE + settings.simulation_spread_bps / D("20000"))
            try:
                notional = size_buy(state, reference, instrument, settings, settings.simulation_spread_bps)
                check_buy_exit(notional, price, instrument, settings, settings.simulation_spread_bps, state)
                quantity, fee = _buy(state, notional, price, instrument, settings)
            except RiskRejected as exc:
                skipped.append({"timestamp": candle.timestamp, "reason": str(exc)})
            else:
                position_open = True
                trades.append({"side": "Buy", "timestamp": candle.timestamp, "signal_timestamp": previous_timestamp,
                               "qty": quantity, "price": price, "fee": fee, "fee_coin": "BTC", "reason": "EMA"})
        # A stop is active immediately after the entry at this candle's open.
        # A gap through the stop fills at the worse open; an intrabar touch at
        # the stop price pays the same spread/slippage as any market exit.
        if position_open and state.btc > ZERO:
            entry = state.cost_basis / state.btc
            stop = entry * (ONE - settings.stop_pct)
            if candle.low <= stop:
                raw_price = min(candle.open, stop)
                price = _execution_price(raw_price, "Sell", settings)
                sale = _sell(state, price, instrument, settings)
                if sale is not None:
                    qty, fee = sale
                    trades.append({"side": "Sell", "timestamp": candle.timestamp, "signal_timestamp": candle.timestamp,
                                   "qty": qty, "price": price, "fee": fee, "fee_coin": "USDT", "reason": "STOP"})
                    remaining = state.btc
                    sellable = (remaining > ZERO and sell_quantity(
                        remaining, price, instrument, settings.fee_rate,
                        reserve_base_fee=True) is not None)
                    position_open = bool(sellable)
                else:
                    skipped.append({"timestamp": candle.timestamp, "reason": "Стоп: остаток BTC ниже биржевого минимума, продажа невозможна"})
        state.peak_equity = max(state.peak_equity, state.equity(candle.close))
        state.last_candle = candle.timestamp
        points.append(_point(state, candle.timestamp + HOUR_MS, candle.close))
    report = build_report(points, state, settings.initial_capital, settings, trades)
    report["benchmarks"] = json_ready(_benchmark(candles, settings, instrument))
    report["trades"] = json_ready(trades)
    report["skipped_orders"] = json_ready(skipped)
    report["candle_count"] = len(candles)
    report["warmup_candles"] = len(warmup)
    report["notes"].append("Просадка backtest измерена по часовым закрытиям; внутрисвечная просадка и её влияние на запрет будущих входов могут быть больше.")
    return report


def run_backtest(
    candles: list[Candle],
    settings: Settings,
    instrument: Instrument,
    split_ratio: Decimal = Decimal(".7"),
) -> dict:
    validate_candles(candles)
    if not ZERO < settings.initial_capital <= D("10"):
        raise ValueError("Начальный капитал должен быть больше 0 и не более 10 USDT")
    split_ratio = D(split_ratio)
    if not ZERO < split_ratio < ONE:
        raise ValueError("Доля периода разработки должна быть между 0 и 1")
    split = int(D(len(candles)) * split_ratio)
    if split <= settings.slow_ema + 1 or len(candles) - split < 2:
        raise ValueError("Недостаточно свечей для прогрева EMA и отдельного периода проверки")
    development = _simulate(candles[:split], [], settings, instrument)
    validation = _simulate(candles[split:], candles[:split], settings, instrument)
    return {
        "symbol": "BTCUSDT",
        "interval_minutes": 60,
        "split_ratio": str(split_ratio),
        "execution_model": {
            "signal": "Только закрытые свечи; исполнение не раньше открытия следующей свечи.",
            "stop": "Внутрисвечной стоп: min(open,stop), затем спред и проскальзывание; при гэпе стоп не гарантирует цену.",
            "buy_fee_coin": "BTC",
            "sell_fee_coin": "USDT",
            "fee_rate": str(settings.fee_rate),
            "spread_bps": str(settings.simulation_spread_bps),
            "slippage_bps": str(settings.max_slippage_bps),
        },
        "development": development,
        "validation": validation,
        "notes": [
            "Оба периода начинают с собственного выделенного капитала; позиции и риск-счётчики между периодами не переносятся.",
            "Проверка использует прошлые свечи периода разработки только для прогрева EMA; параметры не оптимизируются.",
            "Свечи не содержат реальную глубину стакана: спред и проскальзывание заданы моделью, частичные исполнения не моделируются.",
            "Применены переданные ограничения инструмента; исторические изменения минимумов и точностей неизвестны.",
        ],
    }
