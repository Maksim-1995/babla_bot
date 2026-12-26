"""Single-process trading loop. Unknown state fails closed and stays recoverable."""

import hashlib
import json
import signal as os_signal
import time
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path

from .config import Settings
from .models import D, HOUR_MS, ZERO, floor_step
from .risk import RiskRejected, size_buy, update_day
from .strategy import signal


def validate_market(candles, quote, server_ms, slow_ema, *, clock=None):
    if abs(int((clock or time.time)() * 1000) - server_ms) > 5000:
        raise ValueError("Часы компьютера расходятся с Bybit больше чем на 5 секунд; синхронизируйте NTP")
    if quote.bid <= ZERO or quote.ask < quote.bid or abs(server_ms - quote.timestamp) > 15000:
        raise ValueError("Недостоверная или устаревшая котировка")
    closed = [c for c in candles if c.timestamp + HOUR_MS <= server_ms]
    if len(closed) < slow_ema + 1:
        raise ValueError("Недостаточно закрытых свечей")
    if server_ms - (closed[-1].timestamp + HOUR_MS) >= HOUR_MS:
        raise ValueError("Последняя закрытая свеча устарела")
    for i, candle in enumerate(closed):
        if candle.timestamp % HOUR_MS or min(candle.open, candle.high, candle.low, candle.close) <= ZERO:
            raise ValueError("Некорректная часовая свеча")
        if not candle.low <= min(candle.open, candle.close) <= max(candle.open, candle.close) <= candle.high:
            raise ValueError("Некорректные OHLC")
        if i and candle.timestamp - closed[i - 1].timestamp != HOUR_MS:
            raise ValueError("Пропущены или дублируются часовые свечи")
    return closed


def _write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def run(settings: Settings, *, once=False, max_iterations=None, client=None):
    from .exchange import BybitClient
    from .execution import Executor, PaperExecutor, TradingHalt
    from .reporting import build_report
    from .storage import ProcessLock, Storage

    settings.data_dir.mkdir(parents=True, exist_ok=True)
    state_path = settings.data_dir / f"{settings.mode}.sqlite3"
    stopped = False

    def stop(_signum, _frame):
        nonlocal stopped
        stopped = True

    previous_handlers = {}
    for sig in (os_signal.SIGINT, os_signal.SIGTERM):
        previous_handlers[sig] = os_signal.signal(sig, stop)
    storage = None
    effective = settings
    points = []
    last_price = None
    report_path = settings.data_dir / f"{settings.mode}-report.json"

    def report():
        if storage is None or not points:
            return
        snapshot = storage.portfolio()
        payload = build_report(points, snapshot, settings.initial_capital, effective, storage.executed_orders())
        payload["mode"] = settings.mode
        payload["bot_btc"] = str(snapshot.btc)
        payload["pending_orders"] = storage.pending_orders()
        if points[-1].get("timestamp_source") == "local_shutdown":
            payload["notes"].append(
                "Последняя оценка восстановлена из подтверждённых исполнений по последней известной котировке; "
                "время взято с компьютера при остановке, новый рыночный снимок не подтверждён."
            )
        _write_json(report_path, payload)

    def final_snapshot():
        state = storage.portfolio()
        print(f"Остановка: BTC бота={state.btc}; виртуальный/выделенный USDT={state.cash}; "
              f"активных или неизвестных заявок={len(storage.pending_orders())}. Позиция автоматически не закрывается.")
        if last_price is not None:
            if points and any(D(points[-1][key]) != getattr(state, key)
                              for key in ("cash", "btc", "realized_pnl")):
                # A fill can be durable even if the following API read fails.
                # Preserve those known holdings without inventing a fresh quote.
                point = {"timestamp": max(int(time.time() * 1000), int(points[-1]["timestamp"])),
                         "cash": str(state.cash), "btc": str(state.btc),
                         "equity": str(state.equity(last_price)), "realized_pnl": str(state.realized_pnl),
                         "timestamp_source": "local_shutdown"}
                storage.add_point(point)
                points.append(point)
            report()

    try:
        with ExitStack() as resources:
            resources.enter_context(ProcessLock(settings.data_dir / f"{settings.mode}.lock"))
            storage = Storage(state_path, settings.mode, settings.initial_capital)
            # LIFO cleanup: report while the DB and process lock are still open,
            # close SQLite even if reporting fails, then release the lock.
            resources.callback(storage.close)
            resources.callback(final_snapshot)
            if settings.mode in {"demo", "live"}:
                storage.bind_identity(hashlib.sha256(settings.api_key.encode()).hexdigest())
            config = asdict(settings)
            fingerprint_fields = ["initial_capital", "fast_ema", "slow_ema", "stop_pct"]
            fingerprint = json.dumps({key: str(config[key]) for key in fingerprint_fields}, sort_keys=True)
            previous_config = storage.get_meta("strategy_config")
            if previous_config and previous_config != fingerprint and (storage.portfolio().btc or storage.pending_orders()):
                raise TradingHalt("Нельзя менять капитал/EMA/стоп при позиции или незавершённой заявке")
            storage.set_meta("strategy_config", fingerprint)
            # Append-only SQLite observations avoid rewriting the whole history
            # on every poll. Read the series only when constructing a report.
            points = storage.equity_points()
            client = client or BybitClient(settings.mode, settings.api_key, settings.api_secret)
            initial_instrument = client.get_instrument()
            if settings.mode != "paper":
                # Account fees may be higher than the explicitly configured estimate.
                # Demo's supported private endpoints do not include fee-rate.
                actual_fee = client.fee_rate() if settings.mode == "live" else settings.fee_rate
                effective = replace(settings, fee_rate=max(settings.fee_rate, actual_fee))
                executor = Executor(client, storage, settings.max_slippage_bps,
                                    fee_rate=effective.fee_rate, instrument=initial_instrument)
                executor.recover()
                executor.reconcile()
            else:
                executor = PaperExecutor(storage, settings.fee_rate, settings.max_slippage_bps,
                                         instrument=initial_instrument)
                executor.recover()
            iterations = 0
            print(f"Режим {settings.mode}; начальный капитал {settings.initial_capital} USDT; состояние {state_path}")
            while not stopped:
                if settings.mode == "live":
                    effective = replace(settings, fee_rate=max(settings.fee_rate, client.fee_rate()))
                    executor.fee_rate = effective.fee_rate
                if settings.mode != "paper":
                    executor.recover()
                    executor.reconcile()
                now = client.server_time()
                if points and now < int(points[-1]["timestamp"]):
                    raise TradingHalt("Время Bybit меньше последнего наблюдения; новые сделки приостановлены")
                candles = client.get_candles(limit=min(1000, max(200, settings.slow_ema * 10)))
                quote = client.get_quote()
                closed = validate_market(candles, quote, now, settings.slow_ema)
                instrument = client.get_instrument()
                executor.instrument = instrument
                last_price = quote.bid
                state = storage.portfolio()
                update_day(state, now, quote.bid)
                storage.save_portfolio(state)
                if not points:
                    initial_point = {"timestamp": now, "cash": str(state.cash), "btc": str(state.btc),
                                     "equity": str(state.equity(quote.bid)), "realized_pnl": str(state.realized_pnl)}
                    storage.add_point(initial_point)
                    points.append(initial_point)
                latest = closed[-1].timestamp
                new_candle = latest > state.last_candle
                decision = "hold"
                if new_candle:
                    decision = signal(closed, settings.fast_ema, settings.slow_ema)
                    # Consume signal durably before attempting any external mutation.
                    state.last_candle = latest
                    storage.save_portfolio(state)
                stop_price = (state.cost_basis / state.btc) * (1 - settings.stop_pct) if state.btc > ZERO else ZERO
                side, qty = None, ZERO
                tradeable = state.btc >= instrument.qty_step and state.btc * quote.bid >= instrument.min_notional
                if tradeable and (quote.bid <= stop_price or decision == "sell"):
                    # Leave enough bot-owned BTC for a possible base-currency fee.
                    qty = floor_step(min(state.btc / (1 + effective.fee_rate), instrument.max_qty), instrument.qty_step)
                    if qty <= ZERO or qty < instrument.min_qty or qty * quote.bid < instrument.min_notional:
                        print("Остаток BTC меньше минимума продажи Bybit; пополнение для выхода не выполняется")
                    else:
                        side = "Sell"
                elif decision == "buy":
                    try:
                        qty = size_buy(state, quote.ask, instrument, effective, quote.spread_bps)
                        side = "Buy"
                    except RiskRejected as exc:
                        print(f"Покупка пропущена: {exc}")
                if side:
                    submission_time = client.server_time()
                    validate_market(closed, quote, submission_time, settings.slow_ema)
                    # SIGTERM may arrive during a read-only API request.
                    if stopped:
                        break
                    if settings.mode == "paper":
                        link = executor.submit(side, qty, submission_time, quote)
                    else:
                        link = executor.submit(side, qty, submission_time)
                        executor.recover()
                    print(f"Заявка {side}, {qty} {'USDT' if side == 'Buy' else 'BTC'}; id={link}")
                snapshot_time = client.server_time()
                state = storage.portfolio()
                point = {"timestamp": snapshot_time, "cash": str(state.cash), "btc": str(state.btc),
                         "equity": str(state.equity(quote.bid)), "realized_pnl": str(state.realized_pnl)}
                # Keep every observation, including partial executions and intrahour drawdown.
                points.append(point)
                storage.add_point(point)
                if new_candle or side or once:
                    report()
                iterations += 1
                if once or (max_iterations is not None and iterations >= max_iterations):
                    break
                # Interruptible sleep lets SIGTERM preserve SQLite and the final report.
                deadline = time.monotonic() + settings.poll_seconds
                while not stopped and time.monotonic() < deadline:
                    time.sleep(min(0.5, max(0, deadline - time.monotonic())))
    finally:
        for sig, handler in previous_handlers.items():
            os_signal.signal(sig, handler)
    return report_path
