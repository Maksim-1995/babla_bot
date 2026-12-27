"""Single-process trading loop. Unknown state fails closed and stays recoverable."""

import json
import signal as os_signal
import threading
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

from .config import Settings
from .models import D, HOUR_MS, ZERO
from .risk import RiskRejected, check_buy_exit, sell_quantity, size_buy, update_day
from .strategy import signal


class MarketDataError(ValueError):
    """Public data is missing, stale or inconsistent; no order may use it."""


def validate_market(candles, quote, server_ms, slow_ema, *, clock=None):
    if abs(int((clock or time.time)() * 1000) - server_ms) > 5000:
        raise MarketDataError("Часы компьютера расходятся с Bybit больше чем на 5 секунд; синхронизируйте NTP")
    if quote.bid <= ZERO or quote.ask < quote.bid or abs(server_ms - quote.timestamp) > 15000:
        raise MarketDataError("Недостоверная или устаревшая котировка")
    closed = [c for c in candles if c.timestamp + HOUR_MS <= server_ms]
    if len(closed) < slow_ema + 1:
        raise MarketDataError("Недостаточно закрытых свечей")
    if server_ms - (closed[-1].timestamp + HOUR_MS) >= HOUR_MS:
        raise MarketDataError("Последняя закрытая свеча устарела")
    for i, candle in enumerate(closed):
        if candle.timestamp % HOUR_MS or min(candle.open, candle.high, candle.low, candle.close) <= ZERO:
            raise MarketDataError("Некорректная часовая свеча")
        if not candle.low <= min(candle.open, candle.close) <= max(candle.open, candle.close) <= candle.high:
            raise MarketDataError("Некорректные OHLC")
        if i and candle.timestamp - closed[i - 1].timestamp != HOUR_MS:
            raise MarketDataError("Пропущены или дублируются часовые свечи")
    return closed


class ProtectionWatchdog:
    """Independent timer warning when the loop stops refreshing market data."""

    def __init__(self, seconds, *, notify=print, clock=time.monotonic):
        self.seconds = float(seconds)
        self.notify = notify
        self.clock = clock
        self.last = self.clock()
        self.warned = False
        self._stop = threading.Event()
        self._thread = None

    def touch(self, now=None):
        self.last = self.clock() if now is None else now
        self.warned = False

    def check(self, now=None):
        now = self.clock() if now is None else now
        if self.seconds > 0 and now - self.last > self.seconds and not self.warned:
            self.warned = True
            self.notify(
                "ВНИМАНИЕ: контроль позиции не получал свежих данных более "
                + str(int(self.seconds)) + " с; проверьте процесс, сеть и биржу. "
                "Защитный стоп без свежих данных не гарантируется.")
            return False
        return True

    def start(self):
        if self.seconds <= 0:
            return
        def loop():
            while not self._stop.wait(min(max(self.seconds / 2, 0.05), 1.0)):
                self.check()
        self._thread = threading.Thread(target=loop, name="babla-watchdog", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)


def _write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def run(settings: Settings, *, once=False, max_iterations=None, client=None, resume_entries=False):
    from .exchange import BybitClient, ExchangeError
    from .execution import (PaperExecutor, SubmissionAborted, TradingHalt,
                            create_private_executor, entries_blocked, refresh_dust,
                            validate_private_settings)
    from .reporting import build_report
    from .storage import ProcessLock, Storage

    if settings.mode != "paper":
        validate_private_settings(settings)
    elif getattr(client, "mode", "paper") != "paper":
        raise ValueError("Paper требует публичный клиент")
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
    watchdog = None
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
        if state.btc > ZERO or storage.pending_orders():
            print("ВНИМАНИЕ: пока процесс остановлен, программный стоп не работает; "
                  "сверьте заявки и баланс перед перезапуском или ручным вмешательством.")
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

            def record_failure(exc_type, exc, _traceback):
                if exc_type is not None and not issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
                    reason = str(exc) if isinstance(exc, (TradingHalt, ExchangeError, MarketDataError)) else exc_type.__name__
                    storage.halt(reason)

            resources.push(record_failure)
            resources.callback(final_snapshot)
            watchdog = ProtectionWatchdog(max(settings.watchdog_seconds, 2 * settings.poll_seconds))
            watchdog.start()
            if storage.get_meta("block_entries", "0") != "0" or storage.get_meta("halt_reason"):
                print("Новые входы заблокированы до ручной сверки.",
                      storage.get_meta("halt_reason", ""))
            fingerprint_fields = ["initial_capital", "fast_ema", "slow_ema", "stop_pct"]
            fingerprint = json.dumps({key: str(getattr(settings, key)) for key in fingerprint_fields}, sort_keys=True)
            previous_config = storage.get_meta("strategy_config")
            if previous_config and previous_config != fingerprint and (storage.portfolio().btc or storage.pending_orders()):
                raise TradingHalt("Нельзя менять капитал/EMA/стоп при позиции или незавершённой заявке")
            storage.set_meta("strategy_config", fingerprint)
            # Append-only SQLite observations avoid rewriting the whole history
            # on every poll. Read the series only when constructing a report.
            points = storage.equity_points()
            if settings.mode in {"demo", "live"}:
                client, executor, effective = create_private_executor(settings, storage, client=client)
            else:
                client = client or BybitClient("paper")
                executor = PaperExecutor(storage, settings.fee_rate, settings.max_slippage_bps,
                                         instrument=client.get_instrument(), settings=settings)
                executor.recover()
            iterations = 0
            print(f"Режим {settings.mode}; начальный капитал {settings.initial_capital} USDT; состояние {state_path}")
            while not stopped:
                acknowledge = resume_entries
                resume_entries = False  # one attempt, never unlock on a later retry
                try:
                    if settings.mode == "live":
                        effective = replace(settings, fee_rate=max(settings.fee_rate, client.fee_rate()))
                        executor.fee_rate = effective.fee_rate
                    if settings.mode != "paper":
                        executor.recover()
                        executor.reconcile()
                    now = client.server_time()
                    if points and now < int(points[-1]["timestamp"]):
                        raise TradingHalt("Время Bybit меньше последнего наблюдения; новые сделки приостановлены")
                    previous_poll = storage.get_meta("last_poll_ts")
                    if previous_poll is not None:
                        try:
                            gap_ms = int(now) - int(previous_poll)
                        except (TypeError, ValueError):
                            gap_ms = None
                        if (gap_ms is not None and gap_ms > watchdog.seconds * 1000
                                and storage.portfolio().btc > ZERO):
                            print(f"ВНИМАНИЕ: позиция оставалась без контроля около {gap_ms // 1000} с; "
                                  "стоп в это время не работал.")
                    candles = client.get_candles(limit=min(1000, max(200, settings.slow_ema * 10)))
                    quote = client.get_quote()
                    closed = validate_market(candles, quote, now, settings.slow_ema)
                    instrument = client.get_instrument()
                    executor.instrument = instrument
                    storage.set_meta("last_poll_ts", now)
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
                    unsafe_remainder = refresh_dust(storage, state.btc, quote.bid, instrument, effective.fee_rate)
                    stop_price = (state.cost_basis / state.btc) * (1 - settings.stop_pct) if state.btc > ZERO else ZERO
                    side, qty = None, ZERO
                    sellable = sell_quantity(state.btc, quote.bid, instrument, effective.fee_rate,
                                             reserve_base_fee=True) if state.btc > ZERO else None
                    if state.btc > ZERO and sellable is None:
                        print("Остаток BTC меньше минимума продажи Bybit; пополнение для выхода не выполняется")
                    previous_exit = storage.get_meta("exit_pending") == "1"
                    pending_exit = previous_exit
                    if state.btc <= ZERO or (sellable is None and not unsafe_remainder):
                        pending_exit = False
                    elif decision == "sell" or quote.bid <= stop_price:
                        pending_exit = True
                    # A consumed candle must never outlive its exit intent on disk.
                    if new_candle or pending_exit != previous_exit:
                        state.last_candle = max(state.last_candle, latest)
                        storage.save_portfolio(state, exit_pending=pending_exit)
                    watchdog.touch()
                    if acknowledge and not stopped:
                        if (settings.block_entries or unsafe_remainder or storage.pending_orders()
                                or storage.get_meta("wallet_warning") or pending_exit):
                            print("Разблокировка отклонена: проверьте запрет входов, позицию, заявки и кошелёк.")
                        else:
                            storage.resume_entries()
                            print("Сверка завершена, оператор разрешил новые входы.")
                    if sellable is not None and pending_exit:
                        qty = sellable
                        side = "Sell"
                    elif decision == "buy" and not pending_exit and not acknowledge:
                        try:
                            if unsafe_remainder or entries_blocked(settings, storage):
                                raise RiskRejected("Новые входы запрещены; защитные выходы разрешены")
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
                        decision_hour = now // HOUR_MS
                        snapshot_state = (state.cash, state.btc, state.cost_basis)
                        decision_instrument = instrument

                        def final_guard(operation, requested_qty, *, _hour=decision_hour,
                                        _state=snapshot_state, _instrument=decision_instrument,
                                        _now=now, _closed=closed):
                            def ensure_running():
                                if stopped:
                                    raise SubmissionAborted("stopped")
                            ensure_running()
                            # Slowest-changing data first; server time last, so the
                            # age of the quote and of the decision is measured at the POST.
                            fresh_instrument = client.get_instrument()
                            ensure_running()
                            fresh_quote = client.get_quote()
                            ensure_running()
                            clock_start = time.monotonic()
                            fresh_time = client.server_time()
                            ensure_running()
                            try:
                                validate_market(_closed, fresh_quote, fresh_time, settings.slow_ema)
                            except ValueError as exc:
                                raise SubmissionAborted(str(exc)) from None
                            if fresh_time // HOUR_MS != _hour:
                                raise SubmissionAborted("час решения изменился")
                            if fresh_time < _now or fresh_time - _now > 15_000:
                                raise SubmissionAborted("решение устарело")
                            current = storage.portfolio()
                            if (current.cash, current.btc, current.cost_basis) != _state:
                                raise SubmissionAborted("Позиция изменилась после решения")
                            if operation == "Buy":
                                if unsafe_remainder or entries_blocked(settings, storage):
                                    raise SubmissionAborted("Новые входы запрещены")
                                try:
                                    allowed = size_buy(current, fresh_quote.ask, fresh_instrument,
                                                       effective, fresh_quote.spread_bps)
                                    worst = fresh_quote.ask * (1 + effective.max_slippage_bps / 10000)
                                    check_buy_exit(D(requested_qty), worst, fresh_instrument, effective,
                                                   fresh_quote.spread_bps, current)
                                except RiskRejected as exc:
                                    raise SubmissionAborted(str(exc)) from None
                                if allowed < D(requested_qty):
                                    raise SubmissionAborted("Лимит риска уменьшился")
                                if fresh_quote.spread_bps > settings.max_spread_bps:
                                    raise SubmissionAborted("Спред превышает лимит")
                            else:
                                allowed = sell_quantity(current.btc, fresh_quote.bid, fresh_instrument,
                                                        effective.fee_rate, reserve_base_fee=True)
                                if allowed is None or D(requested_qty) > allowed:
                                    raise SubmissionAborted("Доступный объём продажи уменьшился")
                            if fresh_instrument != _instrument:
                                raise SubmissionAborted("Фильтры инструмента изменились")

                            def before_post():
                                # Include the final time request and any local delay.
                                elapsed = (time.monotonic() - clock_start) * 1000
                                latest = fresh_time + elapsed
                                if (latest // HOUR_MS != _hour or latest - _now > 15_000
                                        or abs(latest - fresh_quote.timestamp) > 15_000
                                        or abs(time.time() * 1000 - latest) > 5_000):
                                    raise SubmissionAborted("Решение или котировка устарели перед отправкой")
                                ensure_running()

                            before_post()
                            if settings.mode != "paper":
                                executor.before_post = before_post
                            return D(requested_qty), fresh_time, fresh_instrument, fresh_quote

                        executor.guard = final_guard
                        try:
                            if settings.mode == "paper":
                                link = executor.submit(side, qty, submission_time, quote)
                            else:
                                link = executor.submit(side, qty, submission_time)
                                executor.recover()
                            print(f"Заявка {side}, {qty} {'USDT' if side == 'Buy' else 'BTC'}; id={link}")
                        except SubmissionAborted as exc:
                            print(f"Заявка не отправлена: {exc}")
                            if side == "Sell":
                                print("ВНИМАНИЕ: выход ожидает свежих данных и повторной сверки.")
                            if stopped:
                                break
                        finally:
                            executor.guard = None
                            if settings.mode != "paper":
                                executor.before_post = None
                    state = storage.portfolio()
                    if side and settings.mode != "paper":
                        refresh_dust(storage, state.btc, quote.bid, instrument, effective.fee_rate)
                    snapshot_time = client.server_time()
                    point = {"timestamp": snapshot_time, "cash": str(state.cash), "btc": str(state.btc),
                             "equity": str(state.equity(quote.bid)), "realized_pnl": str(state.realized_pnl)}
                    # Keep every observation, including partial executions and intrahour drawdown.
                    points.append(point)
                    storage.add_point(point)
                    if new_candle or side or once:
                        report()
                except (ExchangeError, MarketDataError, TradingHalt) as exc:
                    print(f"ПАУЗА: {exc}. Контроль позиции прерван. После сверки разрешены выходы, "
                          "для новых входов требуется --resume-entries.")
                    if once:
                        raise
                    storage.halt(str(exc))
                iterations += 1
                if once or (max_iterations is not None and iterations >= max_iterations):
                    break
                # Interruptible sleep lets SIGTERM preserve SQLite and the final report.
                deadline = time.monotonic() + settings.poll_seconds
                while not stopped and time.monotonic() < deadline:
                    time.sleep(min(0.5, max(0, deadline - time.monotonic())))
    except Exception as exc:
        # Startup and unexpected failures can precede the first poll. Never log SDK payloads.
        if storage is not None:
            print(f"Контроль позиции остановлен ({type(exc).__name__}). Проверьте состояние и заявки.")
        raise
    finally:
        if watchdog is not None:
            watchdog.stop()
        for sig, handler in previous_handlers.items():
            os_signal.signal(sig, handler)
    return report_path
