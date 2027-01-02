"""Single-agent BTCUSDT demo. The exchange owns the order lifecycle."""
import asyncio
import json
import os
import re
import signal
import sys
import threading
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

from dotenv import dotenv_values

from . import arena, arena_budget
from .config import RISK_ENV, Settings
from .exchange import ExchangeError
from .execution import (Executor, SubmissionAborted, TradingHalt, _link, create_private_executor,
                        refresh_dust, validate_private_settings)
from .models import D, HOUR_MS, ZERO
from .risk import RiskRejected, check_buy_exit, sell_quantity
from .runner import MarketDataError, ProtectionWatchdog
from .storage import ProcessLock, Storage


def state_path(experiment):
    if not re.fullmatch(r"demo-[a-zA-Z0-9_-]{1,43}", experiment):
        raise ValueError("Нужен отдельный ID demo-… (до 48 символов)")
    path = Path("data/llm-demo") / experiment / "demo.sqlite3"
    if path.resolve() != path.absolute() or (path.exists() and path.stat().st_nlink != 1):
        raise ValueError("Небезопасный путь Demo")
    return path


def demo_credentials(env, experiment):
    if env.get("ARENA_EXPERIMENT_ID", experiment) != experiment:
        raise ValueError("ARENA_EXPERIMENT_ID не совпадает с --experiment")
    key = (env.get("BYBIT_DEMO_API_KEY") or "").strip()
    secret = (env.get("BYBIT_DEMO_API_SECRET") or "").strip()
    if (not key or not secret or key == secret or env.get("BOT_LIVE_CONFIRM") or key == os.getenv("BYBIT_LIVE_API_KEY")
            or secret == os.getenv("BYBIT_LIVE_API_SECRET") or key == env.get("BYBIT_LIVE_API_KEY")
            or secret == env.get("BYBIT_LIVE_API_SECRET")
            or any((env.get(k) or "").strip() in (key, secret) for k in ("DEEPSEEK_API_KEY", "MOZG_API_KEY"))):
        raise ValueError("Для Demo нужны независимые ключи")
    return key, secret


def configure(env, experiment, test_side=None, protect=False, *, experimental=False):
    name = (env.get("LLM_DEMO_AGENT", "deepseek") or "").strip().lower()
    if name not in {"deepseek", "gpt"}:
        raise ValueError("LLM_DEMO_AGENT должен быть deepseek или gpt")
    key, secret = demo_credentials(env, experiment)
    try:
        capital = D(env.get("BOT_INITIAL_CAPITAL_USDT", "10"))
    except (ValueError, ArithmeticError):
        raise ValueError("Проверьте BOT_INITIAL_CAPITAL_USDT") from None
    if protect or test_side:
        if test_side and test_side not in ("BUY", "SELL"):
            raise ValueError("Неизвестный тестовый сигнал")
        if test_side and env.get("ARENA_PROVIDER_MODE", "stub") != "stub":
            raise ValueError("Технический тест требует stub")
        values = {f"ARENA_{name.upper()}_ACTION": test_side or "HOLD"}
    else:
        if env.get("ARENA_PROVIDER_MODE") != "real" or env.get("ARENA_EXPERIMENT_ID") != experiment:
            raise ValueError("Требуются real и совпадающий ARENA_EXPERIMENT_ID")
        values = {k: v for k, v in env.items() if k.startswith(("ARENA_", "DEEPSEEK_", "MOZG_"))}
    if experimental and (capital != 100 or test_side):
        raise ValueError("Experimental требует капитал 100 USDT и multi-demo")
    cfg = arena.Config({**values, "ARENA_EXPERIMENT_ID": experiment,
                        "ARENA_INITIAL_BALANCE": str(capital)}, only_agent=name, experimental_demo=experimental)
    if not (test_side or protect) and cfg.mode != "real":
        raise ValueError("Требуется явный платный профиль")
    if cfg.mode == "real":
        provider = cfg.providers[name]
        expected = {"deepseek": ("deepseek", "deepseek-flash", None),
                    "gpt": ("mozg", "openai/gpt-6-luna", "none")}
        if (arena.VERSION != "spot-v1" or provider.thinking != "disabled"
                or (provider.name, provider.model, provider.reasoning_effort) != expected[name]):
            raise ValueError("Demo требует deepseek-flash или openai/gpt-6-luna через MOZG без reasoning")
    position = cfg.settings.max_position_usdt if experimental else min(capital * D("0.95"), Settings.max_position_usdt)
    cfg.settings = validate_private_settings(replace(
        cfg.settings, mode="demo", api_key=key, api_secret=secret, max_position_usdt=position))
    cfg.protection_only = protect
    return cfg


def lock_experiment(stack, path):
    # Older builds hold this same file exclusively.
    stack.enter_context(ProcessLock(path.parents[1] / "session.lock", shared=True))
    stack.enter_context(ProcessLock(path.parent / "experiment.lock"))


def lock_wallet(stack, client, db):
    uid = client.demo_uid()
    wallet = arena.digest(f"bybit-demo:{uid}")
    locks = arena_budget.journal_path().parent / "demo-locks"
    stack.enter_context(ProcessLock(locks / f"wallet-{wallet}.lock"))
    if db.get_meta("demo_wallet", wallet) != wallet:
        raise ValueError("Другой кошелёк Demo")
    if db.get_meta("expected_wallet", wallet) != wallet:
        raise ValueError("UID не совпадает с разрешённым Demo-кошельком")
    db.set_meta("demo_wallet", wallet)


class DemoAgent(arena.Agent):
    def open_storage(self, path, cfg, saved):
        if "multi" in saved:
            raise ValueError("Используйте multi-demo")
        return Storage(path, "demo", self.s.initial_capital)

    def verify_market(self, side, quote, stop):
        pass

    def __init__(self, stack, cfg, *, client=None):
        if (cfg.settings.mode != "demo" or len(cfg.providers) != 1
                or not cfg.providers.keys() <= {"deepseek", "gpt"}):
            raise ValueError("Только один Demo-агент")
        self._configure(cfg, next(iter(cfg.providers)), True)
        self.source = "demo"
        path = state_path(cfg.experiment)
        self.root = path.parent
        self._profile(cfg)
        lock_experiment(stack, path)
        existing = path.exists()
        if existing != self.profile_path.exists() or (self.protection_only and not existing):
            raise ValueError("Требуется целая пара профиля и БД Demo")
        if existing:
            if self.profile_path.is_symlink() or self.profile_path.stat().st_nlink != 1:
                raise ValueError("Небезопасный путь профиля")
            saved = self.profile_path.read_text()
        else:
            if (Path("data/arena") / cfg.experiment).exists() or not arena.approved_prompt():
                raise ValueError("Проверьте промпт и уникальность ID")
            self.root.mkdir(parents=True, exist_ok=True)
            with self.profile_path.open("x") as stream:
                stream.write(self.proposed)
            saved = self.proposed
        if not self.protection_only and (saved != self.proposed or not arena.approved_prompt()):
            raise ValueError("Профиль изменён, используйте --protect-only")
        if existing:
            saved_config = json.loads(saved)
            if saved_config["experiment"] != cfg.experiment or saved_config["source"] != "demo":
                raise ValueError("Чужой профиль Demo")
            # Stops must use the recorded risk even after a code/config change.
            if self.protection_only:
                risk = saved_config["risk"]
                self.s = replace(self.s, **{
                    key: type(getattr(self.s, key))(risk[key]) for key in arena.RISK_ENV})
        self.db = self.open_storage(path, cfg, json.loads(saved))
        stack.callback(self.db.close)
        self.sql = self.db.conn
        if existing:
            if self.db.get_meta("profile_sha256") != arena.digest(saved):
                raise ValueError("Профиль Demo повреждён")
            if self.db.get_meta("profile_retired_utc") and not self.protection_only:
                raise ValueError("Профиль закрыт")
        else:
            self.db.set_meta("profile_sha256", self.profile_id)
        if self.protection_only:
            self.profile_error = "protection only"
            self.ledger_window = saved_config["candles"]
        if self.db.get_meta("experiment", cfg.experiment) != cfg.experiment:
            raise ValueError("Другой эксперимент Demo")
        if hasattr(cfg, "wallet_id"):
            self.db.set_meta("expected_wallet", cfg.wallet_id)
        self.db.set_meta("experiment", cfg.experiment)
        self._decisions()
        self.client, self.executor, self.s = create_private_executor(self.s, self.db, client=client)
        if self.client.mode != "demo" or not self.executor.private:
            raise TradingHalt("Требуется Bybit Demo")
        lock_wallet(stack, self.client, self.db)
        if cfg.block_entries:
            (self.root / "BLOCK_ENTRIES").touch()

    def resume(self):
        self.reconcile()
        if (self.cfg.block_entries or self.db.get_meta("exit_pending") == "1"
                or self.db.get_meta("dust_warning") or self.db.get_meta("wallet_warning")):
            raise TradingHalt("Проверьте позицию и запрет входов")
        now = self.client.server_time()
        if now < int(self.db.get_meta("last_ms", 0)) or abs(time.time() * 1000 - now) > 5000:
            raise TradingHalt("Требуется сверка часов")
        self.db.set_meta("last_ms", now)
        self.db.resume_entries()
        (self.root / "BLOCK_ENTRIES").unlink(missing_ok=True)

    def reconcile(self):
        try:
            self.executor.recover()
            self.executor.reconcile()
        finally:
            with self.sql:
                self.sql.execute("""UPDATE decisions SET reason=orders.status
                    FROM orders WHERE decisions.link=orders.link AND decisions.reason != orders.status""")

    def protect(self, q, now):
        refresh_dust(self.db, self.db.portfolio().btc, q.bid, self.executor.instrument, self.s.fee_rate)
        super().protect(q, now)

    def _submit(self, side, qty, now, q, stop, p, inst):
        client, executor = self.client, self.executor
        if client.mode != "demo" or executor.settings.mode != "demo":
            raise TradingHalt("Требуется Bybit Demo")
        link = _link(self.db, side, now)

        def guard(checked_side, checked_qty):
            current_inst = client.get_instrument()
            fresh = client.get_quote()
            start = time.monotonic()
            ms = client.server_time()
            if (current_inst != inst or inst != executor.instrument or side != checked_side or qty != checked_qty
                    or self.db.portfolio() != p or self.db.get_meta("wallet_warning")
                    or fresh.bid <= 0 or fresh.ask < fresh.bid or fresh.timestamp < q.timestamp
                    or ms < now or abs(ms - fresh.timestamp) > 15000):
                raise SubmissionAborted("reconciliation required")
            self.verify_market(side, fresh, stop)
            if side == "Buy":
                if self.buy_size(p, fresh.ask, fresh.spread_bps) < qty:
                    raise SubmissionAborted("risk changed")
                worst = fresh.ask * (1 + self.s.max_slippage_bps / 10000)
                check_buy_exit(qty, worst, inst, self.s, fresh.spread_bps, p)
            elif (self.sell_size(p, fresh.bid) or 0) < qty:
                raise SubmissionAborted("sell limit changed")

            def before_post():
                if self.stopped.is_set():
                    raise SubmissionAborted("stopped")
                pending = self.db.pending_orders()
                if len(pending) != 1:
                    raise SubmissionAborted("order changed")
                row = pending[0]
                if (row["link"] != link or row["status"] != "Prepared"
                        or row["side"] != side or D(row["qty"]) != qty
                        or row.get("symbol", "BTCUSDT") != self.db.symbol):
                    raise SubmissionAborted("order changed")
                current = ms + int((time.monotonic() - start) * 1000)
                if not stop:
                    try:
                        self.check_signal(side.upper(), fresh, current, reserved=link)
                    except RiskRejected as exc:
                        raise SubmissionAborted(str(exc)) from None
                current = ms + int((time.monotonic() - start) * 1000)
                if (self.stopped.is_set() or current // self.interval_ms != now // self.interval_ms
                        or current - now > 15000 or abs(current - fresh.timestamp) > 15000
                        or abs(time.time() * 1000 - current) > 5000
                        or (not stop and time.monotonic() > self.deadline)):
                    raise SubmissionAborted("stopped or expired")

            executor.before_post = before_post
            return qty, ms, inst, fresh

        def final_guard(checked_side, checked_qty):
            try:
                return guard(checked_side, checked_qty)
            except RiskRejected as exc:
                raise SubmissionAborted(str(exc)) from None

        executor.guard = final_guard
        try:
            executor.submit(side, qty, now)
            self.reconcile()
        finally:
            executor.guard = executor.before_post = None
        status = self.sql.execute("SELECT status FROM orders WHERE link=?", (link,)).fetchone()[0]
        return link, status


async def session(agent, stopped, watchdog, once):
    while not stopped.is_set():
        delay = agent.s.poll_seconds
        try:
            if hasattr(agent, "monitored_cycle"):
                await agent.monitored_cycle(stopped, watchdog)
                # Account for work since the last confirmed protection pass.
                age = time.monotonic() - agent.last_protection
                delay = max(0, delay - int(age))
            else:
                agent.reconcile()
                if stopped.is_set():
                    break
                await arena.cycle(agent.client, [agent], agent.cfg, stopped, watchdog)
        except (TradingHalt, ExchangeError, MarketDataError) as exc:
            agent.db.halt(str(exc))
            print("Пауза Demo, входы заблокированы:", exc, file=sys.stderr)
            if once:
                raise
        if once:
            break
        for _ in range(delay):
            if stopped.is_set():
                return
            await asyncio.sleep(1)


def _close_settings(env, experiment):
    """Настройки для однократного закрытия Demo-позиции.

    Ключи берутся из выбранного файла Demo, риск из сохранённого профиля
    эксперимента (даже если code_revision кода уже изменился после сохранения профиля).
    Не требует платных LLM-вызовов и не реализует Live Trading.
    """
    key, secret = demo_credentials(env, experiment)
    try:
        capital = D(env.get("BOT_INITIAL_CAPITAL_USDT", "10"))
    except (ValueError, ArithmeticError):
        raise ValueError("Проверьте BOT_INITIAL_CAPITAL_USDT") from None
    if not ZERO < capital <= D("10"):
        raise ValueError("Начальный капитал должен быть больше 0 и не более 10 USDT")
    profile_path = state_path(experiment).parent / "profile.json"
    if not profile_path.is_file():
        raise ValueError("Нет сохранённого профиля Demo")
    saved = json.loads(profile_path.read_text(encoding="utf-8"))
    if saved.get("experiment") != experiment or saved.get("source") != "demo":
        raise ValueError("Чужой профиль Demo")
    if "multi" in saved:
        raise ValueError("Для мультивалютного Demo используйте multi-demo --protect-only")
    risk = saved.get("risk") or {}
    defaults = Settings()
    kwargs = {"mode": "demo", "initial_capital": capital, "api_key": key, "api_secret": secret}
    kwargs["max_position_usdt"] = type(getattr(defaults, "max_position_usdt"))(
        risk.get("max_position_usdt", min(capital * D("0.95"), Settings.max_position_usdt)))
    for name in RISK_ENV:
        if name == "max_position_usdt":
            continue
        if name in risk:
            kwargs[name] = type(getattr(defaults, name))(risk[name])
    return Settings(**kwargs)


def close_position(settings, storage, client, executor, *, confirm_demo):
    """Однократный защитный выход SELL существующей Demo-позиции.

    Только Demo, только по явному подтверждению оператора. Продаёт исключительно BTC бота
    (не fondos владельца), не снимает блокировку входов, не ослабляет проверки риска:
    полная сверка кошелька, sell_quantity с резервом комиссии, фильтры и шаги биржи,
    учёт остаточной пыли. Заявка и исполнения пишутся в существующий журнал Storage.
    Повторная продажа после таймаута/рестарта исключается через exit_pending и pending-ордер.
    """
    if settings.mode != "demo":
        raise ValueError("Закрытие позиции доступно только в Bybit Demo")
    if not confirm_demo:
        raise ValueError("Требуется явное подтверждение оператором (--confirm-demo)")
    state = storage.portfolio()
    if state.btc <= ZERO:
        print("Позиции BTC нет; закрывать нечего.")
        return None
    if storage.get_meta("exit_pending") == "1":
        raise TradingHalt("Выход уже ожидает исполнения; повторная продажа запрещена")
    if storage.pending_orders():
        raise TradingHalt("Есть незавершённая заявка; повторная отправка запрещена")
    executor.recover()
    covered = executor.reconcile()  # полная сверка кошелька; остановка при расхождении
    quote = client.get_quote()
    instrument = client.get_instrument()
    sellable = sell_quantity(state.btc, quote.bid, instrument, settings.fee_rate,
                             reserve_base_fee=True)
    if sellable is None:
        storage.save_portfolio(state, exit_pending=False)
        refresh_dust(storage, state.btc, quote.bid, instrument, settings.fee_rate)
        raise TradingHalt("Остаток BTC меньше минимума продажи; требуется ручная сверка")
    if D(sellable) > covered:
        raise TradingHalt("Кошелёк не покрывает продажу с резервом комиссии")
    storage.save_portfolio(state, exit_pending=True)
    timestamp = client.server_time()
    link = _link(storage, "Sell", timestamp)

    def guard(checked_side, checked_qty):
        if checked_side != "Sell" or D(checked_qty) != D(sellable):
            raise SubmissionAborted("намерение продажи изменилось")
        fresh_inst = client.get_instrument()
        fresh_q = client.get_quote()
        fresh_ms = client.server_time()
        cur = storage.portfolio()
        if (cur.cash, cur.btc, cur.cost_basis) != (state.cash, state.btc, state.cost_basis):
            raise SubmissionAborted("позиция изменилась после решения")
        allowed = sell_quantity(cur.btc, fresh_q.bid, fresh_inst, settings.fee_rate,
                                reserve_base_fee=True)
        if allowed is None or D(sellable) > allowed:
            raise SubmissionAborted("доступный объём продажи уменьшился")
        # before_post устанавливается внутри guard, т.к. submit сбрасывает его в None
        # перед финальной проверкой (см. Executor.submit).
        executor.before_post = before_post
        return D(sellable), fresh_ms, fresh_inst, fresh_q

    def before_post():
        pending = storage.pending_orders()
        if (len(pending) != 1 or pending[0]["link"] != link
                or pending[0]["status"] != "Prepared"):
            raise SubmissionAborted("заявка изменилась перед отправкой")

    executor.guard = guard
    try:
        executor.submit("Sell", sellable, timestamp)
    except SubmissionAborted:
        storage.save_portfolio(state, exit_pending=False)
        raise
    finally:
        executor.guard = None
        executor.before_post = None
    state = storage.portfolio()
    dust_blocks = refresh_dust(storage, state.btc, quote.bid, instrument, settings.fee_rate)
    if state.btc <= ZERO or not dust_blocks:
        storage.save_portfolio(state, exit_pending=False)
    print(f"Закрыта позиция: заявка {link}; BTC={state.btc}; cash_usdt={state.cash}; "
          f"block_entries={storage.get_meta('block_entries')}")
    return link


def summary(db):
    if hasattr(db, "symbols"):
        return dict(assets=db.assets(), cash_usdt=db.portfolio().cash, pending=db.pending_orders(),
                    exit_pending=db.get_meta("exit_pending"), halt=db.get_meta("halt_reason"))
    p = db.portfolio()
    return dict(btc=p.btc, cash_usdt=p.cash, cost_basis_usdt=p.cost_basis, pending=db.pending_orders(),
                dust=db.get_meta("dust_warning"), block_entries=db.get_meta("block_entries"),
                exit_pending=db.get_meta("exit_pending"), halt=db.get_meta("halt_reason"),
                wallet_warning=db.get_meta("wallet_warning"), last_ms=db.get_meta("last_ms"))


def run(args):
    path = state_path(args.experiment)
    multi = getattr(args, "command", None) == "multi-demo"
    if multi:
        from . import multi_demo
        if args.report or args.compare:
            return multi_demo.report(args)
        if args.inspect_market or args.inspect_demo:
            return multi_demo.inspect_market(dotenv_values(args.env_file, interpolate=False),
                                             args.experiment if args.inspect_demo else None)
    with ExitStack() as stack:
        if args.report:
            if not path.is_file():
                raise ValueError("Нет БД Demo")
            db = Storage.open_report(path)
            stack.callback(db.close)
            if (db.get_meta("mode") != "demo" or not db.get_meta("profile_sha256")
                    or db.get_meta("experiment") != args.experiment):
                raise ValueError("Нет профиля Demo")
            decisions = [dict(row) for row in db.conn.execute(
                """SELECT candle,agent,provider,action,reason,link,cost,credits_spent,
                          reservation,requested_model,response_model FROM decisions ORDER BY candle""")]
            costs = sum((D(row["cost"]) for row in decisions if row["cost"]), ZERO)
            if decisions and all(row["provider"] == "mozg" for row in decisions):
                costs = None
            credits = sum((D(row["credits_spent"]) for row in decisions if row["credits_spent"]), ZERO)
            unknown = sum(bool(row["reservation"]) and row["provider"] != "mozg"
                          and row["cost"] is None for row in decisions)
            unknown_credits = sum(bool(row["reservation"]) and row["provider"] == "mozg"
                                  and row["credits_spent"] is None for row in decisions)
            print(json.dumps(dict(summary(db), experiment=args.experiment, decisions=decisions,
                                  known_cost_usdt=costs, unknown_cost_calls=unknown,
                                  known_credits_spent=credits, unknown_credits_calls=unknown_credits,
                                  block_file=(path.parent / "BLOCK_ENTRIES").exists(),
                                  orders=db.orders(), fills=[dict(r) for r in db.conn.execute("SELECT * FROM fills")],
                                  realized_pnl=db.portfolio().realized_pnl), default=str, indent=2))
            return 0
        if args.close_position:
            if not args.confirm_demo:
                raise ValueError("Закрытие Demo-позиции требует --confirm-demo")
            env = dotenv_values(args.env_file, interpolate=False)
            lock_experiment(stack, path)
            settings = _close_settings(env, args.experiment)
            storage = Storage(path, "demo", settings.initial_capital)
            stack.callback(storage.close)
            # Целостность сохранённого профиля (защита некодовая, не зависит от code_revision).
            profile_sha = storage.get_meta("profile_sha256")
            if profile_sha:
                profile_path = path.parent / "profile.json"
                if arena.digest(profile_path.read_text(encoding="utf-8")) != profile_sha:
                    raise ValueError("Сохранённый профиль Demo повреждён")
            client, executor, _ = create_private_executor(settings, storage)
            lock_wallet(stack, client, storage)
            close_position(settings, storage, client, executor,
                           confirm_demo=args.confirm_demo)
            return 0
        maximum = 86400 if multi else 3600
        if not args.confirm_demo or not 1 <= args.seconds <= maximum:
            raise ValueError(f"Требуются --confirm-demo и срок 1..{maximum} секунд")
        if args.resume_entries and not args.protect_only:
            raise ValueError("--resume-entries требует --protect-only")
        env = dotenv_values(args.env_file, interpolate=False)
        if not multi and any(key.startswith("MULTI_") for key in env):
            raise ValueError("Файл MULTI_* используется только в multi-demo")
        if multi:
            cfg = multi_demo.configure(env, args.experiment, args.protect_only)
        else:
            cfg = configure(env, args.experiment, args.test_side, args.protect_only)
        timed_experiment = multi and cfg.settings.experimental_demo and not args.protect_only
        if timed_experiment and args.seconds != 3600:
            raise ValueError("Для Experimental задайте --seconds 3600")
        stopped = threading.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous = signal.signal(sig, lambda *_: stopped.set())
            stack.callback(signal.signal, sig, previous)
        agent = (multi_demo.MultiAgent if multi else DemoAgent)(stack, cfg)
        watchdog = ProtectionWatchdog(cfg.settings.watchdog_seconds)
        watchdog.start()
        stack.callback(watchdog.stop)

        # Synchronous SDK reads may occupy the event loop until the POST guard.
        # Experimental keeps the same UID lock and watchdog while protecting open assets.
        if not timed_experiment:
            timer = threading.Timer(args.seconds, stopped.set)
            timer.start()
            stack.callback(timer.cancel)

        try:
            if args.resume_entries:
                agent.resume()
            asyncio.run(session(agent, stopped, watchdog, args.once or bool(args.test_side)))
        finally:
            print("Контроль остановлен", arena.encode(summary(agent.db)))
    return 0
