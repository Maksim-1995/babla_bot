"""Idempotent execution. An accepted order is never treated as a filled order."""

import hashlib
import json
import time
from dataclasses import replace
from decimal import Decimal

from .exchange import BybitClient, ExchangeError, _PRIVATE_FACTORY
from .models import D, Fill, ZERO, floor_step
from .risk import (RiskRejected, buy_fill, check_buy_exit, is_unsellable_dust,
                   sell_quantity, size_buy)
from .storage import TERMINAL_STATUSES


class TradingHalt(RuntimeError):
    pass


class SubmissionAborted(TradingHalt):
    """Checked before the write boundary; no order was sent."""


def validate_private_settings(settings):
    """Single gate for creating any private Bybit session/executor."""
    from .config import Settings

    if not isinstance(settings, Settings) or settings.mode not in {"demo", "live"}:
        raise ValueError("Приватный исполнитель допустим только для demo/live")
    if settings.mode == "live" and getattr(settings, "live_confirmed", False) is not True:
        raise PermissionError(
            "Live требует явного подтверждения --confirm-live и BOT_LIVE_CONFIRM=I_UNDERSTAND_REAL_MONEY")
    if settings.mode == "live" and (settings.limits_confirmed is not True or not settings._explicit_live):
        raise PermissionError("Live требует явно заданных бюджета и всех лимитов риска")
    if settings.mode == "demo" and (settings.live_confirmed or settings.limits_confirmed):
        raise PermissionError("Подтверждения Live недопустимы в Demo")
    if not settings.api_key.strip() or not settings.api_secret.strip():
        raise ValueError("Для demo/live нужны отдельные ключи окружения")
    return settings


def create_private_executor(settings, storage, *, client=None, instrument=None):
    """Create the only authorised private exchange client and executor pair."""
    validate_private_settings(settings)
    if (storage.get_meta("mode") != settings.mode
            or D(storage.get_meta("initial_capital")) != settings.initial_capital):
        raise ValueError("Режим клиента не совпадает с состоянием")
    if client is not None and getattr(client, "mode", None) != settings.mode:
        raise ValueError("Клиент биржи не соответствует режиму")
    storage.bind_identity(hashlib.sha256(settings.api_key.encode()).hexdigest())
    if client is None:
        client = BybitClient(settings.mode, settings.api_key, settings.api_secret,
                             live_confirmed=settings.live_confirmed, _factory=_PRIVATE_FACTORY)
    executor_type = Executor
    if hasattr(storage, "symbols"):
        from .multi_ledger import MultiExecutor
        if settings.mode != "demo":
            raise ValueError("Только Demo")
        executor_type = MultiExecutor
        client._demo_symbol = storage.symbol
        client.demo_coins = tuple(s[:-4] for s in storage.symbols) + ("USDT",)
    if instrument is None:
        instrument = client.get_instrument()
    actual_fee = client.fee_rate() if settings.mode == "live" else settings.fee_rate
    fee_rate = max(settings.fee_rate, actual_fee)
    effective = replace(settings, fee_rate=fee_rate)
    executor = executor_type(client, storage, settings.max_slippage_bps,
                        fee_rate=fee_rate, instrument=instrument, settings=settings, _factory=_PRIVATE_FACTORY)
    return client, executor, effective


def _link(storage, side, timestamp):
    return f"bb-{storage.get_meta('instance')}-{side[0]}-{timestamp}"


def refresh_dust(storage, btc, price, instrument, fee_rate):
    """Persist and announce an unsellable remainder once per distinct amount."""
    if instrument is None:
        return False
    dust = is_unsellable_dust(D(btc), D(price), instrument, D(fee_rate))
    if not dust:
        if storage.get_meta("dust_warning"):
            storage.set_meta("dust_warning", "")
            storage.set_meta("dust_notified", "")
        return False
    reusable = storage.rounding_remainder(instrument.qty_step, fee_rate)
    action = ("остаток учтён в лимите позиции" if reusable else
              "новые покупки запрещены, требуется сверка позиции")
    message = ("Предупреждение: остаток BTC " + str(btc)
               + " меньше минимума продажи и не закрывается стопом; "
               + action)
    storage.set_meta("dust_warning", message)
    if storage.get_meta("dust_notified") != str(btc):
        storage.set_meta("dust_notified", str(btc))
        print(message)
    return not reusable


def entries_blocked(settings, storage):
    """Entry restrictions leave verified sales available."""
    return (settings.block_entries or storage.get_meta("block_entries", "0") != "0"
            or bool(storage.get_meta("halt_reason")) or bool(storage.get_meta("wallet_warning")))


class Executor:
    settle_attempts = 3
    settle_delay = 0.5

    def __init__(self, client, storage, slippage_bps, fee_rate=Decimal("0.001"), instrument=None,
                 settings=None, *, _factory=None):
        from .config import Settings

        mode = storage.get_meta("mode")
        if mode not in {"paper", "demo", "live"}:
            raise PermissionError("Неизвестный режим хранилища")
        self.private = mode != "paper"
        if (self.private or isinstance(client, BybitClient) or getattr(client, "mode", None)
                or (settings and settings.mode != "paper")):
            if _factory is not _PRIVATE_FACTORY or not self.private:
                raise PermissionError("Используйте create_private_executor")
            validate_private_settings(settings)
            if settings.mode != storage.get_meta("mode") or client.mode != settings.mode:
                raise PermissionError("Режим клиента изменился")

        self.client = client
        self.storage = storage
        self.slippage_bps = D(slippage_bps)
        self.fee_rate = D(fee_rate)
        self.instrument = instrument
        self.settings = settings or Settings()
        self.covered_cash = ZERO
        self.guard = None
        self.before_post = None

    def _checked_remote(self, local, remote):
        try:
            BybitClient._checked_order(remote, local["link"], self.storage.symbol)
        except ExchangeError as exc:
            raise TradingHalt(str(exc)) from None
        if remote["side"] != local["side"] or D(remote["qty"]) != D(local["qty"]):
            raise TradingHalt("Сторона или количество не совпадает с локальным намерением")
        if local["exchange_id"] and local["exchange_id"] != remote["orderId"]:
            raise TradingHalt("orderId не совпадает с подтверждённым exchange_id; требуется сверка")
        return remote["orderId"], remote["orderStatus"]

    def _remote_fills(self, local, order_id):
        link = local["link"]
        fills = self.client.fills(link)
        if not isinstance(fills, list):
            raise TradingHalt("Нет списка исполнений; требуется сверка")
        unique = {}
        for fill in fills:
            if (not isinstance(fill, Fill) or fill.order_link_id != link or fill.order_id != order_id
                    or fill.side != local["side"] or fill.symbol != self.storage.symbol or fill.exec_value is None):
                raise TradingHalt("Исполнение не принадлежит заявке или неполно")
            try:
                self.storage._checked_fill(fill)
            except ValueError as exc:
                raise TradingHalt(str(exc)) from None
            if unique.setdefault(fill.exec_id, fill) != fill:
                raise TradingHalt("Противоречивый дубликат exec_id")
        if not self.storage.fill_ids(link) <= unique.keys():
            raise TradingHalt("Пропали ранее подтверждённые исполнения")
        return unique

    def submit(self, side, qty, timestamp):
        qty = D(qty)
        if side not in {"Buy", "Sell"} or not qty.is_finite() or qty <= ZERO:
            raise TradingHalt("Некорректная заявка")
        link = _link(self.storage, side, timestamp)
        if self.private:
            self.before_post = None
            validate_private_settings(self.settings)
            if (self.client.mode != self.settings.mode or self.storage.get_meta("mode") != self.settings.mode
                    or not callable(self.guard)):
                raise TradingHalt("Приватная заявка без финальной проверки запрещена")
        existing = next((row for row in self.storage.orders() if row["link"] == link), None)
        if existing:
            self.recover()
            return link
        self.recover()
        if self.storage.pending_orders():
            raise TradingHalt("Есть незавершённая заявка; новая не отправлена")
        state = self.storage.portfolio()
        if side == "Buy" and qty * (1 + self.fee_rate) > state.cash:
            raise TradingHalt("Покупка превышает свободный бюджет или позиция уже открыта")
        if side == "Buy" and (entries_blocked(self.settings, self.storage)
                              or self.storage.get_meta("exit_pending") == "1"):
            raise SubmissionAborted("Новые входы запрещены; защитные выходы разрешены")
        if self.instrument is None:
            self.instrument = self.client.get_instrument()
        if side == "Sell" and self.private:
            quote = self.client.get_quote()
            available = sell_quantity(state.btc, quote.bid, self.instrument, self.fee_rate)
            if available is None or qty > available or qty * quote.bid < self.instrument.min_notional:
                raise SubmissionAborted("Продажа вне фильтров или резерва комиссии")
        if side == "Sell" and qty > state.btc:
            raise TradingHalt("Разрешена продажа только BTC бота")
        if side == "Buy":
            # Independent application of every risk limit at the execution
            # boundary, even for programmatic callers outside runner.
            try:
                quote = self.client.get_quote()
                if refresh_dust(self.storage, state.btc, quote.bid, self.instrument, self.fee_rate):
                    raise RiskRejected("Непродаваемая позиция требует сверки")
                effective = replace(self.settings, fee_rate=self.fee_rate)
                allowed = size_buy(state, quote.ask, self.instrument, effective, quote.spread_bps)
                if self.private:
                    worst = quote.ask * (1 + self.slippage_bps / 10000)
                    check_buy_exit(qty, worst, self.instrument, effective, quote.spread_bps, state)
            except RiskRejected as exc:
                raise SubmissionAborted("Покупка запрещена риском: " + str(exc)) from None
            except ValueError as exc:
                raise TradingHalt("Котировка недостоверна: " + str(exc)) from None
            if qty > allowed:
                raise SubmissionAborted("Размер покупки превышает актуальный лимит риска")
        covered_btc = self.reconcile()
        if side == "Buy" and self.private and qty * (1 + self.fee_rate) > self.covered_cash:
            raise SubmissionAborted("Кошелёк не покрывает покупку с резервом комиссии")
        if side == "Sell" and self.private and qty * (1 + self.fee_rate) > covered_btc:
            raise SubmissionAborted("Кошелёк не покрывает продажу с резервом комиссии")
        if side == "Buy" and entries_blocked(self.settings, self.storage):
            raise SubmissionAborted(self.storage.get_meta("wallet_warning") or "Новые входы запрещены")
        if not self.storage.reserve_order(link, side, qty, timestamp):
            raise TradingHalt("Заявка уже существует")
        # All long reads are complete. The guard is the final check at the
        # network write boundary and must not perform any write itself.
        if self.guard is not None:
            try:
                checked = self.guard(side, qty)
                if self.private and (checked is None or not callable(self.before_post)):
                    raise SubmissionAborted("Финальная проверка не завершена")
            except Exception:
                self.storage.update_order(link, "Cancelled")
                raise
            if checked is not None:
                new_qty, timestamp, instrument, _quote = checked
                if D(new_qty) != D(qty):
                    self.storage.update_order(link, "Cancelled")
                    raise SubmissionAborted("Размер заявки изменился после резервирования")
                if instrument is not None:
                    self.instrument = instrument
        if self.instrument is None:
            raise TradingHalt("Нет подтверждённых ограничений инструмента для отправки")
        # A reserved amount must reach the adapter unchanged.
        step = self.instrument.quote_step if side == "Buy" else self.instrument.qty_step
        if floor_step(qty, step) != qty:
            self.storage.update_order(link, "Cancelled")
            raise SubmissionAborted("Размер заявки не соответствует шагу инструмента")
        options = {}
        if isinstance(self.client, BybitClient):
            options = {"instrument": self.instrument, "before_post": self.before_post,
                       "_factory": _PRIVATE_FACTORY}
        try:
            if self.before_post is not None:
                self.before_post()
            result = self.client.place_market(side, qty, link, self.slippage_bps, **options)
        except SubmissionAborted:
            self.storage.update_order(link, "Cancelled")
            raise
        except Exception:
            self.storage.update_order(link, "Unknown")
            # An ambiguous timeout must be queried, never retried with a new ID.
            self._settle()
            return link
        order_id = result.get("orderId") if isinstance(result, dict) else None
        if isinstance(result, dict) and result.get("orderLinkId") not in (None, "", link):
            self.storage.update_order(link, "Unknown")
            raise TradingHalt("Подтверждение относится к другой заявке; требуется сверка")
        if (not isinstance(order_id, str) or not order_id.strip() or order_id != order_id.strip()
                or result.get("orderLinkId") != link):
            self.storage.update_order(link, "Unknown")
            self._settle()
            return link
        try:
            self.storage.update_order(link, "Accepted", order_id)
        except ValueError as exc:
            raise TradingHalt(str(exc)) from None
        self._settle()
        return link

    def _settle(self):
        """Bybit confirms orders asynchronously: repeat reads only, never the POST."""
        for attempt in range(self.settle_attempts):
            try:
                return self.recover()
            except Exception:
                if attempt + 1 == self.settle_attempts:
                    raise
                time.sleep(self.settle_delay)

    def select_order(self, local):
        if local.get("symbol", "BTCUSDT") != self.storage.symbol:
            raise TradingHalt("Заявка относится к другому инструменту")

    def recover(self):
        for local in self.storage.pending_orders():
            link = local["link"]
            self.select_order(local)
            remote = self.client.find_order(link)
            if remote is None:
                self.storage.update_order(link, "Unknown")
                raise TradingHalt("Состояние предыдущей заявки неизвестно; повторная отправка запрещена")
            order_id, status = self._checked_remote(local, remote)
            # Bind a newly discovered ID before reading fills, even after a timeout.
            try:
                self.storage.update_order(link, "AwaitingFills", order_id)
            except ValueError as exc:
                raise TradingHalt(str(exc)) from None
            fills = self._remote_fills(local, order_id)
            quantity = sum((fill.qty for fill in fills.values()), ZERO)
            value = sum((fill.exec_value for fill in fills.values()), ZERO)
            if quantity != D(remote["cumExecQty"]) or value != D(remote["cumExecValue"]):
                raise TradingHalt("Данные исполнений ещё не совпадают с заявкой; новые сделки приостановлены")
            try:
                self.storage.apply_fills(fills.values())
                self.storage.update_order(link, status, order_id)
            except ValueError as exc:
                raise TradingHalt(str(exc)) from None

        # A late fill needs a new, consistent order snapshot before it can be booked.
        for local in self.storage.orders():
            if local["status"] not in {"Cancelled", "PartiallyFilledCanceled"} or not local["exchange_id"]:
                continue
            link = local["link"]
            try:
                self.select_order(local)
                fills = self._remote_fills(local, local["exchange_id"])
                if self.storage.fill_ids(link) != fills.keys():
                    raise TradingHalt("Получено исполнение после отмены; требуется сверка")
                self.storage.apply_fills(fills.values())  # Verify immutable duplicates.
            except (ValueError, TradingHalt, ExchangeError) as exc:
                self.storage.update_order(link, "AwaitingFills")
                raise TradingHalt(str(exc)) from None

    def _check_orders(self):
        known = {order["link"]: order for order in self.storage.orders()}
        for remote in self.client.open_orders():
            if not isinstance(remote, dict) or remote.get("orderLinkId") not in known:
                raise TradingHalt("На BTCUSDT есть посторонняя активная заявка; требуется отдельный субаккаунт")
            local = known[remote["orderLinkId"]]
            if local.get("symbol", "BTCUSDT") != self.storage.symbol:
                raise TradingHalt("Активная заявка относится к другой паре")
            if local["status"] in TERMINAL_STATUSES:
                self.storage.update_order(local["link"], "AwaitingFills")
                raise TradingHalt("Биржа показывает активную заявку, локально уже завершённую; требуется сверка")
            self._checked_remote(local, remote)
        if self.storage.pending_orders():
            raise TradingHalt("Есть активная заявка; ожидается окончательное исполнение")

    def _btc_demo_projection(self, state, baseline, checked, expected):
        # Demo BTCUSDT reported the net fill only in whole basePrecision units.
        # Match that exact projection without rounding the owner's funds or fills.
        if (self.settings.mode == "demo" and self.instrument.qty_step == D("0.000001")
                and checked["BTC"] < expected["BTC"]):
            step = self.instrument.qty_step
            whole_btc = floor_step(state.btc, step)
            projected = baseline["BTC"] + whole_btc
            if (whole_btc > ZERO and floor_step(baseline["BTC"], step) == baseline["BTC"]
                    and checked["BTC"] == projected):
                expected["BTC"] = projected
        # Demo reported eight wallet decimals after a single USDT-fee SELL.
        # Require the exact raw wallet projection, never a reserve-induced gap.
        unit = D("0.00000001")
        if (self.settings.mode == "demo" and checked["USDT"] < expected["USDT"]
                and self.instrument.qty_step == D("0.000001")
                and self.instrument.quote_step == D("0.0000001")
                and baseline["USDT"] == floor_step(baseline["USDT"], unit)
                and checked["USDT"] == floor_step(expected["USDT"], unit)
                and getattr(self.client, "wallet_usdt", None) == checked["USDT"]
                and self.storage.rounding_remainder(self.instrument.qty_step, self.fee_rate)):
            last = self.storage.conn.execute(
                "SELECT order_link_id, fee, fee_coin FROM fills ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            fee = D(last["fee"])
            gross = state.cash + fee
            if (last["fee_coin"] == "USDT" and fee > ZERO
                    and len(self.storage.fill_ids(last["order_link_id"])) == 1
                    and gross == floor_step(gross, unit)):
                expected["USDT"] = floor_step(expected["USDT"], unit)

    def reconcile(self):
        """Check wallet coverage and return BTC backed by both ledger and wallet."""
        self._check_orders()
        balances = self.client.balances()
        state = self.storage.portfolio()
        if not isinstance(balances, dict) or min(state.cash, state.btc, state.cost_basis) < ZERO:
            raise TradingHalt("Некорректное состояние кошелька или портфеля; требуется сверка")
        checked = {}
        for coin in ("BTC", "USDT"):
            try:
                value = D(balances[coin])
            except Exception:
                raise TradingHalt("Некорректный баланс кошелька; требуется сверка") from None
            if not value.is_finite() or value < ZERO:
                raise TradingHalt("Некорректный баланс кошелька; требуется сверка")
            checked[coin] = value
        baseline = self.storage.get_meta("wallet_baseline")
        if baseline is None:
            # Remember the owner's pre-existing wallet funds so they can never
            # hide an anomalous bot ledger entry or be spent by the bot.
            extra = {coin: checked[coin] - getattr(state, {"BTC": "btc", "USDT": "cash"}[coin]) for coin in ("BTC", "USDT")}
            if any(value < ZERO for value in extra.values()):
                raise TradingHalt("Кошелёк не покрывает выделенные средства бота; требуется сверка")
            self.storage.set_meta("wallet_baseline", json.dumps({
                coin: str(extra[coin]) for coin in ("BTC", "USDT")}))
            baseline = {"BTC": extra["BTC"], "USDT": extra["USDT"]}
        else:
            try:
                parsed = json.loads(baseline)
                baseline = {coin: D(parsed[coin]) for coin in ("BTC", "USDT")}
                if min(baseline.values()) < ZERO:
                    raise ValueError
            except Exception:
                raise TradingHalt("Повреждена привязка средств кошелька; требуется сверка") from None
        expected = {"BTC": baseline["BTC"] + state.btc, "USDT": baseline["USDT"] + state.cash}
        self._btc_demo_projection(state, baseline, checked, expected)
        if any(checked[coin] < expected[coin] for coin in expected):
            raise TradingHalt("Кошелёк не покрывает выделенные средства бота; требуется сверка")
        self.covered_cash = min(state.cash, checked["USDT"] - baseline["USDT"])
        # An unexplained surplus may hide a ledger error, so it stops entries,
        # but the bot's own BTC is still covered and may be sold by the stop.
        warning = ("Кошелёк больше учёта бота; новые входы запрещены до сверки"
                   if checked != expected else "")
        if (self.storage.get_meta("wallet_warning") or "") != warning:
            self.storage.set_meta("wallet_warning", warning)
            if warning:
                print(warning)
        return min(state.btc, checked["BTC"] - baseline["BTC"])


class PaperExecutor:
    def __init__(self, storage, fee_rate, slippage_bps, instrument=None, settings=None):
        from .config import Settings

        if storage.get_meta("mode") != "paper" or (settings and settings.mode != "paper"):
            raise PermissionError("PaperExecutor требует состояние paper")
        self.storage = storage
        self.fee_rate = D(fee_rate)
        self.slippage_bps = D(slippage_bps)
        self.instrument = instrument
        self.settings = settings or Settings()
        self.guard = None

    def submit(self, side, qty, timestamp, quote):
        qty = D(qty)
        link = _link(self.storage, side, timestamp)
        if any(order["link"] == link for order in self.storage.orders()):
            return link
        if self.storage.pending_orders():
            raise TradingHalt("Незавершённая paper-заявка требует восстановления")
        if self.guard is not None:
            try:
                checked = self.guard(side, qty)
            except Exception:
                reserve_link = link
                if not any(order["link"] == reserve_link for order in self.storage.orders()):
                    self.storage.reserve_order(reserve_link, side, qty, timestamp)
                self.storage.update_order(reserve_link, "Cancelled")
                raise
            if checked is not None:
                new_qty, timestamp, instrument, quote = checked
                if D(new_qty) != D(qty):
                    if not any(order["link"] == link for order in self.storage.orders()):
                        self.storage.reserve_order(link, side, qty, timestamp)
                    self.storage.update_order(link, "Cancelled")
                    raise SubmissionAborted("Размер заявки изменился после проверки")
                if instrument is not None:
                    self.instrument = instrument
        state = self.storage.portfolio()
        quote.spread_bps
        if side == "Buy" and (entries_blocked(self.settings, self.storage)
                              or self.storage.get_meta("exit_pending") == "1"):
            raise SubmissionAborted("Новые входы запрещены; защитные выходы разрешены")
        if side == "Buy" and state.btc > ZERO and (
                self.instrument is None or not is_unsellable_dust(
                    state.btc, quote.bid, self.instrument, self.fee_rate)
                or not self.storage.rounding_remainder(self.instrument.qty_step, self.fee_rate)):
            raise TradingHalt("Разрешена только одна позиция")
        slip = self.slippage_bps / 10000
        price = quote.ask * (1 + slip) if side == "Buy" else quote.bid * (1 - slip)
        if side == "Buy":
            if self.instrument:
                qty = floor_step(qty, self.instrument.quote_step)
                base_qty, spent = buy_fill(qty, price, self.instrument)
            else:
                base_qty, spent = qty / price, qty
            if spent > state.cash:
                raise TradingHalt("Покупка превышает свободный бюджет")
            fee = base_qty * self.fee_rate
            coin = "BTC"
        elif side == "Sell":
            if self.instrument:
                base_qty = floor_step(qty, self.instrument.qty_step)
            else:
                base_qty = qty
            if base_qty > state.btc:
                raise TradingHalt("Продажа превышает BTC бота")
            if self.instrument:
                sellable = sell_quantity(state.btc, price, self.instrument, self.fee_rate,
                                         reserve_base_fee=True)
                if sellable is None or base_qty > sellable:
                    raise TradingHalt("Paper-продажа меньше минимума или превышает доступный BTC")
            spent = base_qty * price
            fee = spent * self.fee_rate
            coin = "USDT"
        else:
            raise ValueError("Неизвестная сторона заявки")
        if base_qty <= ZERO:
            raise TradingHalt("Количество после округления равно нулю")
        if self.instrument:
            if side == "Buy":
                if (qty < self.instrument.min_notional or base_qty < self.instrument.min_qty
                        or spent < self.instrument.min_notional):
                    raise TradingHalt("Paper-заявка после округления меньше минимума биржи")
                try:
                    effective = replace(self.settings, fee_rate=self.fee_rate,
                                        max_slippage_bps=self.slippage_bps)
                    check_buy_exit(qty, price, self.instrument, effective, quote.spread_bps, state)
                    limit = size_buy(state, quote.ask, self.instrument, effective, quote.spread_bps)
                    if qty > limit:
                        raise RiskRejected("Покупка превышает лимит риска")
                except RiskRejected as exc:
                    raise TradingHalt(str(exc)) from None
            elif (base_qty < self.instrument.min_qty
                  or base_qty * price < self.instrument.min_notional):
                raise TradingHalt("Paper-заявка после округления меньше минимума биржи")
        if not self.storage.reserve_order(link, side, qty if side == "Buy" else base_qty, timestamp):
            return link
        self.storage.apply_fill(Fill(f"{link}-fill", link, side, base_qty, price,
                                     fee, coin, timestamp, exec_value=base_qty * price))
        self.storage.update_order(link, "Filled", f"paper-{link}")
        if self.instrument is not None:
            remaining = self.storage.portfolio().btc
            refresh_dust(self.storage, remaining, quote.bid, self.instrument, self.fee_rate)
        return link

    def recover(self):
        # One SQLite transaction applies the fill; a crash before marking the
        # order Filled can safely complete from the durable fill ledger.
        for order in self.storage.pending_orders():
            if self.storage.fill_quantity(order["link"]) > ZERO:
                self.storage.update_order(order["link"], "Filled")
            else:
                self.storage.update_order(order["link"], "Cancelled")
