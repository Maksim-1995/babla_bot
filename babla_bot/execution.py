"""Idempotent execution. An accepted order is never treated as a filled order."""

from decimal import Decimal

from .models import D, Fill, ZERO, floor_step
from .storage import TERMINAL_STATUSES


class TradingHalt(RuntimeError):
    pass


def _link(storage, side, timestamp):
    return f"bb-{storage.get_meta('instance')}-{side[0]}-{timestamp}"


class Executor:
    def __init__(self, client, storage, slippage_bps, fee_rate=Decimal("0.001"), instrument=None):
        self.client = client
        self.storage = storage
        self.slippage_bps = D(slippage_bps)
        self.fee_rate = D(fee_rate)
        self.instrument = instrument

    def _is_dust(self, btc):
        instrument = self.instrument or self.client.get_instrument()
        if btc < instrument.qty_step:
            return True
        return btc * self.client.get_quote().bid < instrument.min_notional

    def submit(self, side, qty, timestamp):
        qty = D(qty)
        link = _link(self.storage, side, timestamp)
        existing = next((row for row in self.storage.orders() if row["link"] == link), None)
        if existing:
            self.recover()
            return link
        self.recover()
        if self.storage.pending_orders():
            raise TradingHalt("Есть незавершённая заявка; новая не отправлена")
        state = self.storage.portfolio()
        if side == "Buy" and (qty * (1 + self.fee_rate) > state.cash or
                              (state.btc > ZERO and not self._is_dust(state.btc))):
            raise TradingHalt("Покупка превышает свободный бюджет или позиция уже открыта")
        if side == "Sell" and qty > state.btc:
            raise TradingHalt("Разрешена продажа только BTC бота")
        self.reconcile()
        if not self.storage.reserve_order(link, side, qty, timestamp):
            raise TradingHalt("Заявка уже существует")
        try:
            result = self.client.place_market(side, qty, link, self.slippage_bps)
        except Exception:
            self.storage.update_order(link, "Unknown")
            # An ambiguous timeout must be queried, never retried with a new ID.
            self.recover()
            return link
        self.storage.update_order(link, "Accepted", result.get("orderId", ""))
        self.recover()
        return link

    def recover(self):
        for local in self.storage.pending_orders():
            link = local["link"]
            remote = self.client.find_order(link)
            if remote is None:
                self.storage.update_order(link, "Unknown")
                raise TradingHalt("Состояние предыдущей заявки неизвестно; повторная отправка запрещена")
            if remote.get("side") not in (None, local["side"]):
                raise TradingHalt("Сторона заявки не совпадает с локальным состоянием")
            fills = self.client.fills(link)
            for fill in fills:
                try:
                    self.storage.apply_fill(fill)
                except ValueError:
                    raise TradingHalt("Исполнение не удалось сверить с бюджетом и валютой комиссии") from None
            status = remote.get("orderStatus", "Unknown")
            cumulative = D(remote.get("cumExecQty") or 0)
            if self.storage.fill_quantity(link) != cumulative:
                self.storage.update_order(link, "AwaitingFills", remote.get("orderId", ""))
                raise TradingHalt("Данные исполнений ещё не совпадают с заявкой; новые сделки приостановлены")
            if status == "Filled" and cumulative <= ZERO:
                raise TradingHalt("Bybit сообщает Filled без исполнений")
            self.storage.update_order(link, status, remote.get("orderId", ""))
            if status not in TERMINAL_STATUSES and status not in {"New", "PartiallyFilled", "Untriggered"}:
                raise TradingHalt("Неизвестный статус заявки; требуется сверка")

    def reconcile(self):
        known = {order["link"]: order for order in self.storage.orders()}
        for remote in self.client.open_orders():
            if remote.get("orderLinkId") not in known:
                raise TradingHalt("На BTCUSDT есть посторонняя активная заявка; требуется отдельный субаккаунт")
            if known[remote["orderLinkId"]]["status"] in TERMINAL_STATUSES:
                raise TradingHalt("Биржа показывает активную заявку, локально уже завершённую; требуется сверка")
        if self.storage.pending_orders():
            raise TradingHalt("Есть активная заявка; ожидается окончательное исполнение")
        balances = self.client.balances()
        state = self.storage.portfolio()
        if balances.get("BTC", ZERO) < state.btc or balances.get("USDT", ZERO) < state.cash:
            raise TradingHalt("Кошелёк не покрывает выделенные средства бота; требуется сверка")


class PaperExecutor:
    def __init__(self, storage, fee_rate, slippage_bps, instrument=None):
        self.storage = storage
        self.fee_rate = D(fee_rate)
        self.slippage_bps = D(slippage_bps)
        self.instrument = instrument

    def submit(self, side, qty, timestamp, quote):
        qty = D(qty)
        link = _link(self.storage, side, timestamp)
        if any(order["link"] == link for order in self.storage.orders()):
            return link
        if self.storage.pending_orders():
            raise TradingHalt("Незавершённая paper-заявка требует восстановления")
        state = self.storage.portfolio()
        quote.spread_bps
        dust = self.instrument is not None and (
            state.btc < self.instrument.qty_step or state.btc * quote.bid < self.instrument.min_notional)
        if side == "Buy" and state.btc > ZERO and not dust:
            raise TradingHalt("Разрешена только одна позиция")
        slip = self.slippage_bps / 10000
        price = quote.ask * (1 + slip) if side == "Buy" else quote.bid * (1 - slip)
        if side == "Buy":
            base_qty = qty / price
            if self.instrument:
                base_qty = floor_step(base_qty, self.instrument.qty_step)
            fee = base_qty * self.fee_rate
            coin = "BTC"
        elif side == "Sell":
            base_qty = floor_step(qty, self.instrument.qty_step) if self.instrument else qty
            fee = base_qty * price * self.fee_rate
            coin = "USDT"
        else:
            raise ValueError("Неизвестная сторона заявки")
        if base_qty <= ZERO:
            raise TradingHalt("Количество после округления равно нулю")
        order_value = qty if side == "Buy" else base_qty * quote.bid
        if self.instrument and order_value < self.instrument.min_notional:
            raise TradingHalt("Paper-заявка после округления меньше минимума биржи")
        if not self.storage.reserve_order(link, side, qty, timestamp):
            return link
        self.storage.apply_fill(Fill(f"{link}-fill", link, side, base_qty, price,
                                     fee, coin, timestamp))
        self.storage.update_order(link, "Filled", f"paper-{link}")
        return link

    def recover(self):
        # One SQLite transaction applies the fill; a crash before marking the
        # order Filled can safely complete from the durable fill ledger.
        for order in self.storage.pending_orders():
            if self.storage.fill_quantity(order["link"]) > ZERO:
                self.storage.update_order(order["link"], "Filled")
            else:
                self.storage.update_order(order["link"], "Cancelled")
