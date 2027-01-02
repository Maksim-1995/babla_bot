"""One Demo cash ledger, one base-asset view per spot instrument."""
import json
from dataclasses import replace

from .execution import Executor, TradingHalt, SubmissionAborted
from .models import D, EXEC_VALUE_TOLERANCE, ZERO, floor_step
from .storage import Storage


class MultiStorage(Storage):
    def __init__(self, path, mode, initial_capital, symbols, *, experimental_demo=False):
        if mode != "demo":
            raise ValueError("Только Demo")
        self.symbols = tuple(symbols)
        self.symbol = self.symbols[0]
        super().__init__(path, mode, initial_capital, experimental_demo=experimental_demo)
        with self.conn:
            if "symbol" not in {r["name"] for r in self.conn.execute("PRAGMA table_info(orders)")}:
                if self.orders():
                    raise ValueError("Требуется новая БД мультивалютного Demo")
                self.conn.execute("ALTER TABLE orders ADD COLUMN symbol TEXT NOT NULL")
                self.conn.execute("ALTER TABLE orders ADD COLUMN price_step TEXT NOT NULL")
                self.conn.execute("ALTER TABLE orders ADD COLUMN qty_step TEXT NOT NULL")
                self.conn.execute("ALTER TABLE orders ADD COLUMN quote_step TEXT NOT NULL")
            if json.loads(self.get_meta("symbols", "null")) not in (None, list(symbols)):
                raise ValueError("Изменён список пар")
            self._set_meta("symbols", json.dumps(symbols))

    def _reserve(self, link, side, qty, timestamp):
        inst = self.instruments[self.symbol]
        return self.conn.execute("""INSERT OR IGNORE INTO orders
            (link,side,qty,timestamp,status,symbol,price_step,qty_step,quote_step)
            VALUES (?,?,?,?,?,?,?,?,?)""",
            (link, side, str(qty), timestamp, "Prepared", self.symbol, str(inst.price_step),
             str(inst.qty_step), str(inst.quote_step)))

    def assets(self):
        return {s: tuple(map(D, json.loads(self.get_meta("asset:" + s, "[0,0]"))))
                for s in self.symbols}

    def portfolio(self):
        # The existing risk/settlement code works on one base quantity at a time.
        p = super().portfolio()
        p.btc, p.cost_basis = self.assets()[self.symbol]
        return p

    def _save_portfolio(self, state):
        self._set_meta("asset:" + self.symbol, json.dumps([str(state.btc), str(state.cost_basis)]))
        super()._save_portfolio(replace(state, btc=ZERO, cost_basis=ZERO))

    def _checked_fill(self, fill):
        row = self.conn.execute("SELECT symbol,price_step,qty_step,quote_step FROM orders WHERE link=?", (fill.order_link_id,)).fetchone()
        if not row or not fill.order_id or fill.symbol != self.symbol or row[0] != self.symbol:
            raise ValueError("Пара исполнения не совпадает с намерением")
        value = super()._checked_fill(fill)
        price_step = D(row["price_step"])
        qty_step = D(row["qty_step"])
        quote_step = D(row["quote_step"])
        # marketUnit=quoteCoin при покупке: execValue (котировка) фиксирована и кратна
        # quote_step; execQty (база) выводится execValue/execPrice и не квантуется qty_step.
        # Вычет qty_step применяется только подтверждённому BUY (marketUnit=quoteCoin),
        # связанному с исходной заявкой; остальная верификация — сумма в допуске, комиссия,
        # шаги цены и стоимости — без изменений. Для заявок в базовой валюте (Sell) шаг
        # количества остаётся обязательным.
        qty_aligned = floor_step(fill.qty, qty_step) == fill.qty
        cost_diff = value - fill.price * fill.qty
        quote_coin_buy = fill.side == "Buy"
        qty_step_ok = qty_aligned or (
            quote_coin_buy and abs(cost_diff) <= EXEC_VALUE_TOLERANCE
        )
        if (fill.exec_value is None
                or abs(cost_diff) > EXEC_VALUE_TOLERANCE
                or floor_step(fill.price, price_step) != fill.price
                or not qty_step_ok
                or floor_step(value, quote_step) != value):
            raise ValueError("Неподтверждённое округление исполнения")
        return value

    def rounding_remainder(self, step, fee_rate):
        row = self.conn.execute("""SELECT o.* FROM orders o JOIN fills f ON o.link=f.order_link_id
            WHERE o.symbol=? ORDER BY f.rowid DESC LIMIT 1""", (self.symbol,)).fetchone()
        if not row or row["side"] != "Sell" or row["status"] != "Filled":
            return False
        sold = D(row["qty"])
        return (self.fill_quantity(row["link"]) == sold
                and self.portfolio().btc < step * (1 + fee_rate) + sold * fee_rate)


class MultiExecutor(Executor):
    def select(self, symbol):
        if self.client.mode != "demo" or symbol not in self.storage.symbols:
            raise TradingHalt("Пара вне профиля Demo")
        self.storage.symbol = self.client._demo_symbol = symbol
        self.instrument = self.instruments[symbol]

    def select_order(self, local):
        self.select(local["symbol"])

    def recover(self):
        selected = self.storage.symbol
        try:
            super().recover()
        finally:
            self.select(selected)

    def submit(self, side, qty, timestamp):
        if self.client.mode != "demo" or self.client.symbol != self.storage.symbol:
            raise TradingHalt("Изменилась пара Demo")
        return super().submit(side, qty, timestamp)

    def _single_fractional_btc_buy(self):
        rows = self.storage.conn.execute("""
            SELECT o.status, f.side, f.qty, f.fee_coin, o.qty_step
            FROM orders o JOIN fills f ON o.link=f.order_link_id
            WHERE o.symbol='BTCUSDT' LIMIT 2""").fetchall()
        if len(rows) != 1:
            return False
        status, side, qty, fee_coin, step = rows[0]
        return (status == "Filled" and side == "Buy" and fee_coin == "BTC"
                and floor_step(D(qty), D(step)) != D(qty))

    def reconcile(self):
        selected = self.storage.symbol
        try:
            for symbol in self.storage.symbols:
                self.select(symbol)
                self._check_orders()
        finally:
            self.select(selected)
        balances = self.client.balances()
        owned = {s[:-4]: qty for s, (qty, _) in self.storage.assets().items()}
        owned["USDT"] = self.storage.portfolio().cash
        if (not isinstance(balances, dict) or set(balances) != set(owned)
                or min(*owned.values(), *balances.values()) < ZERO):
            raise TradingHalt("Неполная сверка валют Demo")
        baseline = self.storage.get_meta("wallet_baseline")
        if baseline is None:
            if self.storage.orders() or any(
                    self.storage.assets()[s][0] for s in self.storage.symbols):
                raise TradingHalt("Нет исходных остатков Demo")
            extra = {coin: balances[coin] - qty for coin, qty in owned.items()}
            if min(extra.values()) < ZERO:
                raise TradingHalt("Недостаточно средств Demo")
            baseline = json.dumps(extra, default=str)
            self.storage.set_meta("wallet_baseline", baseline)
        original = json.loads(baseline)
        if set(original) != set(owned):
            raise TradingHalt("Изменился состав кошелька")
        original = {coin: D(value) for coin, value in original.items()}
        expected = {coin: original[coin] + qty for coin, qty in owned.items()}
        if "BTCUSDT" in self.storage.symbols:
            # Only BTCUSDT has an observed projection. The quote projection
            # additionally requires the last global fill to belong to this pair.
            try:
                self.select("BTCUSDT")
                last = self.storage.conn.execute("""SELECT symbol FROM orders o
                    JOIN fills f ON o.link=f.order_link_id ORDER BY f.rowid DESC LIMIT 1""").fetchone()
                exact_quote = expected["USDT"]
                # Fractional quoteCoin buys on Demo report eight BTC wallet
                # decimals. A reserve or a full order-step truncation is a mismatch.
                if balances["BTC"] < expected["BTC"] and self._single_fractional_btc_buy():
                    unit = D("0.00000001")
                    projected = floor_step(expected["BTC"], unit)
                    if (self.settings.mode == "demo"
                            and floor_step(original["BTC"], unit) == original["BTC"]
                            and projected > original["BTC"]
                            and getattr(self.client, "wallet_btc", None) == balances["BTC"] == projected):
                        expected["BTC"] = projected
                else:
                    self._btc_demo_projection(self.storage.portfolio(), original, balances, expected)
                if not last or last[0] != "BTCUSDT":
                    expected["USDT"] = exact_quote
            finally:
                self.select(selected)
        for coin in owned:
            if original[coin] < ZERO or balances[coin] != expected[coin]:
                raise TradingHalt("Расхождение кошелька Demo " + coin)
        self.covered_cash = min(owned["USDT"], balances["USDT"] - original["USDT"])
        return min(owned[selected[:-4]], balances[selected[:-4]] - original[selected[:-4]])
