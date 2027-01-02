"""Crash-safe SQLite order and fill ledger; holdings belong to this bot only."""

import fcntl
import json
import sqlite3
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from .models import EXEC_VALUE_TOLERANCE, D, Fill, Portfolio, ZERO

TERMINAL_STATUSES = {"Filled", "Cancelled", "Rejected", "Deactivated", "PartiallyFilledCanceled"}


class ProcessLock:
    def __init__(self, path, *, shared=False):
        self.path = Path(path)
        self.operation = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        self.file = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("a+")
        try:
            fcntl.flock(self.file.fileno(), self.operation | fcntl.LOCK_NB)
        except BlockingIOError:
            self.file.close()
            raise LockBusy(self.path.name) from None
        return self

    def __exit__(self, *args):
        if self.file:
            fcntl.flock(self.file.fileno(), fcntl.LOCK_UN)
            self.file.close()


class LockBusy(RuntimeError):
    """Safe, path-free description of an occupied process interlock."""

    def __init__(self, filename):
        self.scope = {
            "session.lock": "общая блокировка старой версии",
            "experiment.lock": "профиль эксперимента",
        }.get(filename, "Demo UID" if filename.startswith("wallet-") else "состояние процесса")
        super().__init__("Другой экземпляр бота уже использует это состояние")


class Storage:
    symbol = "BTCUSDT"

    def _checked_fill(self, fill):
        return self._validate_fill(fill, self.symbol[:-4])

    def _reserve(self, link, side, qty, timestamp):
        return self.conn.execute(
            "INSERT OR IGNORE INTO orders(link,side,qty,timestamp,status) VALUES (?,?,?,?,?)",
            (link, side, str(qty), timestamp, "Prepared"))

    @classmethod
    def open_report(cls, path):
        """Read a historical ledger without running schema upgrades or recovery."""
        db = cls.__new__(cls)
        db.conn = sqlite3.connect(Path(path).absolute().as_uri() + "?mode=ro", uri=True)
        db.conn.row_factory = sqlite3.Row
        return db

    def __init__(self, path, mode, initial_capital, *, experimental_demo=False):
        initial_capital = D(initial_capital)
        if experimental_demo:
            if mode != "demo" or initial_capital != 100:
                raise ValueError("Experimental доступен только в Demo с 100 USDT")
        elif not ZERO < initial_capital <= 10:
            raise ValueError("Начальный капитал должен быть больше 0 и не более 10 USDT")
        if mode not in {"paper", "demo", "live"}:
            raise ValueError("Неизвестный режим")
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, timeout=10)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=FULL")
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS orders (
                link TEXT PRIMARY KEY, side TEXT NOT NULL, qty TEXT NOT NULL,
                timestamp INTEGER NOT NULL, status TEXT NOT NULL, exchange_id TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS fills (
                exec_id TEXT PRIMARY KEY, order_link_id TEXT NOT NULL, side TEXT NOT NULL,
                qty TEXT NOT NULL, price TEXT NOT NULL, fee TEXT NOT NULL,
                fee_coin TEXT NOT NULL, timestamp INTEGER NOT NULL, exec_value TEXT
            );
            CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp INTEGER NOT NULL, payload TEXT NOT NULL
            );
        """)
        previous_mode = self.get_meta("mode")
        if previous_mode is None:
            with self.conn:
                self._set_meta("mode", mode)
                self._set_meta("initial_capital", str(initial_capital))
                self._set_meta("instance", uuid.uuid4().hex[:10])
                self._save_portfolio(Portfolio(initial_capital, peak_equity=initial_capital,
                                                day_start_equity=initial_capital))
        elif previous_mode != mode or D(self.get_meta("initial_capital")) != initial_capital:
            self.close()
            raise ValueError("Режим или начальный капитал не совпадает с существующей БД")
        if "exec_value" not in {row["name"] for row in self.conn.execute("PRAGMA table_info(fills)")}:
            self.conn.execute("ALTER TABLE fills ADD COLUMN exec_value TEXT")

    def _set_meta(self, key, value):
        self.conn.execute("INSERT INTO metadata(key,value) VALUES (?,?) "
                          "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, str(value)))

    def set_meta(self, key, value):
        with self.conn:
            self._set_meta(key, value)

    def get_meta(self, key, default=None):
        row = self.conn.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    def bind_identity(self, identity):
        existing = self.get_meta("identity")
        if existing is not None and existing != identity:
            raise ValueError("Состояние привязано к другому API-аккаунту")
        self.set_meta("identity", identity)

    def portfolio(self):
        raw = json.loads(self.get_meta("portfolio"))
        for key in ("cash", "btc", "cost_basis", "realized_pnl", "peak_equity", "day_start_equity"):
            raw[key] = D(raw[key])
        return Portfolio(**raw)

    def _save_portfolio(self, state):
        self._set_meta("portfolio", json.dumps(asdict(state), default=str))

    def halt(self, reason):
        with self.conn:
            self._set_meta("halt_reason", reason)
            self._set_meta("block_entries", "1")

    def resume_entries(self):
        if self.pending_orders() or self.get_meta("wallet_warning"):
            raise ValueError("Сначала требуется сверка заявок и кошелька")
        with self.conn:
            self._set_meta("block_entries", "0")
            self._set_meta("halt_reason", "")

    def save_portfolio(self, state, *, exit_pending=None):
        if min(state.cash, state.btc, state.cost_basis) < ZERO:
            raise ValueError("Отрицательное состояние портфеля")
        with self.conn:
            self._save_portfolio(state)
            if exit_pending is not None:
                self._set_meta("exit_pending", "1" if exit_pending else "0")

    def reserve_order(self, link, side, qty, timestamp):
        amount = D(qty)
        if (not isinstance(link, str) or not link or side not in {"Buy", "Sell"}
                or not amount.is_finite() or amount <= ZERO or not isinstance(timestamp, int)):
            raise ValueError("Некорректная заявка")
        with self.conn:
            cursor = self._reserve(link, side, amount, timestamp)
        return cursor.rowcount == 1

    def update_order(self, link, status, exchange_id=""):
        if not isinstance(status, str) or not status:
            raise ValueError("Некорректный статус заявки")
        if exchange_id is not None and (not isinstance(exchange_id, str) or exchange_id.strip() != exchange_id):
            raise ValueError("Некорректный идентификатор заявки")
        incoming = exchange_id or ""
        with self.conn:
            changed = self.conn.execute("""
                UPDATE orders SET status=:status,
                    exchange_id=CASE WHEN exchange_id='' THEN :incoming ELSE exchange_id END
                WHERE link=:link AND (:incoming='' OR (
                    exchange_id IN ('', :incoming) AND NOT EXISTS (
                        SELECT 1 FROM orders WHERE exchange_id=:incoming AND link<>:link
                    )))
            """, {"link": link, "status": status, "incoming": incoming})
            if changed.rowcount != 1:
                raise ValueError("Несовпадение заявки или exchange_id; требуется сверка")

    def orders(self):
        return [dict(row) for row in self.conn.execute("SELECT * FROM orders ORDER BY timestamp,link")]

    def executed_orders(self):
        """Orders with confirmed fills, dated by their first actual execution."""
        rows = self.conn.execute("""
            SELECT orders.link, orders.side, orders.qty, orders.status,
                   orders.exchange_id, MIN(fills.timestamp) AS timestamp,
                   orders.timestamp AS created_timestamp
            FROM orders JOIN fills ON fills.order_link_id=orders.link
            GROUP BY orders.link
            ORDER BY MIN(fills.timestamp), orders.link
        """)
        return [dict(row) for row in rows]

    def rounding_remainder(self, step, fee_rate):
        """Only a completed sell can leave reusable step/fee dust."""
        last = self.conn.execute("""
            SELECT orders.side, orders.status, orders.qty, orders.link
            FROM fills JOIN orders ON orders.link = fills.order_link_id
            ORDER BY fills.rowid DESC LIMIT 1
        """).fetchone()
        if not last or last["side"] != "Sell" or last["status"] != "Filled":
            return False
        sold = D(last["qty"])
        return (self.fill_quantity(last["link"]) == sold
                and self.portfolio().btc < step * (1 + fee_rate) + sold * fee_rate)

    def pending_orders(self):
        return [order for order in self.orders() if order["status"] not in TERMINAL_STATUSES]

    def fill_quantity(self, link):
        rows = self.conn.execute("SELECT qty FROM fills WHERE order_link_id=?", (link,))
        return sum((D(row[0]) for row in rows), ZERO)

    def fill_ids(self, link):
        return {row[0] for row in self.conn.execute(
            "SELECT exec_id FROM fills WHERE order_link_id=?", (link,))}

    def add_point(self, point):
        """Append one market observation without rewriting the history."""
        with self.conn:
            self.conn.execute("INSERT INTO observations(timestamp,payload) VALUES (?,?)",
                              (int(point["timestamp"]), json.dumps(point, default=str)))

    def equity_points(self):
        return [json.loads(row[0]) for row in self.conn.execute(
            "SELECT payload FROM observations ORDER BY id")]

    @staticmethod
    def _validate_fill(fill: Fill, base):
        if (not isinstance(fill.exec_id, str) or not fill.exec_id or len(fill.exec_id) > 256
                or fill.exec_id.strip() != fill.exec_id):
            raise ValueError("Некорректный exec_id исполнения")
        if not isinstance(fill.order_link_id, str) or not fill.order_link_id:
            raise ValueError("Некорректная привязка исполнения к заявке")
        if fill.side not in ("Buy", "Sell"):
            raise ValueError("Некорректная сторона исполнения")
        values = (fill.qty, fill.price, fill.fee)
        if any(not isinstance(value, Decimal) or not value.is_finite() for value in values):
            raise ValueError("Некорректные числа исполнения")
        if fill.qty <= ZERO or fill.price <= ZERO or fill.fee < ZERO:
            raise ValueError("Недопустимая цена, количество или отрицательная комиссия")
        if fill.fee_coin not in (base, "USDT"):
            raise ValueError("Неизвестная валюта комиссии")
        if type(fill.timestamp) is not int or not 0 <= fill.timestamp < 253402300800000:
            raise ValueError("Некорректное время исполнения")
        value = fill.qty * fill.price
        if not value.is_finite() or value <= ZERO:
            raise ValueError("Некорректная стоимость исполнения")
        if fill.exec_value is not None:
            if (not isinstance(fill.exec_value, Decimal) or not fill.exec_value.is_finite() or fill.exec_value <= ZERO
                    or abs(fill.exec_value - value) > EXEC_VALUE_TOLERANCE):
                raise ValueError("execValue не совпадает с qty*price; требуется сверка")
            value = fill.exec_value
        if fill.fee >= (fill.qty if fill.fee_coin == base else value):
            raise ValueError("Комиссия не может поглощать всё исполнение")
        return value

    def apply_fill(self, fill: Fill):
        return self.apply_fills([fill])[0]

    def apply_fills(self, fills):
        """One exchange snapshot is committed in full or rolled back in full."""
        with self.conn:
            return [self._apply_fill(fill) for fill in fills]

    def _apply_fill(self, fill):
        value = self._checked_fill(fill)
        order = self.conn.execute(
            "SELECT side,qty,exchange_id FROM orders WHERE link=?", (fill.order_link_id,)).fetchone()
        if (order is None or order["side"] != fill.side or fill.symbol not in (None, self.symbol)
                or (fill.order_id is not None and fill.order_id != order["exchange_id"])):
            raise ValueError("Исполнение не принадлежит заявке бота")
        duplicate = self.conn.execute("SELECT * FROM fills WHERE exec_id=?", (fill.exec_id,)).fetchone()
        if duplicate is not None:
            original = (duplicate["order_link_id"], duplicate["side"], D(duplicate["qty"]),
                        D(duplicate["price"]), D(duplicate["fee"]), duplicate["fee_coin"],
                        duplicate["timestamp"], self._fill_value(duplicate))
            incoming = (fill.order_link_id, fill.side, fill.qty, fill.price,
                        fill.fee, fill.fee_coin, fill.timestamp, value)
            if original != incoming:
                raise ValueError("Дубликат exec_id с другим содержимым; требуется сверка")
            return False
        state = self.portfolio()
        if min(state.cash, state.btc, state.cost_basis) < ZERO:
            raise ValueError("Отрицательный остаток до исполнения; требуется сверка")
        previous = list(self.conn.execute(
            "SELECT qty,price,exec_value FROM fills WHERE order_link_id=?", (fill.order_link_id,)))
        executed_qty = sum((D(row["qty"]) for row in previous), ZERO) + fill.qty
        executed_value = sum((self._fill_value(row) for row in previous), ZERO) + value
        if (fill.side == "Sell" and executed_qty > D(order["qty"])) or (
            fill.side == "Buy" and executed_value > D(order["qty"])):
            raise ValueError("Исполнения превысили размер исходной заявки")
        day = datetime.fromtimestamp(fill.timestamp / 1000, tz=timezone.utc).date().isoformat()
        if state.day != day and (not state.day or day > state.day):
            state.day = day
            state.day_start_equity = state.equity(fill.price)
            state.trades_today = 0
        btc_fee = fill.fee if fill.fee_coin == self.symbol[:-4] else ZERO
        usdt_fee = fill.fee if fill.fee_coin == "USDT" else ZERO
        if fill.side == "Buy":
            received = fill.qty - btc_fee
            spent = value + usdt_fee
            if received <= ZERO or spent > state.cash:
                raise ValueError("Исполнение покупки превысило выделенный бюджет")
            state.cash -= spent
            state.btc += received
            state.cost_basis += spent
        else:
            removed = fill.qty + btc_fee
            if removed <= ZERO or removed > state.btc:
                raise ValueError("Продажа затрагивает BTC вне портфеля бота")
            allocated_cost = state.cost_basis * removed / state.btc
            proceeds = value - usdt_fee
            state.cash += proceeds
            state.btc -= removed
            state.cost_basis -= allocated_cost
            state.realized_pnl += proceeds - allocated_cost
        if min(state.cash, state.btc, state.cost_basis) < ZERO:
            raise ValueError("Отрицательный остаток после исполнения; требуется сверка")
        if not previous and state.day == day:
            state.trades_today += 1
        self.conn.execute("""
            INSERT INTO fills(exec_id,order_link_id,side,qty,price,fee,fee_coin,timestamp,exec_value)
            VALUES (?,?,?,?,?,?,?,?,?)
        """, (fill.exec_id, fill.order_link_id, fill.side, str(fill.qty), str(fill.price),
              str(fill.fee), fill.fee_coin, fill.timestamp, str(value)))
        self._save_portfolio(state)
        return True

    @staticmethod
    def _fill_value(row):
        # Pre-migration entries were accounted for at exactly qty * price.
        return D(row["exec_value"]) if row["exec_value"] is not None else D(row["qty"]) * D(row["price"])

    def close(self):
        self.conn.close()
