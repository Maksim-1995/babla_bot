"""Crash-safe SQLite order and fill ledger; holdings belong to this bot only."""

import fcntl
import json
import sqlite3
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .models import D, Fill, Portfolio, ZERO

TERMINAL_STATUSES = {"Filled", "Cancelled", "Rejected", "Deactivated", "PartiallyFilledCanceled"}


class ProcessLock:
    def __init__(self, path):
        self.path = Path(path)
        self.file = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("a+")
        try:
            fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.file.close()
            raise RuntimeError("Другой экземпляр бота уже использует это состояние") from None
        return self

    def __exit__(self, *args):
        if self.file:
            fcntl.flock(self.file.fileno(), fcntl.LOCK_UN)
            self.file.close()


class Storage:
    def __init__(self, path, mode, initial_capital):
        initial_capital = D(initial_capital)
        if not ZERO < initial_capital <= 10:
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
                fee_coin TEXT NOT NULL, timestamp INTEGER NOT NULL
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

    def save_portfolio(self, state):
        if min(state.cash, state.btc, state.cost_basis) < ZERO:
            raise ValueError("Отрицательное состояние портфеля")
        with self.conn:
            self._save_portfolio(state)

    def reserve_order(self, link, side, qty, timestamp):
        if side not in {"Buy", "Sell"} or D(qty) <= ZERO:
            raise ValueError("Некорректная заявка")
        with self.conn:
            cursor = self.conn.execute(
                "INSERT OR IGNORE INTO orders(link,side,qty,timestamp,status) VALUES (?,?,?,?,?)",
                (link, side, str(qty), timestamp, "Prepared"))
        return cursor.rowcount == 1

    def update_order(self, link, status, exchange_id=""):
        with self.conn:
            self.conn.execute("UPDATE orders SET status=?,exchange_id=CASE WHEN ?='' THEN exchange_id ELSE ? END WHERE link=?",
                              (status, exchange_id, exchange_id, link))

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

    def pending_orders(self):
        return [order for order in self.orders() if order["status"] not in TERMINAL_STATUSES]

    def fill_quantity(self, link):
        rows = self.conn.execute("SELECT qty FROM fills WHERE order_link_id=?", (link,))
        return sum((D(row[0]) for row in rows), ZERO)

    def add_point(self, point):
        """Append one market observation without rewriting the history."""
        with self.conn:
            self.conn.execute("INSERT INTO observations(timestamp,payload) VALUES (?,?)",
                              (int(point["timestamp"]), json.dumps(point, default=str)))

    def equity_points(self):
        return [json.loads(row[0]) for row in self.conn.execute(
            "SELECT payload FROM observations ORDER BY id")]

    def apply_fill(self, fill: Fill):
        """Apply a fill and its balance effects in the same database transaction."""
        if fill.side not in {"Buy", "Sell"} or min(fill.qty, fill.price) <= ZERO:
            raise ValueError("Некорректное исполнение")
        if fill.fee and fill.fee_coin not in {"BTC", "USDT"}:
            raise ValueError("Неизвестная валюта комиссии")
        with self.conn:
            if self.conn.execute("SELECT 1 FROM fills WHERE exec_id=?", (fill.exec_id,)).fetchone():
                return False
            order = self.conn.execute("SELECT side,qty FROM orders WHERE link=?", (fill.order_link_id,)).fetchone()
            if order is None or order[0] != fill.side:
                raise ValueError("Исполнение не принадлежит заявке бота")
            state = self.portfolio()
            previous = list(self.conn.execute("SELECT qty,price FROM fills WHERE order_link_id=?", (fill.order_link_id,)))
            executed_qty = sum((D(row[0]) for row in previous), ZERO) + fill.qty
            executed_value = sum((D(row[0]) * D(row[1]) for row in previous), ZERO) + fill.qty * fill.price
            if (fill.side == "Sell" and executed_qty > D(order[1])) or (
                fill.side == "Buy" and executed_value > D(order[1])):
                raise ValueError("Исполнения превысили размер исходной заявки")
            day = datetime.fromtimestamp(fill.timestamp / 1000, tz=timezone.utc).date().isoformat()
            if state.day != day:
                state.day = day
                state.day_start_equity = state.equity(fill.price)
                state.trades_today = 0
            previous_fills = self.conn.execute("SELECT 1 FROM fills WHERE order_link_id=? LIMIT 1", (fill.order_link_id,)).fetchone()
            value = fill.qty * fill.price
            btc_fee = fill.fee if fill.fee_coin == "BTC" else ZERO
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
            if previous_fills is None:
                state.trades_today += 1
            self.conn.execute("INSERT INTO fills VALUES (?,?,?,?,?,?,?,?)", (
                fill.exec_id, fill.order_link_id, fill.side, str(fill.qty),
                str(fill.price), str(fill.fee), fill.fee_coin, fill.timestamp))
            self._save_portfolio(state)
        return True

    def close(self):
        self.conn.close()
