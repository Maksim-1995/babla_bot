import hashlib
import json
from dataclasses import replace
from decimal import Decimal

import pytest

from babla_bot import arena
from babla_bot.config import RISK_ENV, Settings
from babla_bot.execution import TradingHalt, create_private_executor
from babla_bot.llm_demo import close_position, _close_settings
from babla_bot.models import D, Fill, Instrument, Quote, ZERO, floor_step
from babla_bot.storage import Storage


DEMO_ENV = {
    "BYBIT_DEMO_API_KEY": "demo-key",
    "BYBIT_DEMO_API_SECRET": "demo-secret",
    "BOT_INITIAL_CAPITAL_USDT": "10",
}


class DemoExecClient:
    """Клиент Demo, исполняющий рыночную заявку однократно (как Bybit Demo)."""

    def __init__(self, balance, price=D("50000")):
        self.mode = "demo"
        self.placed = []
        self.remote = {}
        self.executions = {}
        self.balance = dict(balance)
        self.now = 1_798_628_746_715
        self.instrument = Instrument(D("5"), D("0.000001"), D("0.1"))
        self.price = price

    def server_time(self):
        return self.now

    def get_instrument(self):
        return self.instrument

    def get_quote(self):
        return Quote(self.price, self.price + D("0.01"), self.now)

    def balances(self):
        return self.balance

    def open_orders(self):
        return []

    def find_order(self, link):
        return self.remote.get(link)

    def fills(self, link):
        return self.executions.get(link, [])

    def place_market(self, side, qty, link, slippage_bps):
        self.placed.append(link)
        price = self.get_quote().bid
        base = qty if side == "Sell" else floor_step(qty / price, self.instrument.qty_step)
        value = base * price
        oid = "demo-" + link
        self.remote[link] = dict(
            orderLinkId=link, side=side, orderStatus="Filled",
            cumExecQty=str(base), cumExecValue=str(value), qty=str(qty),
            symbol="BTCUSDT", orderId=oid,
            marketUnit="quoteCoin" if side == "Buy" else "baseCoin",
        )
        self.executions[link] = [
            Fill(link, link, side, base, price, D(0), "USDT", self.now, value, oid, "BTCUSDT")
        ]
        sign = 1 if side == "Buy" else -1
        self.balance["BTC"] = self.balance.get("BTC", ZERO) + sign * base
        self.balance["USDT"] = self.balance.get("USDT", ZERO) - sign * value
        return {"orderId": oid, "orderLinkId": link}


def _build_store(tmp_path, btc=D("0.000194000201558774"), cash=D("0.5218376"),
                 cost_basis=D("9.4781624"), block_entries="1", exit_pending="0",
                 balance_btc=D("1.000194000201558774"), balance_usdt=D("49990.5218376"),
                 fee_rate=D("0.001")):
    path = tmp_path / "demo.sqlite3"
    store = Storage(path, "demo", D("10"))
    store.bind_identity(hashlib.sha256(b"demo-key").hexdigest())
    state = store.portfolio()
    state.cash = cash
    state.btc = btc
    state.cost_basis = cost_basis
    store.save_portfolio(state)
    store.set_meta("wallet_baseline", json.dumps({"BTC": "1", "USDT": "49990"}))
    store.set_meta("block_entries", block_entries)
    store.set_meta("exit_pending", exit_pending)
    store.set_meta("experiment", "demo-close-t")
    store.set_meta("profile_sha256", "x")
    client = DemoExecClient({"BTC": balance_btc, "USDT": balance_usdt})
    settings = Settings(mode="demo", api_key="demo-key", api_secret="demo-secret",
                        initial_capital=D("10"), fee_rate=fee_rate)
    _, executor, _ = create_private_executor(settings, store, client=client)
    return store, client, executor, settings


def test_close_position_sells_bot_btc_preserves_buy_block(tmp_path):
    store, client, executor, settings = _build_store(tmp_path)
    link = close_position(settings, store, client, executor, confirm_demo=True)
    assert client.placed == [link]
    orders = store.orders()
    sells = [o for o in orders if o["side"] == "Sell"]
    assert len(sells) == 1
    sell = sells[0]
    assert sell["status"] == "Filled"
    assert sell["qty"] == "0.000193"
    assert store.fill_quantity(link) == D("0.000193")
    state = store.portfolio()
    # Продан только BTC бота; остаточная пыль остаётся, БТЦ владельца не продан.
    assert state.btc == D("0.000001000201558774")
    assert state.cash == D("0.5218376") + D("0.000193") * D("50000")
    assert state.cost_basis > 0
    assert state.realized_pnl != 0
    # Блокировка входов сохраняется, выход выполнен.
    assert store.get_meta("block_entries") == "1"
    assert store.get_meta("exit_pending") == "0"
    assert store.get_meta("wallet_baseline") == '{"BTC": "1", "USDT": "49990"}'
    assert store.get_meta("dust_warning")


def test_close_position_prevents_resell_while_exit_pending(tmp_path):
    store, client, executor, settings = _build_store(tmp_path, exit_pending="1")
    with pytest.raises(TradingHalt, match="повторная продажа запрещена"):
        close_position(settings, store, client, executor, confirm_demo=True)
    assert client.placed == []
    assert store.get_meta("exit_pending") == "1"


def test_close_position_prevents_resell_with_pending_order(tmp_path):
    store, client, executor, settings = _build_store(tmp_path)
    store.reserve_order("pend-sell", "Sell", D("0.0001"), 1_798_628_746_716)
    with pytest.raises(TradingHalt, match="незавершённая заявка"):
        close_position(settings, store, client, executor, confirm_demo=True)
    assert client.placed == []
    assert store.pending_orders()[0]["link"] == "pend-sell"


def test_close_position_wallet_shortfall_halts_without_order(tmp_path):
    # Кошелёк не покрывает выделенные средства бота (нет BTC бота сверх baseline).
    store, client, executor, settings = _build_store(
        tmp_path, balance_btc=D("1"), balance_usdt=D("49990"))
    with pytest.raises(TradingHalt, match="Кошелёк"):
        close_position(settings, store, client, executor, confirm_demo=True)
    assert client.placed == []
    assert all(o["side"] == "Buy" for o in store.orders())
    assert store.get_meta("exit_pending") == "0"


def test_close_position_unsellable_dust_no_order(tmp_path):
    store, client, executor, settings = _build_store(
        tmp_path, btc=D("0.0000005"), balance_btc=D("1.0000005"))
    with pytest.raises(TradingHalt, match="минимума продажи"):
        close_position(settings, store, client, executor, confirm_demo=True)
    assert client.placed == []
    assert all(o["side"] == "Buy" for o in store.orders())
    assert store.get_meta("exit_pending") == "0"
    assert store.get_meta("dust_warning")


def test_close_position_requires_demo_and_confirm(tmp_path):
    store, client, executor, settings = _build_store(tmp_path)
    live = replace(settings, mode="live")
    with pytest.raises(ValueError, match="только в Bybit Demo"):
        close_position(live, store, client, executor, confirm_demo=True)
    with pytest.raises(ValueError, match="подтверждение оператором"):
        close_position(settings, store, client, executor, confirm_demo=False)
    assert client.placed == []


def test_close_settings_loads_risk_from_profile(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data" / "llm-demo" / "demo-close-t"
    root.mkdir(parents=True)
    profile = {"experiment": "demo-close-t", "source": "demo",
               "risk": {"fee_rate": "0.002", "max_position_usdt": "4.00"}}
    (root / "profile.json").write_text(json.dumps(profile))
    env = dict(DEMO_ENV)
    settings = _close_settings(env, "demo-close-t")
    assert settings.mode == "demo"
    assert settings.initial_capital == D("10")
    assert settings.fee_rate == D("0.002")
    assert settings.max_position_usdt == D("4.00")
    assert settings.api_key == "demo-key"
    assert settings.api_secret == "demo-secret"


def test_close_settings_rejects_mixed_keys(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    env = dict(DEMO_ENV, BYBIT_DEMO_API_KEY="live-key")
    monkeypatch.setenv("BYBIT_LIVE_API_KEY", "live-key")
    monkeypatch.setenv("BYBIT_LIVE_API_SECRET", "live-secret")
    with pytest.raises(ValueError, match="независимые ключи"):
        _close_settings(env, "demo-close-t")


def test_cli_close_position_requires_confirm(monkeypatch, tmp_path):
    from babla_bot import cli
    monkeypatch.chdir(tmp_path)
    import babla_bot.llm_demo as demo

    exp = "demo-cli-close"
    root = tmp_path / "data" / "llm-demo" / exp
    root.mkdir(parents=True)
    profile = {"experiment": exp, "source": "demo", "risk": {
        "fee_rate": "0.001", "max_position_usdt": "9.50", "risk_per_trade_usdt": "0.25",
        "stop_pct": "0.02", "max_daily_loss_usdt": "0.50", "max_drawdown_pct": "0.10",
        "max_trades_per_day": 4, "max_spread_bps": "10", "max_slippage_bps": "10",
        "simulation_spread_bps": "2", "poll_seconds": 30, "watchdog_seconds": 60,
        "initial_capital": "10"}}
    (root / "profile.json").write_text(json.dumps(profile))
    db = Storage(root / "demo.sqlite3", "demo", D("10"))
    db.set_meta("profile_sha256", arena.digest(json.dumps(profile)))
    db.close()

    calls = []

    class StubExec:
        def recover(self):
            pass

        def reconcile(self):
            return D("0.000194")

        def submit(self, side, qty, timestamp):
            calls.append((side, qty, timestamp))
            return "link"

    class StubClient:
        mode = "demo"

        def demo_uid(self):
            return 101

        def get_quote(self):
            return Quote(D("50000"), D("50001"), 1000)

        def get_instrument(self):
            return Instrument(D(5), D("0.000001"), D("0.1"))

        def server_time(self):
            return 1_798_628_746_715

    def fake_factory(settings, storage, client=None):
        calls.append(("factory", settings.mode))
        return StubClient(), StubExec(), settings

    monkeypatch.setattr(demo, "create_private_executor", fake_factory)
    monkeypatch.setattr(demo, "close_position",
                        lambda s, st, c, e, *, confirm_demo: calls.append(("close", confirm_demo)))
    monkeypatch.setattr(demo, "dotenv_values", lambda *a, **kw: DEMO_ENV)

    # Без явного подтверждения — отказ.
    assert cli.main(["llm-demo", "--experiment", exp, "--close-position"]) == 2
    assert calls == []
    # С подтверждением — исполняется однократно.
    assert cli.main(["llm-demo", "--experiment", exp, "--close-position", "--confirm-demo"]) == 0
    assert calls == [("factory", "demo"), ("close", True)]
