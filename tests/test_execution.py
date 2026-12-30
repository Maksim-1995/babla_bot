from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace

import pytest

from babla_bot.execution import Executor, PaperExecutor, TradingHalt
from babla_bot.models import D, Fill, Instrument, Quote
from babla_bot.storage import ProcessLock, Storage


@pytest.fixture
def store():
    value = Storage(":memory:", "paper", D(10))
    yield value
    value.close()


def fill(store, exec_id="fill-1", side="Buy", qty="0.0001", price="50000", fee="0.0000001", coin="BTC", link="buy"):
    store.reserve_order(link, side, D(5) if side == "Buy" else D(qty), 1)
    return Fill(exec_id, link, side, D(qty), D(price), D(fee), coin, 1)


def test_buy_fee_in_btc_and_duplicate_fill_are_accounted_once(store):
    execution = fill(store)
    assert store.apply_fill(execution)
    assert not store.apply_fill(execution)
    state = store.portfolio()
    assert state.cash == 5
    assert state.btc == D("0.0000999")
    assert state.cost_basis == 5
    assert state.trades_today == 1


def test_buy_fee_in_usdt_and_sell_realized_pnl(store):
    store.apply_fill(fill(store, fee="0.005", coin="USDT"))
    store.apply_fill(fill(store, "sell-1", "Sell", "0.0001", "60000", "0.006", "USDT", "sell"))
    state = store.portfolio()
    assert state.cash == D("10.989")
    assert state.btc == 0
    assert state.cost_basis == 0
    assert state.realized_pnl == D("0.989")


def test_btc_fee_on_sell_includes_additional_btc_and_proportional_cost(store):
    store.apply_fill(fill(store, fee="0", coin="BTC"))
    store.apply_fill(fill(store, "sell-1", "Sell", "0.00009", "60000", "0.0000001", "BTC", "sell"))
    state = store.portfolio()
    assert state.btc == D("0.0000099")
    assert state.cost_basis == D("0.495")
    assert state.realized_pnl == D("0.895")


def test_partial_fills_count_one_trade_and_atomic_overspend(store):
    first = fill(store, qty="0.00005", fee="0")
    second = Fill("fill-2", "buy", "Buy", D("0.00005"), D(50000), D(0), "BTC", 2)
    store.apply_fill(first)
    store.apply_fill(second)
    assert store.portfolio().trades_today == 1
    with pytest.raises(ValueError, match="размер исходной заявки"):
        store.apply_fill(Fill("too-big", "buy", "Buy", D(1), D(50000), D(0), "BTC", 3))
    assert store.fill_quantity("buy") == D("0.0001")
    assert store.portfolio().cash == 5


def test_sell_cannot_use_preexisting_wallet_btc(store):
    with pytest.raises(ValueError, match="вне портфеля"):
        store.apply_fill(fill(store, side="Sell", fee="0", coin="USDT", link="sell"))
    assert store.portfolio().btc == 0


def test_unknown_fee_coin_stops_before_ledger_write(store):
    with pytest.raises(ValueError, match="валюта"):
        store.apply_fill(fill(store, fee="0.1", coin="ETH"))
    assert store.fill_quantity("buy") == 0
    assert store.portfolio().cash == 10


def test_budget_and_mode_binding_survive_restart(tmp_path):
    path = tmp_path / "state.db"
    original = Storage(path, "demo", D(10))
    original.bind_identity("account-a")
    original.reserve_order("old-order", "Buy", D(5), 1)
    original.close()
    restarted = Storage(path, "demo", D(10))
    assert restarted.pending_orders()[0]["link"] == "old-order"
    with pytest.raises(ValueError, match="API-аккаунту"):
        restarted.bind_identity("account-b")
    restarted.close()
    with pytest.raises(ValueError, match="не совпадает"):
        Storage(path, "live", D(10))
    with pytest.raises(ValueError, match="не совпадает"):
        Storage(path, "demo", D(9))


@pytest.mark.parametrize("capital", ["0", "-1", "10.01", "Infinity", "NaN"])
def test_storage_enforces_capital_cap(capital):
    with pytest.raises(ValueError):
        Storage(":memory:", "paper", capital)


def test_process_lock_rejects_second_instance(tmp_path):
    path = tmp_path / "bot.lock"
    with ProcessLock(path):
        with pytest.raises(RuntimeError, match="Другой экземпляр"):
            with ProcessLock(path):
                pass
    with ProcessLock(path):
        pass


class FakeClient:
    def __init__(self):
        self.placed = []
        self.remote = {}
        self.executions = {}
        self.balance = {"BTC": D(1), "USDT": D(100)}
        self.timeout = False

    def find_order(self, link):
        return self.remote.get(link)

    def fills(self, link):
        return self.executions.get(link, [])

    def open_orders(self):
        return [order for order in self.remote.values() if order["orderStatus"] == "New"]

    def balances(self):
        return self.balance

    def get_instrument(self):
        return Instrument(D(5), D("0.000001"), D("0.1"))

    def get_quote(self):
        return Quote(D(50000), D(50001), 1000)

    def place_market(self, side, qty, link, slippage_bps):
        self.placed.append(link)
        if self.timeout:
            raise TimeoutError("api_secret=DO-NOT-LOG")
        self.remote[link] = dict(orderLinkId=link, side=side, orderStatus="New", cumExecQty="0",
                                 orderId="exchange-1", symbol="BTCUSDT", qty=str(qty), cumExecValue="0",
                                 marketUnit="quoteCoin" if side == "Buy" else "baseCoin")
        return {"orderId": "exchange-1", "orderLinkId": link}


def test_create_ack_is_not_fill_and_duplicate_signal_does_not_resubmit(store):
    client = FakeClient()
    executor = Executor(client, store, D(5))
    link = executor.submit("Buy", D(5), 1000)
    assert store.portfolio().btc == 0
    assert store.pending_orders()[0]["status"] == "New"
    assert executor.submit("Buy", D(5), 1000) == link
    assert client.placed == [link]
    with pytest.raises(TradingHalt, match="незавершённая"):
        executor.submit("Buy", D(5), 2000)


def test_timeout_unknown_order_never_resubmits_even_after_restart(tmp_path):
    path = tmp_path / "state.db"
    store = Storage(path, "demo", D(10))
    client = FakeClient()
    from babla_bot.config import Settings
    from babla_bot.execution import create_private_executor

    client.mode = "demo"
    client.timeout = True
    settings = Settings(mode="demo", api_key="dummy", api_secret="dummy")

    def submit(storage, timestamp):
        _, executor, _ = create_private_executor(settings, storage, client=client)
        def guard(side, qty):
            executor.before_post = lambda: None
            return qty, timestamp, client.get_instrument(), client.get_quote()

        executor.guard = guard
        executor.submit("Buy", D(6), timestamp)

    with pytest.raises(TradingHalt, match="неизвестно") as error:
        submit(store, 1000)
    assert "DO-NOT-LOG" not in str(error.value)
    store.close()
    restarted = Storage(path, "demo", D(10))
    with pytest.raises(TradingHalt, match="неизвестно"):
        submit(restarted, 2000)
    assert len(client.placed) == 1
    restarted.close()


def test_recover_partial_fill_then_cancel_preserves_bot_holdings(store):
    client = FakeClient()
    executor = Executor(client, store, D(5))
    link = executor.submit("Buy", D(5), 1000)
    client.remote[link].update(orderStatus="PartiallyFilled", cumExecQty="0.00005", cumExecValue="2.5")
    client.executions[link] = [Fill("p1", link, "Buy", D("0.00005"), D(50000), D("0.00000005"), "BTC", 1001,
                                    exec_value=D("2.5"), order_id="exchange-1", symbol="BTCUSDT")]
    executor.recover()
    executor.recover()
    assert store.portfolio().btc == D("0.00004995")
    assert store.portfolio().cash == D("7.5")
    client.remote[link]["orderStatus"] = "PartiallyFilledCanceled"
    executor.recover()
    assert not store.pending_orders()
    assert store.portfolio().trades_today == 1


def test_terminal_order_without_all_fills_remains_pending(store):
    client = FakeClient()
    executor = Executor(client, store, D(5))
    link = executor.submit("Buy", D(5), 1000)
    client.remote[link].update(orderStatus="Filled", cumExecQty="0.0001", cumExecValue="5")
    with pytest.raises(TradingHalt, match="исполнений"):
        executor.recover()
    assert store.pending_orders()[0]["status"] == "AwaitingFills"


def test_reconcile_rejects_external_orders_and_insufficient_balance(store):
    client = FakeClient()
    executor = Executor(client, store, D(5))
    client.remote["external"] = dict(orderLinkId="external", orderStatus="New")
    with pytest.raises(TradingHalt, match="посторонняя"):
        executor.reconcile()
    client.remote.clear()
    client.balance["USDT"] = D(9)
    with pytest.raises(TradingHalt, match="Кошелёк"):
        executor.reconcile()


def test_paper_accounts_fees_slippage_and_duplicate_intent(store):
    executor = PaperExecutor(store, D("0.001"), D(5))
    quote = Quote(D(49999), D(50001), 1000)
    link = executor.submit("Buy", D(5), 1000, quote)
    expected_qty = D(5) / (quote.ask * D("1.0005")) * D("0.999")
    assert store.portfolio().btc == expected_qty
    assert executor.submit("Buy", D(5), 1000, quote) == link
    assert store.portfolio().cash == 5
    assert len(store.orders()) == 1


def test_paper_recovers_crash_between_fill_and_order_status(store):
    store.apply_fill(fill(store))
    PaperExecutor(store, D("0.001"), D(5)).recover()
    assert not store.pending_orders()
    assert store.portfolio().btc == D("0.0000999")


def test_executor_reserves_quote_fee_before_sending_order(store):
    client = FakeClient()
    with pytest.raises(TradingHalt, match="бюджет"):
        Executor(client, store, D(5), fee_rate=D("0.001")).submit("Buy", D(10), 1000)
    assert not client.placed
    assert not store.orders()


def seed_sale_dust(store):
    store.apply_fill(fill(store, qty=".00010019", price="49000"))
    store.update_order("buy", "Filled")
    store.apply_fill(fill(store, "sale", "Sell", "0.000099", "51000", fee="0", coin="USDT", link="sell"))
    store.update_order("sell", "Filled")
    assert store.portfolio().btc == D("0.00000109")


def test_dust_below_minimum_notional_can_join_next_position(store):
    seed_sale_dust(store)
    client = FakeClient()
    assert store.portfolio().btc > client.get_instrument().qty_step
    Executor(client, store, D(5)).submit("Buy", D(6), 1000)
    assert len(client.placed) == 1


def test_paper_dust_can_join_next_position_with_instrument(store):
    seed_sale_dust(store)
    instrument = Instrument(D(5), D("0.000001"), D("0.1"))
    PaperExecutor(store, D("0.001"), D(5), instrument=instrument).submit(
        "Buy", D(6), 1000, Quote(D(50000), D(50001), 1000))
    assert store.portfolio().btc > D("0.00001")


def test_paper_rejects_rounded_buy_below_minimum(store):
    instrument = Instrument(D(5), D("0.000001"), D("0.1"))
    executor = PaperExecutor(store, D(".001"), D(5), instrument=instrument)
    with pytest.raises(TradingHalt, match="меньше минимума"):
        executor.submit("Buy", D(5), 1000, Quote(D(50000), D(50001), 1000))
    assert not store.orders()
    assert store.portfolio().cash == 10


@pytest.mark.parametrize("status", ["Filled", "PartiallyFilledCanceled"])
def test_unsellable_buy_is_not_rounding_dust(store, status):
    store.apply_fill(fill(store, qty="0.00001", fee="0"))
    store.update_order("buy", status)
    instrument = Instrument(D(5), D("0.000001"), D("0.1"))
    executor = PaperExecutor(store, D(".001"), D(5), instrument=instrument)
    with pytest.raises(TradingHalt, match="одна позиция"):
        executor.submit("Buy", D(6), 1000, Quote(D(50000), D(50001), 1000))
    assert len(store.orders()) == 1


def test_day_start_equity_is_recorded_before_first_fill_fee(store):
    store.apply_fill(fill(store, fee="0.005", coin="USDT"))
    assert store.portfolio().day_start_equity == 10
    assert store.portfolio().equity(D(50000)) == D("9.995")


def test_observations_persist_without_overwriting_prior_samples(tmp_path):
    path = tmp_path / "observations.db"
    store = Storage(path, "paper", 10)
    store.add_point({"timestamp": 1000, "equity": "10"})
    store.add_point({"timestamp": 1000, "equity": "9.99"})
    store.close()
    store = Storage(path, "paper", 10)
    assert store.equity_points() == [
        {"timestamp": 1000, "equity": "10"}, {"timestamp": 1000, "equity": "9.99"}]
    store.close()


def test_reconcile_halts_when_exchange_reopens_locally_terminal_order(store):
    client = FakeClient()
    executor = Executor(client, store, D(5))
    link = executor.submit("Buy", D(5), 1000)
    store.update_order(link, "Cancelled")
    with pytest.raises(TradingHalt, match="локально уже завершённую"):
        executor.reconcile()
    assert store.pending_orders()[0]["link"] == link
    client.remote.clear()
    with pytest.raises(TradingHalt, match="неизвестно"):
        executor.recover()
    assert store.pending_orders()[0]["exchange_id"] == "exchange-1"


def test_total_execution_size_cannot_exceed_reserved_order_even_with_enough_cash(store):
    first = fill(store, qty="0.0001", fee="0")
    store.apply_fill(first)
    with pytest.raises(ValueError, match="размер исходной заявки"):
        store.apply_fill(Fill("excess", "buy", "Buy", D("0.000001"), D(50000), D(0), "BTC", 2))
    assert store.portfolio().cash == 5
    assert store.fill_quantity("buy") == D("0.0001")


def test_quote_fee_overspend_rolls_back_fill_and_state(store):
    store.reserve_order("all-cash", "Buy", D(10), 1)
    with pytest.raises(ValueError, match="бюджет"):
        store.apply_fill(Fill("fee-too-big", "all-cash", "Buy", D("0.0002"), D(50000), D("0.01"), "USDT", 1))
    assert store.portfolio().cash == 10
    assert store.fill_quantity("all-cash") == 0


def test_executed_orders_excludes_unfilled_cancel_and_dates_by_actual_fill(store):
    store.reserve_order("unfilled", "Buy", D(5), 100)
    store.update_order("unfilled", "Cancelled")
    store.reserve_order("partial", "Buy", D(5), 200)
    store.apply_fill(Fill("partial-1", "partial", "Buy", D("0.00001"), D(50000), D(0), "BTC", 400))
    store.apply_fill(Fill("partial-2", "partial", "Buy", D("0.00001"), D(50000), D(0), "BTC", 500))
    store.update_order("partial", "PartiallyFilledCanceled")
    orders = store.executed_orders()
    assert len(orders) == 1
    assert orders[0]["link"] == "partial"
    assert orders[0]["timestamp"] == 400
    assert orders[0]["created_timestamp"] == 200
    assert orders[0]["status"] == "PartiallyFilledCanceled"


def test_timeout_after_guard_only_reads_until_order_is_known(store, monkeypatch):
    client = FakeClient()
    executor = Executor(client, store, D(5))
    monkeypatch.setattr(executor, "settle_delay", 0)
    executor.guard = lambda side, qty: (qty, 1000, client.get_instrument(), client.get_quote())
    client.timeout = True
    with pytest.raises(TradingHalt, match="неизвестно"):
        executor.submit("Buy", D(5), 1000)
    assert store.pending_orders()[0]["status"] == "Unknown"
    with pytest.raises(TradingHalt, match="неизвестно"):
        executor.submit("Buy", D(5), 2000)
    assert len(client.placed) == 1


def remote_buy(link, **changes):
    base = Fill("remote-fill", link, "Buy", D("0.0001"), D(50000), D(0), "BTC", 1001,
                exec_value=D(5), order_id="exchange-1", symbol="BTCUSDT")
    return replace(base, **changes)


@pytest.mark.parametrize("key,wrong", [
    ("orderId", "other"), ("orderLinkId", "other"), ("symbol", "ETHUSDT"),
    ("side", "Sell"), ("marketUnit", "baseCoin"), ("qty", "6"),
    ("orderStatus", "unexpected"), ("cumExecQty", "NaN"), ("cumExecValue", "-1"),
])
@pytest.mark.parametrize("missing", [False, True])
def test_order_identity_or_incomplete_snapshot_keeps_lock(store, key, wrong, missing):
    client = FakeClient()
    executor = Executor(client, store, D(5))
    link = executor.submit("Buy", D(5), 1000)
    row = client.remote[link]
    row["orderStatus"] = "Cancelled"
    if missing:
        row.pop(key)
    else:
        row[key] = wrong
    with pytest.raises(TradingHalt):
        executor.recover()
    assert store.pending_orders()[0]["exchange_id"] == "exchange-1"
    with pytest.raises(TradingHalt):
        executor.submit("Buy", D(5), 2000)
    assert client.placed == [link]
    assert not store.fill_ids(link)


def test_confirmed_exchange_id_cannot_be_replaced_or_reused(store):
    for link in ("one", "two"):
        store.reserve_order(link, "Buy", D(5), 1)
    store.update_order("one", "Accepted", "confirmed")
    store.update_order("one", "Unknown")
    with pytest.raises(ValueError, match="exchange_id"):
        store.update_order("one", "Cancelled", "other")
    with pytest.raises(ValueError, match="exchange_id"):
        store.update_order("two", "Filled", "confirmed")
    assert [(r["status"], r["exchange_id"]) for r in store.pending_orders()] == [
        ("Unknown", "confirmed"), ("Prepared", "")]


@pytest.mark.parametrize("changes", [
    {"order_link_id": "other"}, {"order_id": "foreign"}, {"order_id": None},
    {"symbol": "ETHUSDT"}, {"side": "Sell"}, {"exec_value": None},
])
def test_fill_identity_is_checked_before_booking(store, changes):
    client = FakeClient()
    executor = Executor(client, store, D(5))
    link = executor.submit("Buy", D(5), 1000)
    client.remote[link].update(orderStatus="Filled", cumExecQty=".0001", cumExecValue="5")
    client.executions[link] = [remote_buy(link, **changes)]
    with pytest.raises(TradingHalt):
        executor.recover()
    assert store.pending_orders()[0]["status"] == "AwaitingFills"
    assert store.portfolio().btc == 0


def test_late_fill_requires_matching_value_and_new_order_snapshot(store):
    client = FakeClient()
    executor = Executor(client, store, D(5))
    link = executor.submit("Buy", D(5), 1000)
    client.remote[link]["orderStatus"] = "Cancelled"
    executor.recover()
    assert not store.pending_orders()
    client.executions[link] = [remote_buy(link)]
    with pytest.raises(TradingHalt, match="после отмены"):
        executor.recover()
    client.remote[link].update(orderStatus="Filled", cumExecQty=".0001", cumExecValue="4.99")
    with pytest.raises(TradingHalt, match="исполнений"):
        executor.recover()
    assert store.pending_orders() and store.portfolio().cash == 10
    client.remote[link]["cumExecValue"] = "5"
    executor.recover()
    executor.recover()
    assert not store.pending_orders()
    assert store.portfolio().cash == D(5) and store.portfolio().btc == D(".0001")
    assert client.placed == [link]


def test_wrong_create_link_does_not_bind_order_id(store, monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(client, "place_market", lambda *args: {"orderLinkId": "foreign", "orderId": "id"})
    with pytest.raises(TradingHalt, match="другой заявке"):
        Executor(client, store, D(5)).submit("Buy", D(5), 1000)
    assert store.pending_orders()[0]["exchange_id"] == ""


@pytest.mark.parametrize("fee", ["-0.0001", "NaN", "sNaN", "Infinity", "-Infinity", "0.0001"])
def test_invalid_btc_fee_cannot_inflate_bot_holdings(store, fee):
    invalid = replace(fill(store), fee=Decimal(fee))
    before = store.portfolio()
    with pytest.raises(ValueError):
        store.apply_fill(invalid)
    assert store.portfolio() == before
    assert not store.fill_ids("buy")


@pytest.mark.parametrize("field,changed", [
    ("qty", D(".00004")), ("price", D("49999")), ("fee", D("0.0000002")),
    ("fee_coin", "USDT"), ("timestamp", 2), ("exec_value", D("2.4999999")),
])
def test_conflicting_exec_id_survives_restart(tmp_path, field, changed):
    path = tmp_path / "ledger.sqlite3"
    db = Storage(path, "demo", D(10))
    original = fill(db, qty=".00005")
    db.apply_fill(original)
    expected = db.portfolio()
    db.close()
    db = Storage(path, "demo", D(10))
    try:
        assert not db.apply_fill(original)
        with pytest.raises(ValueError, match="Дубликат"):
            db.apply_fill(replace(original, **{field: changed}))
        assert db.portfolio() == expected
        assert db.fill_ids("buy") == {original.exec_id}
    finally:
        db.close()


def test_exec_value_rounding_and_atomic_rollback(store):
    first = replace(fill(store, qty=".00005", fee="0"), exec_value=D("2.499999"))
    second = replace(first, exec_id="second", exec_value=D("2.500001"))
    with pytest.raises(ValueError, match="execValue"):
        store.apply_fill(replace(first, exec_value=D("2.49999899")))
    with pytest.raises(ValueError, match="размер исходной"):
        store.apply_fills([first, replace(second, price=D("50001"), exec_value=D("2.50005"))])
    assert not store.fill_ids("buy")
    assert store.portfolio().cash == D(10)
    assert store.apply_fill(first)
    assert store.portfolio().cash == D("7.500001")
    assert store.apply_fill(second)
    assert store.portfolio().cash == D(5)


def test_same_exec_id_conflict_within_a_snapshot_blocks_whole_order(store):
    client = FakeClient()
    executor = Executor(client, store, D(5))
    link = executor.submit("Buy", D(5), 1000)
    client.remote[link].update(orderStatus="Filled", cumExecQty=".0001", cumExecValue="5")
    first = remote_buy(link)
    client.executions[link] = [first, replace(first, fee=D("0.0000001"))]
    with pytest.raises(TradingHalt, match="exec_id"):
        executor.recover()
    assert store.pending_orders() and not store.fill_ids(link)
    client.executions[link] = [first, first]
    executor.recover()
    assert store.portfolio().btc == D(".0001")
    assert store.portfolio().trades_today == 1


def test_sell_cannot_charge_more_than_proceeds_or_owned_btc(store):
    store.apply_fill(fill(store, fee="0"))
    sale = fill(store, "sale", "Sell", fee="5.1", coin="USDT", link="sell")
    before = store.portfolio()
    with pytest.raises(ValueError, match="Комиссия"):
        store.apply_fill(sale)
    with pytest.raises(ValueError, match="вне портфеля"):
        store.apply_fill(replace(sale, fee=D(".0000001"), fee_coin="BTC"))
    assert store.portfolio() == before
    assert not store.fill_ids("sell")


def test_late_partial_fill_cannot_reset_new_utc_day(store):
    midnight = 86_400_000
    first = replace(fill(store, qty=".00002", fee="0"), timestamp=midnight - 2)
    store.apply_fill(first)
    store.apply_fill(replace(first, exec_id="second", timestamp=midnight))
    after_midnight = store.portfolio()
    assert after_midnight.day == "1970-01-02" and after_midnight.trades_today == 0
    store.apply_fill(replace(first, exec_id="late", timestamp=midnight - 1))
    state = store.portfolio()
    assert state.day == after_midnight.day
    assert state.day_start_equity == after_midnight.day_start_equity
    assert state.trades_today == 0 and state.btc == D(".00006")


@pytest.fixture
def demo_wallet():
    from babla_bot.config import Settings
    from babla_bot.execution import create_private_executor

    client = FakeClient()
    client.mode = "demo"
    client.balance["USDT"] = D(50000)
    db = Storage(":memory:", "demo", D(10))
    try:
        settings = Settings(mode="demo", api_key="dummy", api_secret="dummy")
        _, executor, _ = create_private_executor(settings, db, client=client)
        executor.reconcile()
        db.reserve_order("buy", "Buy", D("9.4781624"), 1798628746715)
        client.remote["buy"] = dict(
            orderLinkId="buy", orderId="2381464984136977664", symbol="BTCUSDT",
            side="Buy", marketUnit="quoteCoin", qty="9.4781624", orderStatus="Filled",
            cumExecQty="0.000194194395954728", cumExecValue="9.4781624")
        client.executions["buy"] = [Fill(
            "1798525361522426477", "buy", "Buy", D("0.000194194395954728"), D("48807.6"),
            D("0.000000194194395954"), "BTC", 1798628748851, D("9.4781624"),
            "2381464984136977664", "BTCUSDT")]
        client.balance = {"BTC": D("1.000194"), "USDT": D("49990.5218376")}
        executor.recover()
        yield executor
    finally:
        db.close()


def test_demo_wallet_precision_and_repeated_recovery(demo_wallet):
    db = demo_wallet.storage
    baseline = db.get_meta("wallet_baseline")
    db.halt("wallet")
    for _ in range(2):
        demo_wallet.recover()
        assert demo_wallet.reconcile() == D("0.000194")
        state = db.portfolio()
        assert state.btc == D("0.000194000201558774")
        assert state.cash == D("0.5218376") and state.cost_basis == D("9.4781624")
        assert db.fill_ids("buy") == {"1798525361522426477"}
        assert db.get_meta("wallet_baseline") == baseline
        assert db.get_meta("block_entries") == "1" and not db.get_meta("wallet_warning")
        assert not db.pending_orders() and not demo_wallet.client.placed


@pytest.mark.parametrize("coin,amount", [
    ("BTC", "1.000193"), ("BTC", "1.000193999999999999"),
    ("BTC", "1.000194000201558773"), ("USDT", "49990.52183759"),
])
def test_demo_wallet_shortfall_still_halts(demo_wallet, coin, amount):
    demo_wallet.client.balance[coin] = D(amount)
    with pytest.raises(TradingHalt, match="Кошелёк"):
        demo_wallet.reconcile()


def test_demo_wallet_requires_confirmed_step_and_flags_surplus(demo_wallet):
    demo_wallet.instrument = replace(demo_wallet.instrument, qty_step=D("0.00001"))
    with pytest.raises(TradingHalt, match="Кошелёк"):
        demo_wallet.reconcile()
    demo_wallet.client.balance["BTC"] = D("1.000194000201558774")
    assert demo_wallet.reconcile() == D("0.000194000201558774")
    demo_wallet.client.balance["BTC"] += D("0.000000000000000001")
    demo_wallet.reconcile()
    assert demo_wallet.storage.get_meta("wallet_warning")


def test_demo_sell_fee_cannot_use_unreported_fraction(demo_wallet):
    # 0.000193 * (1 + fee) fits the ledger but exceeds credited BTC.
    demo_wallet.fee_rate = D("0.005182")
    demo_wallet.guard = lambda *_: pytest.fail("uncovered sale reached guard")
    with pytest.raises(TradingHalt, match="Кошелёк"):
        demo_wallet.submit("Sell", D("0.000193"), 1798628749000)
    assert not demo_wallet.client.placed and not demo_wallet.storage.pending_orders()


def test_wallet_preserves_owner_funds_and_blocks_unexplained_surplus(store):
    client = FakeClient()
    executor = Executor(client, store, D(5))
    executor.reconcile()
    store.apply_fill(fill(store, fee="0"))
    store.update_order("buy", "Filled")
    client.balance["USDT"] -= 5
    with pytest.raises(TradingHalt, match="Кошелёк"):
        executor.reconcile()  # The owner's BTC cannot cover a missing fill.
    client.balance["BTC"] += D(".0001")
    executor.reconcile()
    client.balance["USDT"] += 1
    executor.reconcile()
    assert store.get_meta("wallet_warning")
    assert store.portfolio().cash == 5
    client.balance["USDT"] -= 1
    executor.reconcile()
    assert store.get_meta("wallet_warning") == ""


@pytest.mark.parametrize("balance", [
    {"USDT": D(10)}, {"USDT": D(10), "BTC": D("-1")},
    {"USDT": Decimal("NaN"), "BTC": D(0)}, {"USDT": D(10), "BTC": Decimal("Infinity")},
])
def test_bad_wallet_cannot_establish_baseline(store, balance):
    client = FakeClient()
    client.balance = balance
    with pytest.raises(TradingHalt, match="баланс"):
        Executor(client, store, D(5)).reconcile()
    assert store.get_meta("wallet_baseline") is None


def test_negative_owner_baseline_does_not_reduce_required_wallet(store):
    store.set_meta("wallet_baseline", '{"BTC":"-1","USDT":"0"}')
    with pytest.raises(TradingHalt, match="привязка"):
        Executor(FakeClient(), store, D(5)).reconcile()


def test_old_fill_schema_keeps_balances_and_duplicate_detection(tmp_path):
    path = tmp_path / "old.sqlite3"
    old = Storage(path, "demo", D(10))
    original = fill(old)
    old.apply_fill(original)
    expected = old.portfolio()
    with old.conn:
        old.conn.execute("ALTER TABLE fills DROP COLUMN exec_value")
    old.close()

    updated = Storage(path, "demo", D(10))
    try:
        assert not updated.apply_fill(replace(original, exec_value=D(5)))
        with pytest.raises(ValueError, match="Дубликат"):
            updated.apply_fill(replace(original, exec_value=D("4.9999999")))
        assert updated.portfolio() == expected
    finally:
        updated.close()


def test_private_factory_checks_mode_budget_guard_and_requested_exit():
    from babla_bot.config import Settings
    from babla_bot.execution import create_private_executor

    client = FakeClient()
    settings = Settings(mode="demo", api_key="fake", api_secret="secret")
    db = Storage(":memory:", "demo", D(10))
    try:
        client.mode = "live"
        with pytest.raises(ValueError, match="режиму"):
            create_private_executor(settings, db, client=client)
        client.mode = "demo"
        with pytest.raises(ValueError, match="состоянием"):
            create_private_executor(replace(settings, initial_capital=D(9), max_position_usdt=D(8)),
                                    db, client=client)
        _, executor, _ = create_private_executor(settings, db, client=client)
        with pytest.raises(TradingHalt, match="финальной"):
            executor.submit("Buy", D(6), 1000)
        executor.guard = lambda *args: None
        with pytest.raises(TradingHalt, match="минимума"):
            executor.submit("Buy", D(5), 1001)
        with pytest.raises(TradingHalt, match="лимит риска"):
            executor.submit("Buy", D("9.9"), 1002)
        with pytest.raises(TradingHalt, match="не завершена"):
            executor.submit("Buy", D(6), 1003)
        assert not client.placed
        assert not db.pending_orders()
    finally:
        db.close()


def test_partial_sale_cannot_masquerade_as_reusable_dust_after_restart(tmp_path):
    from babla_bot.execution import refresh_dust

    path = tmp_path / "paper.sqlite3"
    db = Storage(path, "paper", 10)
    db.apply_fill(fill(db))
    db.update_order("buy", "Filled")
    db.reserve_order("partial", "Sell", D(".000099"), 2)
    db.apply_fill(Fill("sale", "partial", "Sell", D(".0000989"), D(51000),
                       D(0), "USDT", 2))
    db.update_order("partial", "PartiallyFilledCanceled")
    db.close()
    db = Storage(path, "paper", 10)
    instrument = Instrument(D(5), D(".000001"), D(".1"))
    assert refresh_dust(db, db.portfolio().btc, D(50000), instrument, D(".001"))
    with pytest.raises(TradingHalt, match="одна позиция"):
        PaperExecutor(db, D(".001"), D(5), instrument).submit(
            "Buy", D(6), 3000, Quote(D(50000), D(50001), 3000))
    assert len(db.orders()) == 2
    db.close()


def test_direct_paper_buy_respects_combined_position_limit(store):
    from babla_bot.config import Settings

    seed_sale_dust(store)
    instrument = Instrument(D(5), D(".000001"), D(".1"))
    settings = Settings(max_position_usdt=D("6"))
    paper = PaperExecutor(store, D(".001"), D(5), instrument, settings)
    with pytest.raises(TradingHalt, match="лимит риска"):
        paper.submit("Buy", D(6), 3000, Quote(D(50000), D(50001), 3000))
    assert len(store.orders()) == 2
