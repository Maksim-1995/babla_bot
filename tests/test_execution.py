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
        self.remote[link] = dict(orderLinkId=link, side=side, orderStatus="New", cumExecQty="0", orderId="exchange-1")
        return {"orderId": "exchange-1"}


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
    client.timeout = True
    with pytest.raises(TradingHalt, match="неизвестно") as error:
        Executor(client, store, D(5)).submit("Buy", D(5), 1000)
    assert "DO-NOT-LOG" not in str(error.value)
    store.close()
    restarted = Storage(path, "demo", D(10))
    with pytest.raises(TradingHalt, match="неизвестно"):
        Executor(client, restarted, D(5)).submit("Buy", D(5), 2000)
    assert len(client.placed) == 1
    restarted.close()


def test_recover_partial_fill_then_cancel_preserves_bot_holdings(store):
    client = FakeClient()
    executor = Executor(client, store, D(5))
    link = executor.submit("Buy", D(5), 1000)
    client.remote[link].update(orderStatus="PartiallyFilled", cumExecQty="0.00005")
    client.executions[link] = [Fill("p1", link, "Buy", D("0.00005"), D(50000), D("0.00000005"), "BTC", 1001)]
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
    client.remote[link].update(orderStatus="Filled", cumExecQty="0.0001")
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


def test_dust_below_minimum_notional_can_join_next_position(store):
    store.apply_fill(fill(store, qty="0.00001", fee="0", coin="BTC"))
    store.update_order("buy", "Filled")
    client = FakeClient()
    Executor(client, store, D(5)).submit("Buy", D(5), 1000)
    assert len(client.placed) == 1


def test_paper_dust_can_join_next_position_with_instrument(store):
    store.apply_fill(fill(store, qty="0.00001", fee="0", coin="BTC"))
    store.update_order("buy", "Filled")
    instrument = Instrument(D(5), D("0.000001"), D("0.1"))
    PaperExecutor(store, D("0.001"), D(5), instrument=instrument).submit(
        "Buy", D(5), 1000, Quote(D(50000), D(50001), 1000))
    assert store.portfolio().btc > D("0.00001")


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
