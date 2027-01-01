from unittest.mock import Mock

import pytest

from babla_bot.exchange import BybitClient, ExchangeError, _PRIVATE_FACTORY
from babla_bot.config import Settings
from babla_bot.storage import Storage
from babla_bot.execution import create_private_executor
from babla_bot.models import D


def demo_client(secret="secret"):
    settings = Settings(mode="demo", api_key="key", api_secret=secret)
    storage = Storage(":memory:", "demo", D(10))
    try:
        client, _, _ = create_private_executor(settings, storage, instrument=Mock())
        return client
    finally:
        storage.close()


def ok(result, **extra):
    return dict(retCode=0, result=result, **extra)


@pytest.fixture
def sdk(monkeypatch):
    constructor = Mock()
    constructor.side_effect = [Mock(), Mock()]
    monkeypatch.setattr("pybit.unified_trading.HTTP", constructor)
    monkeypatch.setattr("babla_bot.exchange.time.sleep", lambda _: None)
    return constructor


def test_paper_never_constructs_authenticated_client_and_rejects_private_calls(sdk):
    client = BybitClient("paper", "ignored-key", "ignored-secret")
    assert sdk.call_count == 1
    assert "api_key" not in sdk.call_args.kwargs
    with pytest.raises(ExchangeError, match="paper"):
        client.balances()


def test_demo_uses_distinct_endpoint_not_testnet(sdk):
    demo_client()
    assert sdk.call_args.kwargs["demo"] is True
    assert sdk.call_args.kwargs["testnet"] is False
    assert sdk.call_args.kwargs["max_retries"] == 1
    assert sdk.call_args.kwargs["log_requests"] is False


def instrument_response():
    return ok({"list": [{"symbol": "BTCUSDT", "status": "Trading",
                         "lotSizeFilter": {"minOrderAmt": "5", "basePrecision": "0.000001",
                                           "quotePrecision": "0.0000001", "maxMarketOrderQty": "41.5",
                                           "minOrderQty": "999"},
                         "priceFilter": {"tickSize": "0.1"}}]})


def test_spot_instrument_uses_current_filters_not_deprecated_qty(sdk):
    client = BybitClient()
    client.public.get_instruments_info.return_value = instrument_response()
    instrument = client.get_instrument()
    assert instrument.min_notional == 5
    assert instrument.qty_step == D("0.000001")
    assert instrument.max_qty == D("41.5")
    assert instrument.min_qty == 0


@pytest.mark.parametrize("side,unit,quantity", [("Buy", "quoteCoin", "5.1234567"), ("Sell", "baseCoin", "0.000123")])
def test_market_orders_are_spot_cash_only_with_explicit_units(sdk, side, unit, quantity):
    client = demo_client()
    client.public.get_instruments_info.return_value = instrument_response()
    client.private.place_order.return_value = ok({"orderId": "exchange-order"})
    instrument = client.get_instrument()
    client.place_market(side, D(quantity), "bb-test-order", D(5), instrument=instrument, before_post=Mock(), _factory=_PRIVATE_FACTORY)
    params = client.private.place_order.call_args.kwargs
    assert params["category"] == "spot"
    assert params["symbol"] == "BTCUSDT"
    assert params["isLeverage"] == 0
    assert params["marketUnit"] == unit
    assert params["slippageTolerance"] == "0.05"


def test_post_is_attempted_once_and_exception_is_redacted(sdk):
    client = demo_client("super-secret")
    client.public.get_instruments_info.return_value = instrument_response()
    instrument = client.get_instrument()
    client.private.place_order.side_effect = TimeoutError("super-secret signed headers")
    with pytest.raises(ExchangeError) as error:
        client.place_market("Buy", D(5), "bb-test", D(5), instrument=instrument, before_post=Mock(), _factory=_PRIVATE_FACTORY)
    assert client.private.place_order.call_count == 1
    assert "super-secret" not in str(error.value)


def test_get_has_bounded_retries(sdk):
    client = BybitClient()
    client.public.get_server_time.side_effect = TimeoutError("failure")
    with pytest.raises(ExchangeError):
        client.server_time()
    assert client.public.get_server_time.call_count == 3


def test_wallet_subtracts_locked_margin_and_bonus_and_rejects_borrow(sdk):
    client = demo_client()
    coin = dict(coin="USDT", walletBalance="20", locked="3", totalOrderIM="2", totalPositionIM="1", bonus="4", borrowAmount="0", spotBorrow="0", accruedInterest="0")
    client.private.get_wallet_balance.return_value = ok({"list": [{"coin": [coin]}]})
    assert client.balances()["USDT"] == 10
    assert client.wallet_usdt == 20
    coin["spotBorrow"] = "1"
    with pytest.raises(ExchangeError, match="заёмные"):
        client.balances()


def test_demo_all_empty_coin_row_is_zero(sdk):
    client = demo_client()
    empty = dict(coin="BTC", walletBalance="", locked="", borrowAmount="",
                 spotBorrow="0", accruedInterest="", totalOrderIM="",
                 totalPositionIM="", bonus="", equity="", usdValue="",
                 availableToWithdraw="", availableToBorrow="")
    funded = dict(coin="USDT", walletBalance="20", locked="0", borrowAmount="0",
                  spotBorrow="0", accruedInterest="0", totalOrderIM="0",
                  totalPositionIM="0", bonus="0", availableToWithdraw="",
                  availableToBorrow="")
    client.private.get_wallet_balance.return_value = ok({"list": [{"coin": [empty, funded]}]})
    assert client.balances() == {"BTC": D(0), "USDT": D(20)}


@pytest.mark.parametrize("field,value", [
    ("walletBalance", ""), ("walletBalance", None), ("walletBalance", "bogus"),
    ("walletBalance", "NaN"), ("walletBalance", "Infinity"),
    ("locked", ""), ("locked", None), ("locked", "NaN"),
    ("borrowAmount", ""), ("borrowAmount", "Infinity"),
    ("spotBorrow", ""), ("accruedInterest", ""),
    ("totalOrderIM", ""), ("totalPositionIM", ""),
])
def test_active_coin_requires_complete_finite_accounting(sdk, field, value):
    client = demo_client()
    coin = dict(coin="USDT", walletBalance="10", locked="0", borrowAmount="0",
                spotBorrow="0", accruedInterest="0", totalOrderIM="0",
                totalPositionIM="0", bonus="0")
    coin[field] = value
    client.private.get_wallet_balance.return_value = ok({"list": [{"coin": [coin]}]})
    with pytest.raises(ExchangeError, match=f"поле={field}; монета=USDT"):
        client.balances()


def test_execution_fee_currency_and_pagination(sdk):
    client = demo_client()
    row = dict(execId="1", orderLinkId="bb-test", orderId="order-1", symbol="BTCUSDT",
               side="Buy", execQty="0.0001", execPrice="50000",
               execValue="5", execFee="0.0000001", feeCurrency="BTC", execTime="1000")
    client.private.get_executions.side_effect = [ok({"list": [row], "nextPageCursor": "next"}), ok({"list": [], "nextPageCursor": ""})]
    execution = client.fills("bb-test")[0]
    assert execution.fee_coin == "BTC"
    assert execution.fee == D("0.0000001")
    assert client.private.get_executions.call_args.kwargs["cursor"] == "next"


def test_execution_never_guesses_nonzero_fee_currency(sdk):
    client = demo_client()
    row = dict(orderLinkId="bb-test", execFee="0.01", feeCurrency="")
    client.private.get_executions.return_value = ok({"list": [row]})
    with pytest.raises(ExchangeError, match="валюта"):
        client.fills("bb-test")


def test_find_order_falls_back_to_history_after_realtime_cache_loss(sdk):
    client = demo_client()
    client.private.get_open_orders.return_value = ok({"list": []})
    client.private.get_order_history.return_value = ok({"list": [{
        "orderLinkId": "bb-test", "orderId": "order-1", "symbol": "BTCUSDT",
        "side": "Buy", "orderStatus": "Filled", "qty": "5", "cumExecQty": "0.0001",
        "marketUnit": "quoteCoin", "cumExecValue": "5"}]})
    assert client.find_order("bb-test")["orderStatus"] == "Filled"


def test_candles_are_ascending_and_hourly_spot(sdk):
    client = BybitClient()
    client.public.get_kline.return_value = ok({"list": [["2000", "10", "12", "9", "11", "3", "33"], ["1000", "9", "11", "8", "10", "2", "20"]]})
    candles = client.get_candles()
    assert [c.timestamp for c in candles] == [1000, 2000]
    assert client.public.get_kline.call_args.kwargs["interval"] == "60"
    assert client.public.get_kline.call_args.kwargs["category"] == "spot"


def order_row(**changes):
    row = dict(orderLinkId="link", orderId="id", side="Buy", symbol="BTCUSDT",
               marketUnit="quoteCoin", qty="5", orderStatus="New", cumExecQty="0", cumExecValue="0")
    return {**row, **changes}


@pytest.mark.parametrize("change", [
    {"orderId": "other"}, {"orderLinkId": "foreign"}, {"symbol": "ETHUSDT"},
    {"qty": "6"}, {"marketUnit": "baseCoin"}, {"orderStatus": "Cancelled"},
    {"orderStatus": "Filled", "cumExecQty": ".0001", "cumExecValue": "5"},
])
def test_inconsistent_realtime_and_history_require_consistent_reread(sdk, change):
    client = demo_client()
    client.private.get_open_orders.return_value = ok({"list": [order_row()]})
    client.private.get_order_history.return_value = ok({"list": [order_row(**change)]})
    with pytest.raises(ExchangeError):
        client.find_order("link")
    cancelled = order_row(orderStatus="Cancelled")
    client.private.get_open_orders.return_value = ok({"list": [cancelled]})
    client.private.get_order_history.return_value = ok({"list": [cancelled]})
    assert client.find_order("link") == cancelled


@pytest.mark.parametrize("result", [{}, {"list": None}, {"list": [None]}, {"list": [{}]}])
def test_incomplete_realtime_response_is_not_an_empty_list(sdk, result):
    client = demo_client()
    client.private.get_open_orders.return_value = ok(result)
    client.private.get_order_history.return_value = ok({"list": [order_row()]})
    with pytest.raises(ExchangeError):
        client.find_order("link")


@pytest.mark.parametrize("invalid", [
    {"execFee": "-0.0001"}, {"execFee": "NaN"}, {"execFee": "Infinity"}, {"execFee": ""},
    {"feeCurrency": "ETH"}, {"feeCurrency": ""}, {"execFee": "0.0001"},
    {"execValue": "4.9999989"}, {"execValue": "NaN"}, {"execValue": "0"}, {"execValue": ""},
    {"orderId": ""}, {"symbol": "ETHUSDT"}, {"execId": None}, {"orderLinkId": "foreign"},
])
def test_malformed_exchange_fill_is_rejected(sdk, invalid):
    client = demo_client()
    row = dict(execId="e", orderLinkId="link", orderId="id", symbol="BTCUSDT", side="Buy",
               execQty=".0001", execPrice="50000", execValue="5", execFee=".0000001",
               feeCurrency="BTC", execTime="1000")
    client.private.get_executions.return_value = ok({"list": [{**row, **invalid}]})
    with pytest.raises(ExchangeError):
        client.fills("link")


@pytest.mark.parametrize("coins", [
    [], [{"coin": "BTC", "walletBalance": "-1"}],
    [{"coin": "USDT", "walletBalance": "10", "locked": "-2"}],
    [{"coin": "BTC", "walletBalance": "1", "bonus": "NaN"}],
    [{"coin": "USDT", "walletBalance": "1", "locked": "2"}],
    [{"coin": "BTC", "walletBalance": "1"}] * 2,
])
def test_wallet_rejects_missing_duplicate_or_negative_amounts(sdk, coins):
    client = demo_client()
    client.private.get_wallet_balance.return_value = ok({"list": [{"coin": coins}]})
    with pytest.raises(ExchangeError):
        client.balances()


def test_direct_market_call_on_factory_client_cannot_skip_risk(sdk):
    client = demo_client()
    with pytest.raises(PermissionError):
        client.place_market("Buy", D(6), "unapproved", D(5), before_post=Mock())
    client.private.place_order.assert_not_called()


@pytest.mark.parametrize("uid", [None, 0, True, -1, "123", 123])
def test_demo_uid_validation(sdk, uid):
    client = demo_client()
    request = client.private.get_api_key_information
    request.return_value = ok({"userID": uid})
    if type(uid) is int and uid > 0:
        assert client.demo_uid() == uid
    else:
        with pytest.raises(ExchangeError):
            client.demo_uid()
    request.assert_called_once_with()
