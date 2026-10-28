from unittest.mock import Mock

import pytest

from babla_bot.exchange import BybitClient, ExchangeError
from babla_bot.models import D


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
    BybitClient("demo", "key", "secret")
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
    client = BybitClient("demo", "key", "secret")
    client.public.get_instruments_info.return_value = instrument_response()
    client.private.place_order.return_value = ok({"orderId": "exchange-order"})
    client.place_market(side, D(quantity), "bb-test-order", D(5))
    params = client.private.place_order.call_args.kwargs
    assert params["category"] == "spot"
    assert params["symbol"] == "BTCUSDT"
    assert params["isLeverage"] == 0
    assert params["marketUnit"] == unit
    assert params["slippageTolerance"] == "0.05"


def test_post_is_attempted_once_and_exception_is_redacted(sdk):
    client = BybitClient("demo", "key", "super-secret")
    client.public.get_instruments_info.return_value = instrument_response()
    client.private.place_order.side_effect = TimeoutError("super-secret signed headers")
    with pytest.raises(ExchangeError) as error:
        client.place_market("Buy", D(5), "bb-test", D(5))
    assert client.private.place_order.call_count == 1
    assert "super-secret" not in str(error.value)


def test_get_has_bounded_retries(sdk):
    client = BybitClient()
    client.public.get_server_time.side_effect = TimeoutError("failure")
    with pytest.raises(ExchangeError):
        client.server_time()
    assert client.public.get_server_time.call_count == 3


def test_wallet_subtracts_locked_margin_and_bonus_and_rejects_borrow(sdk):
    client = BybitClient("demo", "key", "secret")
    coin = dict(coin="USDT", walletBalance="20", locked="3", totalOrderIM="2", totalPositionIM="1", bonus="4", borrowAmount="0", spotBorrow="0")
    client.private.get_wallet_balance.return_value = ok({"list": [{"coin": [coin]}]})
    assert client.balances()["USDT"] == 10
    coin["spotBorrow"] = "1"
    with pytest.raises(ExchangeError, match="заёмные"):
        client.balances()


def test_execution_fee_currency_and_pagination(sdk):
    client = BybitClient("demo", "key", "secret")
    row = dict(execId="1", orderLinkId="bb-test", side="Buy", execQty="0.0001", execPrice="50000", execFee="0.0000001", feeCurrency="BTC", execTime="1000")
    client.private.get_executions.side_effect = [ok({"list": [row], "nextPageCursor": "next"}), ok({"list": [], "nextPageCursor": ""})]
    execution = client.fills("bb-test")[0]
    assert execution.fee_coin == "BTC"
    assert execution.fee == D("0.0000001")
    assert client.private.get_executions.call_args.kwargs["cursor"] == "next"


def test_execution_never_guesses_nonzero_fee_currency(sdk):
    client = BybitClient("demo", "key", "secret")
    row = dict(orderLinkId="bb-test", execFee="0.01", feeCurrency="")
    client.private.get_executions.return_value = ok({"list": [row]})
    with pytest.raises(ExchangeError, match="валюта"):
        client.fills("bb-test")


def test_find_order_falls_back_to_history_after_realtime_cache_loss(sdk):
    client = BybitClient("demo", "key", "secret")
    client.private.get_open_orders.return_value = ok({"list": []})
    client.private.get_order_history.return_value = ok({"list": [{"orderLinkId": "bb-test", "orderStatus": "Filled"}]})
    assert client.find_order("bb-test")["orderStatus"] == "Filled"


def test_candles_are_ascending_and_hourly_spot(sdk):
    client = BybitClient()
    client.public.get_kline.return_value = ok({"list": [["2000", "10", "12", "9", "11", "3", "33"], ["1000", "9", "11", "8", "10", "2", "20"]]})
    candles = client.get_candles()
    assert [c.timestamp for c in candles] == [1000, 2000]
    assert client.public.get_kline.call_args.kwargs["interval"] == "60"
    assert client.public.get_kline.call_args.kwargs["category"] == "spot"
