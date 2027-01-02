import pytest

from babla_bot.execution import TradingHalt
from babla_bot.models import D, Fill, Instrument, floor_step
from tests.test_arena_llm import local_platform
from tests.test_flex import EXPERIMENTAL_ENV
from tests.test_multi_demo import lab


@pytest.mark.parametrize("baseline,qty,price,fee,value,wallet", [
    ("1.000001", "0.000530514218336714", "47069.5", "0.000000530514218336", "24.971039", "1.00053098"),
    ("1", "0.000530529998447604", "47024.1", "0.000000530529998447", "24.9476957", "1.00052999"),
])
def test_demo_fractional_btc_wallet(lab, baseline, qty, price, fee, value, wallet):
    venue, start, _ = lab
    agent = start(**EXPERIMENTAL_ENV)
    db = agent.db
    executor = agent.executor
    executor.instruments["BTCUSDT"] = Instrument(D(5), D("0.000001"), D("0.1"), quote_step=D("1E-7"))
    executor.select("BTCUSDT")
    venue.balance["BTC"] = D(baseline)
    venue.balance["USDT"] = D("50000")
    executor.reconcile()
    db.reserve_order("buy", "Buy", D(value), venue.now)
    db.update_order("buy", "Filled", "order")
    db.apply_fill(Fill("exec", "buy", "Buy", D(qty), D(price), D(fee), "BTC", venue.now,
                       exec_value=D(value), order_id="order", symbol="BTCUSDT"))
    db.halt("Расхождение кошелька Demo BTC")
    venue.balance["USDT"] -= D(value)
    venue.wallet_btc = venue.balance["BTC"] = D(wallet)
    assert executor.reconcile() == D(wallet) - D(baseline)
    assert db.assets()["BTCUSDT"][0] == D(qty) - D(fee)
    assert db.get_meta("block_entries") == "1"

    exact = D(baseline) + D(qty) - D(fee)
    venue.pair_price = D(price)
    executor.guard = lambda *_: pytest.fail("SELL reached the submission guard")
    venue.wallet_btc = exact
    with pytest.raises(TradingHalt, match="Demo BTC"):
        executor.reconcile()
    for amount in (D(wallet) - D("1E-8"), D(wallet) + D("1E-8"), floor_step(exact, D("1E-6"))):
        venue.wallet_btc = venue.balance["BTC"] = amount
        with pytest.raises(TradingHalt, match="Demo BTC"):
            executor.submit("Sell", D("0.000529"), venue.now + 1)
    assert len(db.orders()) == 1
    assert not venue.placed and not venue.calls
