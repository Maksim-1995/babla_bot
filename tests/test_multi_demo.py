from tests.test_arena_llm import local_platform
import asyncio
import json
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace

import pytest

from babla_bot import multi_demo as multi
from babla_bot.execution import TradingHalt
from babla_bot.multi_ledger import MultiStorage
from babla_bot.models import D, Fill, Candle, Instrument, Quote, floor_step
from tests.test_llm_demo import Exchange, real_env, responder, transport


def test_parallel_process_locks_are_isolated_by_uid(tmp_path):
    script = """import sys, time
from babla_bot.storage import ProcessLock, LockBusy
try:
    with ProcessLock(sys.argv[1]):
        print('ready', flush=True)
        time.sleep(2)
except LockBusy as exc:
    print('LOCK_BUSY:' + exc.scope, flush=True)
"""
    import os
    env = {**os.environ, "PYTHONPATH": str(__import__("pathlib").Path(__file__).resolve().parents[1])}
    path = tmp_path / "wallet-same.lock"
    first = subprocess.Popen([sys.executable, "-c", script, str(path)], stdout=subprocess.PIPE,
                             text=True, env=env)
    try:
        assert first.stdout.readline().strip() == "ready"
        same = subprocess.run([sys.executable, "-c", script, str(path)], capture_output=True,
                              text=True, env=env, timeout=5)
        assert same.stdout.strip() == "LOCK_BUSY:Demo UID"
        other = subprocess.run([sys.executable, "-c", script, str(tmp_path / "wallet-other.lock")],
                               capture_output=True, text=True, env=env, timeout=5)
        assert other.stdout.strip() == "ready"
    finally:
        first.terminate()
        first.communicate(timeout=5)


class Venue(Exchange):
    now = 1800000000000
    pair_price = D("100")
    uid = 101

    def __init__(self):
        super().__init__()
        self.instrument = self.get_instrument()
        self.balance["ETH"] = D("2")
        self.answer = '{"action":"BUY","symbol":"ETHUSDT"}'
        self.calls = []

    def demo_uid(self):
        return self.uid

    @property
    def symbol(self):
        return self._demo_symbol

    def server_time(self):
        return self.now

    def fee_rate(self):
        return D(".001")

    def get_instrument(self):
        return Instrument(D("5"), D(".0001"), D(".01"), quote_step=D(".000001"))

    def get_quote(self):
        return Quote(self.pair_price, self.pair_price, self.now)

    def get_candles(self, limit, end):
        step = self.minutes * 60000
        return [Candle(end + 1 - i * step, D(100), D(101), D(99), D(100), D(1))
                for i in range(limit, 0, -1)]

    def _call(self, method, **kwargs):
        assert method == "get_tickers"
        return {"result": {"list": [{"symbol": s, "turnover24h": "90000000"}
                                    for s in ("BTCUSDT", "ETHUSDT")]}}

    def place_market(self, side, qty, link, slippage_bps):
        before = self.balance["BTC"]
        ack = super().place_market(side, qty, link, slippage_bps)
        self.remote[link]["symbol"] = self.symbol
        self.executions[link] = [replace(f, symbol=self.symbol) for f in self.executions[link]]
        if self.symbol != "BTCUSDT":
            self.balance["ETH"] += self.balance["BTC"] - before
            self.balance["BTC"] = before
        return ack


@pytest.fixture
def lab(tmp_path, monkeypatch, local_platform):
    monkeypatch.chdir(tmp_path)
    venue = Venue()
    monkeypatch.setattr(multi.time, "time", lambda: venue.now / 1000)
    env = real_env(ARENA_EXPERIMENT_ID="demo-batch", BYBIT_DEMO_API_KEY="bybit-fake",
                   BYBIT_DEMO_API_SECRET="bybit-secret", BOT_INITIAL_CAPITAL_USDT="10", MULTI_SYMBOLS="BTCUSDT,ETHUSDT",
                   MULTI_PROMPT=multi.multi_context.VERSION, MULTI_REQUESTS="8", MULTI_EXPECTED_UID=str(venue.uid), ARENA_CANDLES="4",
                   ARENA_DEEPSEEK_DAILY_REQUESTS="8", ARENA_DEEPSEEK_MONTHLY_USDT="1")

    def handler(request):
        venue.calls.append(json.loads(request.content))
        return responder(venue.answer)(request)

    with ExitStack() as stack:
        def start(protect=False, **changes):
            cfg = multi.configure(dict(env, **changes), "demo-batch", protect)
            if not protect:
                cfg.providers["deepseek"] = replace(cfg.providers["deepseek"], transport=transport(handler))
            return multi.MultiAgent(stack, cfg, client=venue)
        yield venue, start, stack


def tick(agent):
    agent.reconcile()
    asyncio.run(agent.batch_cycle(asyncio.Event(), SimpleNamespace(touch=lambda: None)))


def test_batch_restart_and_sell(lab):
    venue, start, stack = lab
    agent = start()
    tick(agent)
    tick(agent)
    assert len(venue.calls) == 1
    doc = json.loads(venue.calls[0]["messages"][1]["content"])
    assert [row["symbol"] for row in doc["markets"]] == ["BTCUSDT", "ETHUSDT"]
    assert agent.db.assets()["ETHUSDT"][0] > 0, list(map(dict, agent.sql.execute("SELECT reason FROM decisions")))
    assert venue.balance["BTC"] == 1 and agent.db.portfolio().cash < 10
    stack.close()
    venue.now += 900000
    venue.answer = '{"action":"SELL","symbol":"ETHUSDT"}'
    agent = start()
    tick(agent)
    assert [o["side"] for o in agent.db.orders()] == ["Buy", "Sell"]
    assert venue.balance["ETH"] == 2 + agent.db.assets()["ETHUSDT"][0]
    assert multi.result("demo-batch")[2]["trades"] == {"ETHUSDT": 2}


@pytest.mark.parametrize("minutes", [5, 15, 30, 60])
def test_closed_window(lab, minutes):
    venue, _, _ = lab
    venue.minutes = minutes
    assert len(multi.history(venue, venue.now, 4, minutes)) == 4
    old = venue.get_candles
    venue.get_candles = lambda limit, end: old(limit, end + minutes * 60000)
    with pytest.raises(TradingHalt):
        multi.history(venue, venue.now, 4, minutes)


@pytest.mark.parametrize("bad", [
    '{"action":"BUY","symbol":"DOGEUSDT"}',
    '{"action":"BUY","symbol":"ETHUSDT","qty":100}',
    '{"action":"SELL","symbol":"ETHUSDT"}',
    '{"action":"HOLD","symbol":"ETHUSDT"}',
    '{"action":"BUY","symbol":null}',
    '{"action":"BUY","symbol":"BTCUSDT","symbol":"ETHUSDT"}',
    '{"action":"buy","symbol":"BTCUSDT"}',
    '{"action":"BUY","symbol":"ethusdt"}',
    '{"action":"HOLD","symbol":null} {}',
    '{"action":"BUY","symbol":["ETHUSDT"]}',
])
def test_denied_contract(lab, bad):
    venue, start, _ = lab
    venue.answer = bad
    agent = start()
    tick(agent)
    assert not venue.placed and len(venue.calls) == 1
    assert agent.sql.execute("SELECT action FROM decisions").fetchone()[0] is None


def test_stop_after_request_limit(lab):
    venue, start, _ = lab
    agent = start(MULTI_REQUESTS="1", MULTI_ORDERS="2", MULTI_ENTRIES="1")
    tick(agent)
    venue.pair_price = D("90")
    venue.now += 30000
    tick(agent)
    assert [r["side"] for r in agent.db.orders()] == ["Buy", "Sell"], (agent.db.assets(), agent.db.get_meta("stop_rejection"), agent.db.portfolio(), venue.get_quote())
    assert len(venue.calls) == 1
    assert agent.db.portfolio().realized_pnl < 0


def test_restart_pending_wrong_pair_and_no_repost(lab):
    venue, start, stack = lab
    venue.timeout = True
    agent = start()
    agent.executor.settle_attempts = 1
    with pytest.raises(TradingHalt):
        tick(agent)
    order, = agent.db.pending_orders()
    assert order["symbol"] == "ETHUSDT"
    stack.close()
    venue.timeout = False
    agent = start()
    with pytest.raises(TradingHalt):
        tick(agent)
    link = order["link"]
    venue._demo_symbol = order["symbol"]
    venue.place_market("Buy", D(order["qty"]), link, 10)
    venue.remote[link]["symbol"] = "BTCUSDT"
    with pytest.raises(TradingHalt):
        agent.reconcile()
    venue.remote[link]["symbol"] = "ETHUSDT"
    fills = venue.executions[link]
    venue.executions[link] = [replace(fills[0], symbol="BTCUSDT")]
    with pytest.raises(TradingHalt):
        agent.reconcile()
    venue.executions[link] = fills
    agent.reconcile()
    agent.reconcile()
    assert len(venue.placed) == 2  # one submission and one simulated late exchange record
    assert agent.db.assets()["ETHUSDT"][0] == fills[0].qty
    assert len(venue.calls) == 1


def test_profile_uid_and_list(lab):
    venue, start, stack = lab
    first = start()
    tick(first)
    stack.close()
    with pytest.raises(ValueError):
        start(MULTI_SYMBOLS="ETHUSDT")
    stack.close()
    venue.uid += 1
    with pytest.raises(ValueError):
        start()
    assert len(venue.placed) == 1


def test_precision_and_foreign_balance(lab):
    venue, start, _ = lab
    agent = start()
    tick(agent)
    venue.balance["ETH"] -= D(".00000000001")
    with pytest.raises(TradingHalt):
        tick(agent)
    venue.balance["ETH"] += D(".00000000001")
    venue.balance["BTC"] += D(".01")
    with pytest.raises(TradingHalt):
        tick(agent)


def test_one_active_and_shared_capital(lab):
    venue, start, _ = lab
    agent = start()
    tick(agent)
    venue.answer = '{"action":"BUY","symbol":"BTCUSDT"}'
    for _ in range(30):
        venue.now += 30000
        tick(agent)
    assert len(venue.calls) == 2
    assert len(venue.placed) == 1
    assert agent.db.assets()["BTCUSDT"][0] == 0


def test_protect_only_restart(lab):
    venue, start, stack = lab
    tick(start())
    stack.close()
    venue.pair_price = D("90")
    tick(start(protect=True))
    assert len(venue.calls) == 1
    assert len(venue.placed) == 2


@pytest.mark.parametrize("symbols", ["", "BTCUSDT,BTCUSDT", "BTCUSD", "ETH/USDT", "BTCUSDT, ethusdt",
                                     ",".join("TEST" + str(i) + "USDT" for i in range(11))])
def test_invalid_profile(symbols):
    with pytest.raises(ValueError):
        multi.options(dict(MULTI_SYMBOLS=symbols, MULTI_REQUESTS=8))


def test_switch_after_fee_and_dust(lab):
    venue, start, _ = lab
    place = venue.place_market

    def charge(side, qty, link, slippage_bps):
        reply = place(side, qty, link, slippage_bps)
        fill, = venue.executions[link]
        coin = venue.symbol[:-4] if side == "Buy" else "USDT"
        fee = (fill.qty if side == "Buy" else fill.exec_value) * D(".001")
        venue.executions[link] = [replace(fill, fee=fee, fee_coin=coin)]
        venue.balance[coin] -= fee
        return reply

    venue.place_market = charge
    agent = start()
    for action, symbol in [("BUY", "ETHUSDT"), ("SELL", "ETHUSDT"), ("BUY", "BTCUSDT")]:
        venue.answer = json.dumps(dict(action=action, symbol=symbol))
        tick(agent)
        for _ in range(29):
            venue.now += 30000
            tick(agent)
        venue.now += 30000
    positions = agent.db.assets()
    assert [o["symbol"] for o in agent.db.orders()] == ["ETHUSDT", "ETHUSDT", "BTCUSDT"]
    assert positions["ETHUSDT"][0] > 0 and positions["BTCUSDT"][0] > 0
    assert venue.balance["ETH"] - 2 == positions["ETHUSDT"][0]
    assert venue.balance["BTC"] - 1 == positions["BTCUSDT"][0]
    state = agent.db.portfolio()
    assert state.cash + sum(cost for qty, cost in positions.values()) == 10 + state.realized_pnl
    assert set(multi.result("demo-batch")[2]["fees"]) == {"BTC", "ETH", "USDT"}


@pytest.mark.parametrize("fee_currency", ["ETH", "USDT"])
def test_sell_cannot_consume_owner_assets(lab, fee_currency):
    venue, start, _ = lab
    agent = start()
    tick(agent)
    fill, = next(iter(venue.executions.values()))
    with pytest.raises(ValueError):
        agent.db._checked_fill(replace(fill, fee=D(".0001"), fee_coin="BTC"))
    assert agent.db._checked_fill(replace(fill, fee=D(".0001"), fee_coin=fee_currency)) == fill.exec_value
    with pytest.raises(ValueError):
        agent.db._checked_fill(replace(fill, exec_value=fill.exec_value - D(".00000001")))
    # BUY с marketUnit=quoteCoin: execQty (база) выводится execValue/execPrice и не
    # квантуется qty_step; стоимость уже сверена в допуске, поэтому неквантованное
    # количество само по себе не отвергается (подмена количества ловится при сверке
    # cumExecQty в Executor._remote_fills).
    qty = fill.qty + D(".000001")
    assert agent.db._checked_fill(replace(fill, qty=qty, exec_value=qty*fill.price)) == qty*fill.price


def test_checked_fill_quote_coin_buy_exec_qty(tmp_path):
    # Регрессия «Неподтверждённое округление исполнения»: рыночная покупка с
    # marketUnit=quoteCoin — execQty (база) выводится execValue/execPrice и не
    # квантуется qty_step. _checked_fill должен принять такое исполнение, но
    # продолжить блокировать необъяснимые расхождения стоимости и цены.
    db = MultiStorage(":memory:", "demo", 100, symbols=("BTCUSDT",), experimental_demo=True)
    link = "bb-regression-B-1700000000000"
    db.conn.execute(
        "INSERT INTO orders(link,side,qty,timestamp,status,symbol,price_step,qty_step,quote_step)"
        " VALUES (?,?,?,?,?,?,?,?,?)",
        (link, "Buy", str(D("24.9710390")), 1700000000000, "Prepared", "BTCUSDT",
         "0.1", "0.000001", "1E-7"))
    db.conn.commit()

    price = D("47069.5")
    qty = D("0.000530514218336714")   # не кратен qty_step=0.000001 (derived = execValue/execPrice)
    exec_value = D("24.971039")     # кратен quote_step=1e-7; qty*price в рамках EXEC_VALUE_TOLERANCE
    fee = D("0.00000053")
    fill = Fill("exec-regression", link, "Buy", qty, price, fee, "BTC",
                1700000000000, exec_value=exec_value, order_id="ord-regression",
                symbol="BTCUSDT")

    assert floor_step(qty, D("0.000001")) != qty   # исполнение реально не кратно шагу базы
    value = db._checked_fill(fill)
    assert value == exec_value
    assert floor_step(price, D("0.1")) == price
    assert floor_step(exec_value, D("1E-7")) == exec_value

    # Точное совпадение произведения тоже принимается (ноль разницы — допустим).
    exact_fill = replace(fill, qty=D("0.000530"), exec_value=D("24.946835"))
    assert floor_step(exact_fill.qty, D("0.000001")) == exact_fill.qty
    assert db._checked_fill(exact_fill) == exact_fill.exec_value

    # Блокировка для необъяснимых расхождений сохраняется:
    with pytest.raises(ValueError):
        db._checked_fill(replace(fill, exec_value=exec_value + D("0.01")))
    with pytest.raises(ValueError):
        db._checked_fill(replace(fill, price=D("47069.55")))


def test_same_candle_restart_and_fee_failure(lab):
    venue, start, stack = lab
    venue.answer = '{"action":"HOLD","symbol":null}'
    tick(start())
    stack.close()
    agent = start()
    tick(agent)
    assert len(venue.calls) == 1 and not venue.placed
    venue.now += 900000
    venue.fee_rate = lambda: D(".003")
    with pytest.raises(TradingHalt):
        tick(agent)
    assert len(venue.calls) == 1


def test_restricted_turnover_maintains_frozen_markets(lab):
    venue, start, _ = lab
    agent = start(MULTI_MIN_TURNOVER="100000000")
    tick(agent)
    assert not venue.placed
    doc = json.loads(venue.calls[0]["messages"][1]["content"])
    assert len(doc["markets"]) == 2 and not any(m["eligible"] for m in doc["markets"])


def test_wrong_uid_first_start(lab):
    venue, start, _ = lab
    with pytest.raises(ValueError):
        start(MULTI_EXPECTED_UID="999")
    assert not venue.placed and not venue.calls


def test_changed_response_symbol_at_guard(lab):
    venue, start, _ = lab
    agent = start()
    guard = agent.verify_market

    def tamper(*args):
        guard(*args)
        agent.db.set_meta("decision:" + str(agent.candle), "BTCUSDT")

    agent.verify_market = tamper
    tick(agent)
    assert not venue.placed and agent.db.orders()[0]["status"] == "Cancelled"


def test_api_budget_before_dispatch(lab):
    venue, start, _ = lab
    agent = start(ARENA_DEEPSEEK_MONTHLY_USDT="0.000000001")
    tick(agent)
    assert not venue.placed and not venue.calls
    assert agent.sql.execute("SELECT reason FROM decisions").fetchone()[0] == "monthly limit"


def test_too_small_to_sell_is_ineligible(lab):
    venue, start, _ = lab
    venue.get_instrument = lambda: Instrument(D("9.50"), D(".0001"), D(".01"))
    agent = start()
    tick(agent)
    assert not venue.placed
    assert not agent.buy_limit


def test_private_preflight_only_reads(lab, monkeypatch):
    venue, _, _ = lab
    monkeypatch.setattr(multi, "create_private_executor", lambda *args: (venue, None, None))
    env = dict(BYBIT_DEMO_API_KEY="bybit-fake", BYBIT_DEMO_API_SECRET="bybit-secret",
               MULTI_SYMBOLS="BTCUSDT,ETHUSDT", MULTI_REQUESTS="8", MULTI_EXPECTED_UID=str(venue.uid))
    assert multi.inspect_market(env, "demo-batch") == 0
    assert not venue.placed and not venue.calls
    assert not multi.llm_demo.state_path("demo-batch").exists()
