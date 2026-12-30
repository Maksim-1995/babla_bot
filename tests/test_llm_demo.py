import asyncio
import json
from contextlib import ExitStack
from dataclasses import replace

import pytest

from babla_bot import llm_demo as demo
from babla_bot.cli import main
from babla_bot.models import D, Fill, floor_step
from tests.test_arena import advance
from tests.test_arena_llm import local_platform, real_env, responder, transport
from tests.test_execution import FakeClient


class Exchange(demo.arena.Recording, FakeClient):
    mode = "demo"
    status = "Filled"

    def __init__(self):
        demo.arena.Recording.__init__(self)
        FakeClient.__init__(self)

    def place_market(self, side, qty, link, slippage_bps):
        self.placed.append(link)
        if self.timeout:
            raise TimeoutError
        buy = side == "Buy"
        price = self.get_quote().bid
        base = floor_step(qty / price, self.instrument.qty_step) if buy else qty
        if self.status == "Rejected":
            base = D(0)
        if self.status == "PartiallyFilled":
            base = floor_step(base / 2, self.instrument.qty_step)
        value = base * price
        oid = "demo-" + link
        self.remote[link] = dict(orderLinkId=link, side=side, orderStatus=self.status,
                                 cumExecQty=str(base), cumExecValue=str(value), qty=str(qty),
                                 symbol="BTCUSDT", orderId=oid,
                                 marketUnit="quoteCoin" if buy else "baseCoin")
        if base:
            self.executions[link] = [Fill(link, link, side, base, price, D(0), "USDT",
                                          self.server_time(), value, oid, "BTCUSDT")]
            sign = 1 if buy else -1
            self.balance["BTC"] += sign * base
            self.balance["USDT"] -= sign * value
        return dict(orderId=oid, orderLinkId=link)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = Exchange()
    monkeypatch.setattr(demo.time, "time", lambda: client.server_time() / 1000)
    env = real_env(ARENA_EXPERIMENT_ID="demo-one", BYBIT_DEMO_API_KEY="bybit-fake",
                   BYBIT_DEMO_API_SECRET="bybit-secret")
    with ExitStack() as stack:
        def start(action="BUY", protect=False, test=None, **options):
            cfg = demo.configure(dict(env, ARENA_PROVIDER_MODE="stub") if test else env,
                                 "demo-one", test, protect)
            if not protect and not test:
                def handler(request):
                    assert request.url.host == "api.deepseek.com"
                    assert b"bybit-" not in request.content
                    assert json.loads(request.content)["thinking"]["type"] == "disabled"
                    return responder(json.dumps({"action": action}), **options)(request)
                cfg.providers["deepseek"] = replace(cfg.providers["deepseek"], transport=transport(handler))
            return demo.DemoAgent(stack, cfg, client=client)
        yield client, start, stack


def tick(agent):
    asyncio.run(demo.session(agent, asyncio.Event(), None, True))


@pytest.mark.parametrize("action,options,reason", [
    ("BUY", {}, "Filled"), ("HOLD", {}, "held"),
    ("BUY", {"model": "unexpected"}, "unapproved response model"),
    ("BUY", {"usage_value": None}, "unknown cost"),
    ("HOLD", {"usage_value": None}, "unknown cost"),
])
def test_decision(lab, action, options, reason):
    client, start, stack = lab
    agent = start(action, **options)
    tick(agent)
    row = agent.sql.execute("SELECT * FROM decisions").fetchone()
    assert row["reason"] == reason
    assert bool(agent.db.portfolio().btc) == (reason == "Filled")
    assert len(client.placed) == int(reason == "Filled")
    assert not agent.db.pending_orders()
    tick(agent)
    assert agent.sql.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 1
    stack.close()
    assert main(["llm-demo", "--experiment", "demo-one", "--report"]) == 0


@pytest.mark.parametrize("technical", [True, False])
def test_buy_restart_sell(lab, technical):
    client, start, stack = lab
    buyer = start(test="BUY" if technical else None)
    tick(buyer)
    btc = buyer.db.portfolio().btc
    assert btc > 0
    stack.close()
    advance(client)
    seller = start("SELL", test="SELL" if technical else None)
    tick(seller)
    assert [r["side"] for r in seller.db.orders()] == ["Buy", "Sell"]
    assert seller.db.portfolio().btc < btc
    assert client.balance["BTC"] == 1 + seller.db.portfolio().btc


def test_stop_without_provider(lab):
    client, start, stack = lab
    tick(start())
    stack.close()
    agent = start(protect=True)
    client.rows[-1] = replace(client.rows[-1], close=D(60000), low=D(60000))
    tick(agent)
    assert agent.db.orders()[-1]["side"] == "Sell"
    assert agent.sql.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 1


def test_rejected(lab):
    client, start, _ = lab
    client.status = "Rejected"
    agent = start()
    tick(agent)
    assert agent.db.portfolio().btc == 0
    assert agent.sql.execute("SELECT reason FROM decisions").fetchone()[0] == "Rejected"


def test_partial_recovery(lab):
    client, start, stack = lab
    client.status = "PartiallyFilled"
    agent = start()
    with pytest.raises(demo.TradingHalt):
        tick(agent)
    btc = agent.db.portfolio().btc
    assert btc > 0 and agent.db.pending_orders()
    stack.close()
    client.remote[client.placed[0]]["orderStatus"] = "PartiallyFilledCanceled"
    agent = start(protect=True)
    tick(agent)
    assert agent.db.portfolio().btc == btc and not agent.db.pending_orders()
    assert len(client.placed) == 1


def test_timeout_no_repost(lab, monkeypatch):
    client, start, stack = lab
    client.timeout = True
    agent = start()
    monkeypatch.setattr(agent.executor, "settle_attempts", 1)
    with pytest.raises(demo.TradingHalt):
        tick(agent)
    stack.close()
    agent = start()
    with pytest.raises(demo.TradingHalt):
        tick(agent)
    assert agent.db.pending_orders()[0]["status"] == "Unknown"
    assert len(client.placed) == 1


def test_stop_at_guard(lab, monkeypatch):
    client, start, _ = lab
    agent = start()
    original = agent.db.reserve_order

    def interrupt(*args):
        reserved = original(*args)
        agent.stopped.set()
        return reserved

    monkeypatch.setattr(agent.db, "reserve_order", interrupt)
    tick(agent)
    assert not client.placed and not agent.db.pending_orders()


def test_gates(lab):
    client, start, _ = lab
    assert main(["llm-demo", "--experiment", "demo-one", "--test-side", "BUY"]) == 2
    assert main(["llm-demo", "--experiment", "trial1", "--report"]) == 2
    client.mode = "live"
    with pytest.raises(ValueError):
        start()


def test_cli_technical_restart(lab, monkeypatch, capsys):
    client, _, _ = lab
    monkeypatch.setattr(demo, "dotenv_values", lambda *a, **kw: {
        "BYBIT_DEMO_API_KEY": "fake-key", "BYBIT_DEMO_API_SECRET": "fake-secret"})
    factory = demo.create_private_executor

    def fake_factory(settings, db, **kwargs):
        assert kwargs["client"] is None
        assert settings.mode == "demo"
        return factory(settings, db, client=client)

    monkeypatch.setattr(demo, "create_private_executor", fake_factory)
    cmd = ["llm-demo", "--experiment", "demo-cli", "--confirm-demo"]
    assert main(cmd + ["--test-side", "BUY"]) == 0
    assert len(client.placed) == 1
    assert main(cmd + ["--protect-only", "--once", "--resume-entries"]) == 0
    assert len(client.placed) == 1
    assert "fake-secret" not in str(capsys.readouterr())


def test_stop_after_unknown_cost(lab):
    client, start, stack = lab
    tick(start())
    stack.close()
    advance(client)
    agent = start("SELL", usage_value=None)
    tick(agent)
    assert len(client.placed) == 1
    assert agent.sql.execute("SELECT reason FROM decisions ORDER BY candle DESC").fetchone()[0] == "unknown cost"
    client.rows[-1] = replace(client.rows[-1], close=D(60000), low=D(60000))
    tick(agent)
    assert agent.db.orders()[-1]["side"] == "Sell"


def test_final_guard_observes_entry_block(lab, monkeypatch):
    client, start, _ = lab
    agent = start()
    original = agent.db.reserve_order

    def block(*args):
        reserved = original(*args)
        (agent.root / "BLOCK_ENTRIES").touch()
        return reserved

    monkeypatch.setattr(agent.db, "reserve_order", block)
    tick(agent)
    assert not client.placed and not agent.db.pending_orders()


def test_refuse_live_and_mixed_credentials():
    env = real_env(ARENA_EXPERIMENT_ID="demo-one", BYBIT_DEMO_API_KEY="demo-key",
                   BYBIT_DEMO_API_SECRET="demo-secret")
    for override in ({"BYBIT_LIVE_API_KEY": "demo-key"}, {"DEEPSEEK_API_KEY": "demo-secret"},
                     {"ARENA_DEEPSEEK_THINKING": "enabled"}, {"ARENA_CONFIRM_PAID_LLM": ""},
                     {"BOT_INITIAL_CAPITAL_USDT": "11"}, {"BYBIT_DEMO_API_SECRET": ""}):
        with pytest.raises(ValueError):
            demo.configure(dict(env, **override), "demo-one")


def test_single_provider_profile():
    env = real_env(ARENA_EXPERIMENT_ID="demo-one", BYBIT_DEMO_API_KEY="demo-key",
                   BYBIT_DEMO_API_SECRET="demo-secret")
    env = {k: v for k, v in env.items() if not k.startswith(("OPENAI_", "ARENA_GPT_"))}
    cfg = demo.configure(env, "demo-one")
    assert set(cfg.providers) == {"deepseek"} and cfg.settings.mode == "demo"
    assert cfg.settings.initial_capital == 10
    assert cfg.settings.max_position_usdt <= D("9.50")
    assert demo.state_path("demo-one").parts[:2] == ("data", "llm-demo")
    assert "demo-secret" not in repr(cfg.settings)


def test_wrong_profile_requires_protection(lab):
    client, start, stack = lab
    agent = start()
    tick(agent)
    stack.close()
    with pytest.raises(ValueError, match="protect-only"):
        start(test="SELL")
    assert len(client.placed) == 1


def test_stale_market_recheck(lab, monkeypatch):
    client, start, _ = lab
    agent = start()
    reserve = agent.db.reserve_order

    def stale(*args):
        reserved = reserve(*args)
        original = client.server_time
        monkeypatch.setattr(client, "server_time", lambda: original() + 16000)
        return reserved

    monkeypatch.setattr(agent.db, "reserve_order", stale)
    tick(agent)
    assert not client.placed and not agent.db.pending_orders()
