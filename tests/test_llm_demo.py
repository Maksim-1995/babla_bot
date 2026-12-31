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

    def demo_uid(self):
        return 101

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


@pytest.fixture
def filled_demo_cycle(lab):
    client, start, stack = lab
    client.balance["USDT"] = D(50000)
    agent = start(test="BUY")
    agent.reconcile()
    db = agent.db
    baseline = db.get_meta("wallet_baseline")
    now = client.server_time()
    for side, qty, price, value, fee, coin, btc, usdt in [
        ("Buy", "0.000194194395954728", "48807.6", "9.4781624", "0.000000194194395954",
         "BTC", "1.000194", "49990.5218376"),
        ("Sell", "0.000193", "49091.8", "9.4747174", "0.0094747174",
         "USDT", "1.000001", "49999.98708028"),
    ]:
        buy = side == "Buy"
        size = value if buy else qty
        if not buy:
            db.halt("wallet")
            db.set_meta("exit_pending", "1")
        db.reserve_order(side, side, D(size), now)
        client.remote[side] = dict(
            orderLinkId=side, orderId=side, symbol="BTCUSDT", side=side,
            marketUnit="quoteCoin" if buy else "baseCoin", qty=size,
            orderStatus="Filled", cumExecQty=qty, cumExecValue=value)
        client.executions[side] = [Fill(side, side, side, D(qty), D(price), D(fee),
                                        coin, now, D(value), side, "BTCUSDT")]
        client.balance = {"BTC": D(btc), "USDT": D(usdt)}
        client.wallet_usdt = D(usdt)
        agent.executor.recover()
        if buy:
            assert agent.executor.reconcile() == D("0.000194")
            assert db.portfolio().cash == D("0.5218376")
        now += 1
    assert db.get_meta("wallet_baseline") == baseline
    stack.close()
    return start(protect=True)


def test_demo_sell_wallet_projection_and_dust_restart(filled_demo_cycle):
    agent = filled_demo_cycle
    db = agent.db
    state = db.portfolio()
    assert state.cash == D("9.9870802826")
    assert state.btc == D("0.000001000201558774")
    assert state.realized_pnl == D("0.035946586503921711916113166")
    assert db.get_meta("exit_pending") == "1"
    for _ in range(2):
        tick(agent)
        assert db.get_meta("exit_pending") == "0"
        assert db.get_meta("block_entries") == "1"
        assert db.get_meta("dust_warning") and not db.get_meta("wallet_warning")
        assert not db.pending_orders() and not agent.client.placed
        assert len(db.orders()) == 2 and db.portfolio().btc == state.btc
        assert db.portfolio().cash == state.cash
        assert agent.executor.covered_cash == D("9.98708028")


@pytest.mark.parametrize("coin,amount", [
    ("USDT", "49999.98708027"), ("USDT", "49999.987080279999"),
    ("USDT", "49999.9870802825"), ("BTC", "1"),
])
def test_demo_sell_shortfall_keeps_exit_pending(filled_demo_cycle, coin, amount):
    agent = filled_demo_cycle
    agent.client.balance[coin] = D(amount)
    agent.client.wallet_usdt = agent.client.balance["USDT"]
    with pytest.raises(demo.TradingHalt, match="Кошелёк"):
        tick(agent)
    assert agent.db.get_meta("exit_pending") == "1"
    assert not agent.client.placed


def test_demo_sell_locked_usdt_cannot_look_like_projection(filled_demo_cycle):
    agent = filled_demo_cycle
    agent.client.wallet_usdt = D("49999.9870802826")
    with pytest.raises(demo.TradingHalt, match="Кошелёк"):
        tick(agent)
    assert agent.db.get_meta("exit_pending") == "1"


@pytest.mark.parametrize("change", ["live", "quote_step", "baseline", "active"])
def test_demo_sell_projection_requires_verified_conditions(filled_demo_cycle, change):
    agent = filled_demo_cycle
    if change == "live":
        agent.executor.settings = replace(agent.executor.settings, mode="live")
    elif change == "quote_step":
        agent.executor.instrument = replace(agent.executor.instrument, quote_step=D("0.000001"))
    elif change == "baseline":
        agent.db.set_meta("wallet_baseline", '{"BTC":"1","USDT":"49990.0000000001"}')
    else:
        agent.client.remote["Sell"]["orderStatus"] = "New"
    with pytest.raises(demo.TradingHalt):
        tick(agent)
    assert agent.db.get_meta("exit_pending") == "1"
    assert not agent.client.placed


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


def gpt_env(**options):
    from pathlib import Path
    example = Path(__file__).resolve().parents[1] / "docs/llm_demo_gpt.env.example"
    env = demo.dotenv_values(example, interpolate=False)
    env.update(BYBIT_DEMO_API_KEY="gpt-demo-key", BYBIT_DEMO_API_SECRET="gpt-demo-secret",
               MOZG_API_KEY="mozg-fake", ARENA_PROVIDER_MODE="real",
               ARENA_CONFIRM_PAID_LLM=demo.arena.PAID_CONFIRMATION)
    env.update(options)
    return env


@pytest.mark.parametrize("overrides", [
    {"MOZG_BASE_URL": "https://example.org/v1"}, {"ARENA_GPT_DAILY_REQUESTS": "0"},
    {"ARENA_GPT_PROVIDER": "openai"}, {"MOZG_MODEL": "openai/gpt-6-sol"},
    {"MOZG_API_KEY": "gpt-demo-key"}, {"ARENA_GPT_REASONING_EFFORT": "high"},
    {"ARENA_CONFIRM_PAID_LLM": ""}, {"LLM_DEMO_AGENT": "unknown"},
    {"ARENA_EXPERIMENT_ID": "demo-other"}, {"BOT_INITIAL_CAPITAL_USDT": "11"},
])
def test_gpt_profile_restrictions(overrides):
    with pytest.raises(ValueError):
        demo.configure(gpt_env(**overrides), "demo-gpt-001")


@pytest.mark.parametrize("options,expected", [
    ({}, "Filled"),
    ({"model": "wrong"}, "unapproved response model"),
    ({"mozg": None}, "unknown credits"),
])
def test_parallel_demo(lab, monkeypatch, capsys, options, expected):
    from tests.test_arena_mozg import responder as mozg_reply
    client, start, stack = lab
    deepseek = start()
    second = Exchange()
    monkeypatch.setattr(second, "demo_uid", lambda: 202)
    cfg = demo.configure(gpt_env(), "demo-gpt-001")
    assert set(cfg.providers) == {"gpt"}
    requests = []
    handler = mozg_reply('{"action":"BUY"}', requests=requests, **options)
    cfg.providers["gpt"] = replace(cfg.providers["gpt"], transport=transport(handler))
    gpt = demo.DemoAgent(stack, cfg, client=second)
    tick(deepseek)
    tick(gpt)
    row = gpt.sql.execute("SELECT * FROM decisions").fetchone()
    ds = deepseek.sql.execute("SELECT * FROM decisions").fetchone()
    assert ds["cost"] and ds["credits_spent"] is None
    assert row["context"] == ds["context"] and row["messages_sha256"] == ds["messages_sha256"]
    assert row["reason"] == expected
    assert requests[0]["model"] == "openai/gpt-6-luna"
    assert row["cost"] is None and len(client.placed) == 1
    assert len(second.placed) == int(expected == "Filled")
    assert gpt.root != deepseek.root and gpt.profile_id != deepseek.profile_id
    from contextlib import closing
    with closing(demo.arena_budget.Budget().db) as journal:
        assert {tuple(r) for r in journal.execute("SELECT agent,unit FROM calls")} == {
            ("deepseek", "USDT"), ("gpt", "credits")}
    stack.close()
    capsys.readouterr()
    assert main(["llm-demo", "--experiment", "demo-gpt-001", "--report"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["known_cost_usdt"] is None
    assert report["unknown_cost_calls"] == 0
    assert report["unknown_credits_calls"] == int(expected == "unknown credits")
    if expected == "Filled":
        assert D(report["known_credits_spent"]) == 7


def test_wallet_and_experiment_locks(lab, monkeypatch):
    client, start, stack = lab
    start()
    cfg = demo.configure(gpt_env(), "demo-gpt-001")
    other = Exchange()
    with ExitStack() as denied, pytest.raises(RuntimeError):
        demo.DemoAgent(denied, cfg, client=other)
    monkeypatch.setattr(other, "demo_uid", lambda: 202)
    with ExitStack() as denied, pytest.raises(RuntimeError):
        demo.DemoAgent(denied, demo.configure(gpt_env(ARENA_EXPERIMENT_ID="demo-one"),
                                              "demo-one"), client=other)
    stack.close()
    with ExitStack() as allowed:
        demo.DemoAgent(allowed, cfg, client=other)
    assert not client.placed and not other.placed


def test_cli_separate_demo_env(lab, monkeypatch):
    from pathlib import Path
    client, _, _ = lab
    factory = demo.create_private_executor

    def fake_factory(settings, db, **kwargs):
        assert settings.api_key == "gpt-demo-key"
        return factory(settings, db, client=client)

    monkeypatch.setattr(demo, "create_private_executor", fake_factory)
    env = gpt_env(ARENA_PROVIDER_MODE="stub")
    Path(".env.llm-demo.gpt").write_text("\n".join(f"{key}={value}" for key, value in env.items()))
    args = ["llm-demo", "--experiment", "demo-gpt-001", "--env-file", ".env.llm-demo.gpt",
            "--confirm-demo", "--test-side", "BUY"]
    with demo.ProcessLock("data/llm-demo/session.lock"):
        assert main(args) == 2
    assert not client.placed
    assert main(args) == 0
    assert len(client.placed) == 1
    profile = json.loads(demo.state_path("demo-gpt-001").with_name("profile.json").read_text())
    assert set(profile["agents"]) == {"gpt"}
