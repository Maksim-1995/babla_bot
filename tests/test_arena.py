import asyncio
import json
import signal
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import httpx2
import pytest

from babla_bot import arena
from babla_bot.arena_ai import Provider, Reply, Stub, validate
from babla_bot.cli import main
from babla_bot.models import D, HOUR_MS, Quote


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for k in list(arena.os.environ):
        if k.startswith("ARENA_"):
            monkeypatch.delenv(k)
    with ExitStack() as stack:
        cfg = arena.Config({})
        client = arena.Recording()
        agents = [arena.Agent(stack, cfg, name, False) for name in cfg.providers]
        yield client, agents, cfg, stack


def step(lab):
    asyncio.run(arena.cycle(*lab[:3], asyncio.Event()))


def advance(client):
    c = client.rows[-1]
    client.rows.append(replace(c, timestamp=c.timestamp + HOUR_MS))


@pytest.mark.parametrize("buyer", [0, 1])
def test_isolated(lab, buyer):
    client, agents, *_ = lab
    a, b = agents[buyer], agents[1 - buyer]
    a.provider, b.provider = Stub("BUY"), Stub("HOLD")
    step(lab)
    assert a.db.portfolio().btc > 0 and b.db.portfolio().cash == 10
    assert json.loads(a.context)["market"] == json.loads(b.context)["market"]
    assert a.report()["fees_usdt"] > 0
    advance(client)
    a.provider = b.provider = Stub("SELL")
    step(lab)
    assert a.db.portfolio().btc < client.instrument.qty_step
    assert a.report()["trade_count"] == 2 and b.report()["skipped"] == 1
    assert "Нет BTC" in b.report()["last_reason"]


@pytest.mark.parametrize("raw", ['{}', 'null', '[]', '{', '{"action":3}', '{"action":"buy"}',
    '{"action":"BUY","qty":9}', '{"action":"BUY","risk":99}', '{"action":"BUY","action":"SELL"}'])
def test_contract(raw):
    with pytest.raises(ValueError):
        validate(raw)


@pytest.mark.parametrize("issue", ["timeout", "429", "down", "invalid", "usage"])
def test_failures(lab, issue):
    client, (a, b), cfg, _ = lab
    cfg.timeout = 0.02

    async def bad(context):
        if issue == "timeout":
            await asyncio.sleep(10)
        if issue == "429":
            exc = RuntimeError("private")
            exc.status_code = 429
            raise exc
        if issue == "down":
            raise ConnectionError
        if issue == "invalid":
            return Reply("bad", 10, 5)
        return Reply('{"action":"HOLD"}')

    a.provider, b.provider = bad, Stub("BUY")
    step(lab)
    assert a.db.portfolio().cash == 10 and b.db.portfolio().btc
    stats = a.report()
    assert stats["unknown_cost_calls"] == (issue != "invalid")
    assert stats["provider_errors"] == (issue in ("timeout", "429", "down"))
    if issue == "429":
        assert stats["last_reason"] == "provider:429"
    if issue == "usage":
        advance(client)
        step(lab)
        assert a.report()["requested"] == 1


@pytest.mark.parametrize("key", ["daily", "monthly"])
def test_budget_block(lab, key):
    setattr(lab[2], key, 0)
    step(lab)
    for a in lab[1]:
        assert a.report()["requested"] == 0 and a.report()["last_reason"] == key + " limit"


@pytest.mark.parametrize("capital", ["0", "11", "-1"])
def test_capital(capital):
    with pytest.raises(ValueError):
        arena.Config({"ARENA_INITIAL_BALANCE": capital})


@pytest.mark.parametrize("capital", ["1", "10"])
def test_minimum(lab, capital):
    client, agents, cfg, stack = lab
    cfg = arena.Config({"ARENA_INITIAL_BALANCE": capital, "ARENA_EXPERIMENT_ID": "min"})
    a = arena.Agent(stack, cfg, "gpt", False)
    if capital == "10":
        client.instrument = replace(client.instrument, min_notional=D(12))
    step((client, [a], cfg))
    assert "минимума" in a.report()["last_reason"] and not a.db.orders()


def test_stale_final(lab, monkeypatch):
    client = lab[0]
    q = client.get_quote()
    quotes = iter([q, replace(q, timestamp=q.timestamp - 16000)])
    monkeypatch.setattr(client, "get_quote", lambda: next(quotes))
    with pytest.raises(ValueError, match="устаревшая"):
        step(lab)
    assert all(not a.db.orders() for a in lab[1])


def test_stop_during_wait(lab, monkeypatch):
    client, (a, b), cfg, _ = lab
    step(lab)
    advance(client)
    q = client.get_quote()
    low = Quote(q.bid * D(".95"), q.ask * D(".95"), q.timestamp)
    quotes = iter([q, low, q])
    monkeypatch.setattr(client, "get_quote", lambda: next(quotes))

    async def delayed(context):
        while len(a.db.orders()) < 2:
            await asyncio.sleep(.01)
        return Reply('{"action":"BUY"}', 1, 1)

    a.provider = delayed
    cfg.timeout = 3
    step(lab)
    assert a.report()["last_reason"] == "position changed"
    assert [o["side"] for o in a.db.orders()] == ["Buy", "Sell"]


@pytest.mark.parametrize("phase", ["pending", "submitting", "Filled"])
def test_restart(lab, phase):
    client, (a, b), cfg, stack = lab
    step(lab)
    step(lab)
    assert len(a.db.orders()) == 1
    if phase == "pending":
        with b.sql:
            b.sql.execute("UPDATE decisions SET cost=NULL,reason='pending',action=NULL")
    if phase == "submitting":
        b.db.reserve_order("intent", "Buy", D(6), client.server_time())
        with b.sql:
            b.sql.execute("UPDATE decisions SET reason='submitting',link='intent'")
    stack.close()
    with ExitStack() as new:
        agents = [arena.Agent(new, cfg, name, False) for name in cfg.providers]
        step((client, agents, cfg))
        assert all(agent.report()["requested"] == 1 for agent in agents)
        assert len(agents[0].db.orders()) == 1
        assert not agents[1].db.pending_orders()
        if phase == "pending":
            assert agents[1].report()["unknown_cost_calls"] == 1
        if phase == "submitting":
            assert agents[1].report()["last_reason"] == "Cancelled"


def test_lock_and_alias(lab):
    with pytest.raises(RuntimeError):
        arena.Agent(lab[3], lab[2], "gpt", False)
    root = Path("data/arena/alias/recording")
    root.mkdir(parents=True)
    (root / "gpt").symlink_to("deepseek")
    with pytest.raises(ValueError):
        arena.Agent(lab[3], arena.Config({"ARENA_EXPERIMENT_ID": "alias"}), "gpt", False)


def test_public_only_shutdown(lab, monkeypatch):
    client = lab[0]
    old = signal.getsignal(signal.SIGTERM)

    def public(mode):
        assert mode == "paper"
        return client

    def stop():
        signal.raise_signal(signal.SIGTERM)
        return arena.Recording.get_quote(client)

    monkeypatch.setattr(arena, "BybitClient", public)
    monkeypatch.setattr(client, "get_quote", stop)
    assert main(["arena", "--public"]) == 0
    assert signal.getsignal(signal.SIGTERM) == old
    assert main(["arena", "--public", "--report"]) == 0


@pytest.mark.parametrize("name", ["openai", "deepseek"])
@pytest.mark.parametrize("status", [200, 429])
def test_sdk(name, status, monkeypatch):
    from openai import _base_client
    # Sandbox blocks event-loop wakeup from worker threads. Keep platform lookup local.
    async def platform():
        return _base_client.get_platform()
    original = _base_client.asyncify
    monkeypatch.setattr(_base_client, "asyncify", lambda f: platform if f is _base_client.get_platform else original(f))
    calls = []
    provider = Provider(name, "fixture", "https://example.invalid/v1", "test")

    def handler(request):
        calls.append(json.loads(request.content))
        return httpx2.Response(status, json=dict(id="id", model="fixture", created=1,
            object="chat.completion", choices=[dict(index=0, finish_reason="stop",
                message=dict(role="assistant", content='{"action":"BUY"}'))],
            usage=dict(prompt_tokens=7, completion_tokens=5, total_tokens=12)))

    with pytest.raises(PermissionError):
        asyncio.run(provider.complete("{}", 2, 64))
    coro = provider.complete("{}", 2, 64, mock_transport=httpx2.MockTransport(handler))
    if status == 429:
        from openai import RateLimitError
        with pytest.raises(RateLimitError):
            asyncio.run(coro)
    else:
        reply = asyncio.run(coro)
        assert (reply.content, reply.inputs, reply.outputs) == ('{"action":"BUY"}', 7, 5)
        assert reply.response_model == "fixture"
    assert len(calls) == 1
    assert calls[0]["max_tokens" if name == "deepseek" else "max_completion_tokens"] == 64


def test_snapshot_uses_only_closed_bars(lab, monkeypatch):
    client, (a, b), cfg, _ = lab
    now = client.server_time()
    monkeypatch.setattr(client, "server_time", lambda: now)
    advance(client)
    step(lab)
    assert json.loads(a.context)["market"]["hourly_ohlcv"][-1][0] == now - HOUR_MS
    assert a.report()["trade_count"] == 1


def test_bad_answer_durable(lab):
    async def invalid(context):
        return Reply('{"action":"BUY","leverage":5}', 10, 5)

    a = lab[1][0]
    a.provider = invalid
    step(lab)
    assert not a.db.orders()
    assert a.report()["last_reason"] == "invalid JSON/contract"
    assert a.report()["stub_api_known_usdt"] == D(".00002")


def test_report_totals(lab, capsys):
    step(lab)
    arena.compare(lab[1])
    payload = json.loads(capsys.readouterr().out)
    assert D(payload["total_stub_known_usdt"]) == sum(
        D(payload[k]["stub_api_known_usdt"]) for k in ("gpt", "deepseek"))
    assert payload["gpt"]["btc_hold_pnl_usdt"] == payload["deepseek"]["btc_hold_pnl_usdt"]
    assert D(payload["gpt"]["after_known_usdt"]) < D(payload["gpt"]["net_profit_usdt"]) < 0


def test_abort_on_shutdown_while_waiting(lab):
    client, agents, cfg, _ = lab
    stopped = asyncio.Event()

    async def abort(context):
        stopped.set()
        return Reply('{"action":"BUY"}', 1, 1)

    agents[1].provider = abort
    asyncio.run(arena.cycle(client, agents, cfg, stopped))
    assert all(not a.db.orders() and a.report()["last_reason"] == "stopped" for a in agents)
