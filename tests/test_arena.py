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


@pytest.mark.parametrize("change", ["timeout", "count", "capital", "risk", "tokens",
                                    "daily", "monthly", "tariff", "prompt", "schema", "code"])
def test_profile_drift_retains_stop_and_history(lab, monkeypatch, change):
    client, (first, _), cfg, stack = lab
    step(lab)
    path = first.profile_path
    original = path.read_bytes()
    old = first.sql.execute("SELECT * FROM decisions").fetchone()
    assert old["messages_sha256"] == arena.digest(arena.encode(arena.arena_ai.messages(old["context"])))
    assert old["profile_sha256"] == arena.digest(original.decode())
    stack.close()
    env = {"timeout": ("TIMEOUT_SECONDS", "16"), "count": ("CANDLES", "22"),
           "capital": ("INITIAL_BALANCE", "9"), "tokens": ("MAX_OUTPUT_TOKENS", "67"),
           "daily": ("DAILY_REQUESTS", "3"), "monthly": ("STUB_MONTHLY_USDT", "8"),
           "tariff": ("STUB_INPUT_PER_M", "3")}
    if change in env:
        key, value = env[change]
        cfg = arena.Config({"ARENA_" + key: value})
    elif change == "risk":
        cfg.settings = replace(cfg.settings, stop_pct=D(".20"))
    elif change == "prompt":
        monkeypatch.setattr(arena.arena_ai, "PROMPT", "changed")
    elif change == "schema":
        monkeypatch.setattr(arena, "CONTEXT_SCHEMA_VERSION", "other")
    else:
        monkeypatch.setattr(arena, "code_revision", lambda: "new")
    advance(client)
    q = client.get_quote()
    monkeypatch.setattr(client, "get_quote", lambda: Quote(q.bid * D(".95"), q.ask * D(".95"), q.timestamp))
    with ExitStack() as other:
        agent = arena.Agent(other, cfg, "gpt", False)
        step((client, [agent], cfg))
        assert agent.profile_error and path.read_bytes() == original
        assert [o["side"] for o in agent.db.orders()] == ["Buy", "Sell"]
        assert [tuple(r) for r in agent.sql.execute("SELECT * FROM decisions")] == [tuple(old)]


def test_history_read_only_without_profile_or_new_columns(lab):
    client, (agent, _), cfg, stack = lab
    step(lab)
    with agent.sql:
        agent.sql.execute("DELETE FROM metadata WHERE key='profile_sha256'")
        for col in ("messages_sha256", "profile_sha256", "credits_spent", "request_id", "response_model"):
            agent.sql.execute(f"ALTER TABLE decisions DROP COLUMN {col}")
    path = Path(agent.sql.execute("PRAGMA database_list").fetchone()[2])
    stack.close()
    agent.profile_path.unlink()
    before = path.read_bytes()
    changed = arena.Config({"ARENA_GPT_ACTION": "HOLD", "ARENA_INITIAL_BALANCE": "3"})
    with ExitStack() as report:
        reader = arena.Agent(report, changed, "gpt", False, report=True)
        assert reader.report()["profile_sha256"] is None
        assert D(reader.report()["initial_capital_usdt"]) == 10
        assert reader.report()["trade_count"] == 1
        assert reader.sql.execute("PRAGMA table_info(decisions)").fetchall()
    assert path.read_bytes() == before and not agent.profile_path.exists()
    with ExitStack() as run:
        legacy = arena.Agent(run, changed, "gpt", False)
        assert legacy.profile_error and not legacy.profile_path.exists()
        assert legacy.db.get_meta("profile_sha256") is None
        advance(client)
        step((client, [legacy], changed))
        assert legacy.report()["requested"] == 1


def test_closed_context_and_input_cap(lab):
    client, (agent, _), cfg, stack = lab
    step(lab)
    advance(client)
    with agent.sql:
        agent.sql.execute("UPDATE decisions SET action='INJECTION_MARKER'")
    step(lab)
    row = agent.sql.execute("SELECT * FROM decisions ORDER BY candle DESC").fetchone()
    assert not row["requested"] and row["reason"] == "invalid context" and row["context"] is None
    limited = arena.Config({"ARENA_EXPERIMENT_ID": "limited", "ARENA_MAX_INPUT_TOKENS": "10"})
    small = arena.Agent(stack, limited, "gpt", False)
    step((client, [small], limited))
    assert small.report()["last_reason"] == "input limit" and small.report()["requested"] == 0


@pytest.mark.parametrize("case", ["initial", "final", "jump", "hour", "age", "filters",
                                  "position", "disable", "block", "shutdown", "tamper"])
def test_buy_needs_two_current_admissions(lab, monkeypatch, case):
    client, (gpt, _), cfg, _ = lab
    q = client.get_quote()
    wide = replace(q, ask=q.bid * D("1.01"))
    final = q
    calls = []

    async def buyer(context):
        calls.append(json.loads(context)["buy_limit_usdt"])
        if case == "hour":
            advance(client)
        if case == "age":
            monkeypatch.setattr(client, "server_time", lambda: q.timestamp + 16000)
        if case == "filters":
            client.instrument = replace(client.instrument, min_notional=D("12"))
        if case == "position":
            p = gpt.db.portfolio()
            p.cash -= D(".01")
            gpt.db.save_portfolio(p)
        if case == "block":
            (gpt.root / "BLOCK_ENTRIES").touch()
        if case == "disable":
            (gpt.root / "DISABLE_gpt").touch()
        if case == "tamper":
            gpt.profile_path.write_text("{}")
        return Reply('{"action":"BUY"}', 1, 1)

    gpt.provider = buyer
    if case == "jump":
        final = Quote(q.bid * D("1.01"), q.ask * D("1.01"), q.timestamp)
    if case == "final":
        final = wide
    if case == "hour":
        final = replace(q, timestamp=q.timestamp + HOUR_MS)
    if case == "age":
        final = replace(q, timestamp=q.timestamp + 16000)
    if case == "shutdown":
        original = arena.size_buy
        def abort_after_risk(*args, **kwargs):
            limit = original(*args, **kwargs)
            if calls:
                gpt.stopped.set()
            return limit
        monkeypatch.setattr(arena, "size_buy", abort_after_risk)
    quotes = iter([wide if case == "initial" else q, final, final])
    monkeypatch.setattr(client, "get_quote", lambda: next(quotes))
    step((client, [gpt], cfg))
    assert len(calls) == 1 and (D(calls[0]) == 0) == (case == "initial")
    assert not gpt.db.orders() and gpt.db.portfolio().btc == 0
    assert gpt.report()["last_reason"]


@pytest.mark.parametrize("first,second", [("7", "8"), ("8", "7")])
def test_exact_notional_is_capped_by_both_snapshots(lab, monkeypatch, first, second):
    client, (gpt, _), cfg, _ = lab
    sizes = iter((D(first), D(second)))
    monkeypatch.setattr(arena, "size_buy", lambda *args: next(sizes))
    step((client, [gpt], cfg))
    assert D(gpt.db.orders()[0]["qty"]) == min(D(first), D(second))
    assert gpt.db.orders()[0]["status"] == "Filled"


def test_invalid_action_cannot_turn_into_sell(lab):
    client, (gpt, _), cfg, _ = lab
    step(lab)
    advance(client)
    gpt.provider = Stub("HOLD")
    step(lab)
    for action in (None, "SHORT", "sell", "Sell", "", ["SELL"]):
        with gpt.sql:
            gpt.sql.execute("UPDATE decisions SET reason='ready' WHERE candle=?", (gpt.candle,))
        gpt.trade(action, client.get_quote(), client.server_time())
        assert len(gpt.db.orders()) == 1 and gpt.report()["last_reason"] == "invalid action"


@pytest.mark.parametrize("flag", ["ARENA_DISABLED_AGENTS", "ARENA_DISABLE_AGENT",
                                  "ARENA_BLOCK_ENTRIES"])
def test_switch_survives_restart_without_disabling_stop(lab, monkeypatch, flag):
    client, (gpt, _), cfg, stack = lab
    step(lab)
    stack.close()
    value = "yes" if flag == "ARENA_BLOCK_ENTRIES" else "gpt"
    advance(client)
    with ExitStack() as run:
        agent = arena.Agent(run, arena.Config({flag: value}), "gpt", False)
        step((client, [agent], agent.cfg))
        assert not agent.profile_error and len(agent.db.orders()) == 1
        assert agent.report()["requested"] == (2 if value == "yes" else 1)
    advance(client)
    with ExitStack() as restart:
        guarded = arena.Agent(restart, cfg, "gpt", False)
        q = client.get_quote()
        low = Quote(q.bid * D(".95"), q.ask * D(".95"), q.timestamp)
        monkeypatch.setattr(client, "get_quote", lambda: low)
        step((client, [guarded], cfg))
        assert [o["side"] for o in guarded.db.orders()] == ["Buy", "Sell"]
        if value == "yes":
            assert guarded.blocked() and json.loads(guarded.context)["buy_limit_usdt"] == "0"
        else:
            assert guarded.disabled() and guarded.report()["requested"] == 1


def test_dust_stop_is_retried_after_gap_without_a_model(lab, monkeypatch):
    client, (gpt, _), cfg, _ = lab
    step(lab)
    advance(client)
    cfg.disabled_agents.add("gpt")
    q = client.get_quote()
    with monkeypatch.context() as patch:
        patch.setattr(client, "get_quote", lambda: Quote(q.bid * D(".1"), q.ask * D(".1"), q.timestamp))
        step(lab)
    assert gpt.db.get_meta("exit_pending") == "1" and gpt.db.get_meta("stop_rejection")
    assert len(gpt.db.orders()) == 1
    step(lab)
    assert [o["side"] for o in gpt.db.orders()] == ["Buy", "Sell"]
    assert gpt.db.get_meta("exit_pending") == "0" and gpt.report()["requested"] == 1


def test_amount_enterable_but_not_sellable_at_stop(lab):
    client, (gpt, _), cfg, _ = lab
    q = client.get_quote()
    limit = arena.size_buy(gpt.db.portfolio(), q.ask, client.instrument, gpt.s, q.spread_bps)
    client.instrument = replace(client.instrument, min_notional=limit * D(".99"))
    step(lab)
    assert json.loads(gpt.context)["buy_limit_usdt"] == "0"
    assert not gpt.db.orders() and "стоп" in gpt.report()["last_reason"]


def test_fast_agent_does_not_wait_for_slow_sibling(lab):
    client, (gpt, deep), cfg, _ = lab

    async def slow(context):
        while not gpt.db.orders():
            await asyncio.sleep(.001)
        return Reply('{"action":"HOLD"}', 5, 1)

    deep.provider = slow
    cfg.timeout = 1
    step(lab)
    assert gpt.db.portfolio().btc and deep.report()["last_reason"] == "held"


@pytest.mark.parametrize("key,value", [("ARENA_BLOCK_ENTRIES", "ture"),
                                        ("ARENA_DISABLED_AGENTS", "gpt,typo")])
def test_invalid_control_rejected(key, value):
    with pytest.raises(ValueError):
        arena.Config({key: value})


def test_stop_after_risk_before_submit_and_durable_abort(lab, monkeypatch):
    client, (gpt, _), cfg, _ = lab
    submit = gpt.executor.submit

    def stop_after_sizing(*args):
        gpt.stopped.set()
        return submit(*args)

    monkeypatch.setattr(gpt.executor, "submit", stop_after_sizing)
    step((client, [gpt], cfg))
    assert not gpt.db.pending_orders() and not gpt.db.executed_orders()
    assert gpt.db.portfolio().btc == 0 and gpt.report()["last_reason"] == "stopped"
    assert all(o["status"] == "Cancelled" for o in gpt.db.orders())


def test_stop_on_final_quote_after_timeout(lab, monkeypatch):
    client, (gpt, _), cfg, _ = lab
    step(lab)
    advance(client)
    q = client.get_quote()
    low = Quote(q.bid * D(".95"), q.ask * D(".95"), q.timestamp)
    quotes = iter([q, low])
    monkeypatch.setattr(client, "get_quote", lambda: next(quotes))

    async def hang(context):
        await asyncio.sleep(10)

    gpt.provider = hang
    cfg.timeout = 0.05
    step((client, [gpt], cfg))
    assert [o["side"] for o in gpt.db.executed_orders()] == ["Buy", "Sell"]
    assert gpt.report()["last_reason"] == "provider:Timeout"


def test_replay_different_signal_cannot_modify_past_decision(lab):
    client, (gpt, _), cfg, _ = lab
    step(lab)
    before = tuple(gpt.sql.execute("SELECT * FROM decisions").fetchone())
    gpt.trade("SELL", client.get_quote(), client.server_time())
    assert len(gpt.db.orders()) == 1
    assert tuple(gpt.sql.execute("SELECT * FROM decisions").fetchone()) == before


def test_same_version_modified_file_rejects_all_decisions(lab, monkeypatch, tmp_path):
    from babla_bot import prompts

    client, (gpt, _), cfg, _ = lab
    (tmp_path / "spot-v1.txt").write_text(arena.PROMPT + " ")
    monkeypatch.setattr(prompts, "DIRECTORY", tmp_path)
    step(lab)
    assert gpt.profile_error and not gpt.db.orders() and gpt.report()["requested"] == 0


def test_protection_only_keeps_existing_orders_and_never_asks(lab, monkeypatch):
    client, (gpt, _), cfg, stack = lab
    step(lab)
    stack.close()
    cfg.protection_only = True
    advance(client)
    q = client.get_quote()
    low = Quote(q.bid * D(".90"), q.ask * D(".90"), q.timestamp)
    monkeypatch.setattr(client, "get_quote", lambda: low)
    with ExitStack() as run:
        agent = arena.Agent(run, cfg, "gpt", False)
        step((client, [agent], cfg))
        assert [o["side"] for o in agent.db.executed_orders()] == ["Buy", "Sell"]
        assert agent.report()["requested"] == 1 and agent.profile_error


def test_stop_without_models_still_checks_orders(lab, monkeypatch):
    client, (gpt, _), cfg, stack = lab
    step(lab)
    advance(client)
    gpt.db.reserve_order("unknown", "Sell", D("0.00001"), client.server_time())
    q = client.get_quote()
    low = Quote(q.bid * D(".95"), q.ask * D(".95"), q.timestamp)
    monkeypatch.setattr(client, "get_quote", lambda: low)
    step(lab)
    assert len(gpt.db.executed_orders()) == 1 and gpt.db.pending_orders()
    assert gpt.report()["requested"] == 1


def test_model_disabled_before_dispatch(lab, monkeypatch):
    client, (gpt, _), cfg, _ = lab
    reserved = gpt.reserve
    invoked = []

    async def buy(context):
        invoked.append(context)
        return Reply('{"action":"BUY"}', 1, 1)

    def toggle(market, now):
        result = reserved(market, now)
        (gpt.root / "DISABLE_gpt").touch()
        return result

    gpt.provider = buy
    monkeypatch.setattr(gpt, "reserve", toggle)
    step((client, [gpt], cfg))
    assert invoked == [] and not gpt.db.orders() and gpt.disabled()


def test_watchdog_gap_persists_block_and_still_processes_stop(lab, monkeypatch, capsys):
    client, (gpt, _), cfg, _ = lab
    step(lab)
    advance(client)
    q = client.get_quote()
    low = Quote(q.bid * D(".95"), q.ask * D(".95"), q.timestamp)

    class PublicFixture:
        get_instrument = client.get_instrument
        server_time = client.server_time
        get_candles = client.get_candles
        get_quote = staticmethod(lambda: low)

    async def offline_read(fetch):
        return fetch()

    monkeypatch.setattr(arena.asyncio, "to_thread", offline_read)
    monkeypatch.setattr(arena.time, "time", lambda: q.timestamp / 1000)
    step((PublicFixture(), [gpt], cfg))
    assert (gpt.root / "BLOCK_ENTRIES").exists() and "BUY" in capsys.readouterr().err
    assert [o["side"] for o in gpt.db.executed_orders()] == ["Buy", "Sell"]


def test_pre_dispatch_shutdown_aborts_without_provider(lab, monkeypatch):
    client, (gpt, _), cfg, _ = lab
    called = []

    async def forbidden(context):
        called.append(context)
        return Reply('{"action":"BUY"}', 1, 1)

    gpt.provider = forbidden
    reserve = gpt.reserve

    def halt(market, now):
        reserved = reserve(market, now)
        gpt.stopped.set()
        return reserved

    monkeypatch.setattr(gpt, "reserve", halt)
    step((client, [gpt], cfg))
    assert not called and not gpt.db.orders()
    assert gpt.report()["last_reason"] == "stopped"


def test_changed_profile_stays_retired_and_new_id_can_start(lab):
    client, (gpt, _), cfg, stack = lab
    step(lab)
    stack.close()
    with ExitStack() as run:
        modified = arena.Config({"ARENA_TIMEOUT_SECONDS": "9"})
        old = arena.Agent(run, modified, "gpt", False)
        assert old.profile_error and old.db.get_meta("profile_retired_utc")
    advance(client)
    with ExitStack() as run:
        retired = arena.Agent(run, cfg, "gpt", False)
        next_cfg = arena.Config({"ARENA_EXPERIMENT_ID": "corrected",
                                 "ARENA_PREVIOUS_EXPERIMENT_ID": cfg.experiment,
                                 "ARENA_CHANGE_REASON": "safety"})
        new = arena.Agent(run, next_cfg, "gpt", False)
        step((client, [retired], cfg))
        step((client, [new], next_cfg))
        assert retired.report()["requested"] == 1 and retired.profile_error == "profile retired"
        assert not new.profile_error and new.db.portfolio().btc
        record = json.loads(new.profile_path.read_text())
        assert record["previous"] == cfg.experiment and record["change"] == "safety"


def test_recheck_signal_while_executor_is_preparing(lab, monkeypatch):
    client, (gpt, _), cfg, _ = lab
    submit = gpt.executor.submit

    def switch_on(*args):
        (gpt.root / "BLOCK_ENTRIES").touch()
        return submit(*args)

    monkeypatch.setattr(gpt.executor, "submit", switch_on)
    step((client, [gpt], cfg))
    assert not gpt.db.pending_orders() and not gpt.db.executed_orders()
    assert gpt.report()["last_reason"] == "entries blocked"


def test_sell_disabled_during_reply_still_allows_later_independent_stop(lab, monkeypatch):
    client, (gpt, _), cfg, stack = lab
    step(lab)
    advance(client)

    async def turn_off(context):
        (gpt.root / "DISABLE_gpt").touch()
        return Reply('{"action":"SELL"}', 1, 1)

    gpt.provider = turn_off
    step(lab)
    assert len(gpt.db.orders()) == 1 and gpt.report()["last_reason"] == "agent disabled"
    q = client.get_quote()
    monkeypatch.setattr(client, "get_quote", lambda: Quote(q.bid * D(".9"), q.ask * D(".9"), q.timestamp))
    step(lab)
    assert gpt.db.orders()[-1]["side"] == "Sell" and len(gpt.db.orders()) == 2


def test_changed_schema_under_same_version(lab, monkeypatch):
    client, (gpt, _), cfg, stack = lab
    monkeypatch.setattr(arena.arena_ai, "_MARKET_KEYS", arena.arena_ai._MARKET_KEYS | {"secret"})
    step(lab)
    assert gpt.profile_error and not gpt.db.orders()
    assert gpt.report()["requested"] == 0


def test_paper_crash_after_fill_relinks_without_resubmitting(lab, monkeypatch):
    client, (gpt, _), cfg, stack = lab
    submit = gpt.executor.submit

    def crash(*args):
        submit(*args)
        raise RuntimeError("paper crash after fill")

    monkeypatch.setattr(gpt.executor, "submit", crash)
    with pytest.raises(RuntimeError, match="paper crash"):
        step((client, [gpt], cfg))
    assert len(gpt.db.orders()) == 1 and gpt.report()["last_reason"] == "submitting"
    stack.close()
    with ExitStack() as restored:
        agent = arena.Agent(restored, cfg, "gpt", False)
        step((client, [agent], cfg))
        row = agent.sql.execute("SELECT * FROM decisions").fetchone()
        assert row["reason"] == "Filled" and row["link"] == agent.db.orders()[0]["link"]
        assert row["elapsed_ms"] >= 0 and row["signal_id"] and row["decision_ms"]
        assert len(agent.db.orders()) == 1 and agent.report()["requested"] == 1


def test_new_agent_never_reuses_history_under_a_different_source(lab):
    client, (gpt, _), cfg, stack = lab
    step(lab)
    other = arena.Agent(stack, cfg, "gpt", True)
    step((client, [other], cfg))
    assert other.profile_error and not other.db.orders() and other.report()["requested"] == 0
    assert len(gpt.db.executed_orders()) == 1 and gpt.compatible()
