import asyncio
import json
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path

import httpx2
import pytest

from babla_bot import arena
from babla_bot.arena_ai import Provider, Reply, Stub
from babla_bot.cli import main
from babla_bot.models import D, HOUR_MS, ZERO
from tests.test_arena import advance, step


def real_env(**overrides):
    env = {
        "ARENA_PROVIDER_MODE": "real",
        "ARENA_CONFIRM_PAID_LLM": arena.PAID_CONFIRMATION,
        "ARENA_EXPERIMENT_ID": "llm1",
        "ARENA_USD_USDT_RATE": "1",
        "OPENAI_API_KEY": "sk-test-openai-SECRET",
        "OPENAI_BASE_URL": "https://api.openai.com/v1",
        "OPENAI_MODEL": "gpt-6-luna",
        "DEEPSEEK_API_KEY": "sk-test-deepseek-SECRET",
        "DEEPSEEK_BASE_URL": "https://api.deepseek.com",
        "DEEPSEEK_MODEL": "deepseek-flash",
        "ARENA_GPT_INPUT_USD_PER_M": "0.10",
        "ARENA_GPT_OUTPUT_USD_PER_M": "0.50",
        "ARENA_GPT_CACHED_INPUT_USD_PER_M": "0.01",
        "ARENA_GPT_MONTHLY_USDT": "1",
        "ARENA_GPT_DAILY_REQUESTS": "24",
        "ARENA_GPT_REASONING_EFFORT": "none",
        "ARENA_DEEPSEEK_INPUT_USD_PER_M": "0.15",
        "ARENA_DEEPSEEK_OUTPUT_USD_PER_M": "0.60",
        "ARENA_DEEPSEEK_CACHED_INPUT_USD_PER_M": "0.003",
        "ARENA_DEEPSEEK_MONTHLY_USDT": "1",
        "ARENA_DEEPSEEK_DAILY_REQUESTS": "24",
        "ARENA_DEEPSEEK_THINKING": "disabled",
    }
    env.update(overrides)
    return env


@pytest.fixture(autouse=True)
def local_platform(monkeypatch):
    from openai import _base_client

    async def platform():
        return _base_client.get_platform()

    original = _base_client.asyncify
    monkeypatch.setattr(_base_client, "asyncify",
                        lambda f: platform if f is _base_client.get_platform else original(f))


def usage(prompt=1000, completion=32, cached=0, reasoning=None):
    value = {"prompt_tokens": prompt, "completion_tokens": completion,
             "total_tokens": prompt + completion}
    if cached is not None:
        value["prompt_tokens_details"] = {"cached_tokens": cached}
    if reasoning is not None:
        value["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    return value


def completion(content='{"action":"HOLD"}', finish_reason="stop", usage_value="default"):
    payload = {
        "id": "id", "model": "fixture", "created": 1, "object": "chat.completion",
        "choices": [{"index": 0, "finish_reason": finish_reason,
                     "message": {"role": "assistant", "content": content}}],
    }
    if usage_value == "default":
        payload["usage"] = usage()
    elif usage_value is not None:
        payload["usage"] = usage_value
    return payload


def responder(content='{"action":"HOLD"}', *, status=200, finish_reason="stop",
              usage_value="default", requests=None, model=None):
    def handler(request):
        body = json.loads(request.content)
        if requests is not None:
            requests.append(body)
        if status != 200:
            return httpx2.Response(status, json={
                "error": {"message": "internal sk-test-not-in-log", "type": "api_error",
                          "code": "fixture"}})
        payload = completion(content, finish_reason, usage_value)
        payload["model"] = model or body["model"]
        return httpx2.Response(status, json=payload)

    return handler


def transport(handler):
    return httpx2.MockTransport(handler)


def make_config(env_overrides=None):
    return arena.Config(real_env(**(env_overrides or {})))


@contextmanager
def real_lab(tmp_path, monkeypatch, handlers, env_overrides=None):
    monkeypatch.chdir(tmp_path)
    for key in list(arena.os.environ):
        if key.startswith("ARENA_"):
            monkeypatch.delenv(key)
    cfg = make_config(env_overrides)
    for name, handler in handlers.items():
        cfg.providers[name] = replace(cfg.providers[name], transport=transport(handler))
    client = arena.Recording()
    stack = ExitStack()
    try:
        agents = [arena.Agent(stack, cfg, name, False) for name in cfg.providers]
        yield client, agents, cfg, stack
    finally:
        stack.close()


def handlers(gpt=None, deepseek=None):
    return {
        "gpt": gpt or responder('{"action":"HOLD"}'),
        "deepseek": deepseek or responder('{"action":"HOLD"}'),
    }


def test_stub_is_default_even_with_keys(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    cfg = arena.Config(real_env(ARENA_PROVIDER_MODE="", OPENAI_API_KEY="still-unused"))
    assert cfg.mode == "stub"
    assert all(isinstance(provider, Stub) for provider in cfg.providers.values())
    assert cfg.real == {}


@pytest.mark.parametrize("key", [
    "ARENA_CONFIRM_PAID_LLM", "OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL",
    "DEEPSEEK_API_KEY", "ARENA_USD_USDT_RATE", "ARENA_GPT_MONTHLY_USDT",
    "ARENA_GPT_DAILY_REQUESTS", "ARENA_GPT_INPUT_USD_PER_M",
    "ARENA_GPT_OUTPUT_USD_PER_M", "ARENA_GPT_CACHED_INPUT_USD_PER_M",
    "ARENA_DEEPSEEK_MONTHLY_USDT",
])
def test_real_requires_explicit_parameters(key):
    env = real_env()
    env.pop(key)
    with pytest.raises(ValueError, match="требуются|требуется|ARENA_"):
        arena.Config(env)


def test_real_rejects_wrong_confirmation_and_experiment():
    with pytest.raises(ValueError, match="CONFIRM"):
        arena.Config(real_env(ARENA_CONFIRM_PAID_LLM="yes"))
    with pytest.raises(ValueError, match="EXPERIMENT_ID"):
        arena.Config(real_env(ARENA_EXPERIMENT_ID="trial1"))
    env = real_env()
    env.pop("ARENA_EXPERIMENT_ID")
    with pytest.raises(ValueError, match="EXPERIMENT_ID"):
        arena.Config(env)
    with pytest.raises(ValueError, match="stub-"):
        arena.Config(real_env(OPENAI_MODEL="stub-BUY"))


@pytest.mark.parametrize("url_key,value", [
    ("OPENAI_BASE_URL", "https://evil.example/v1"),
    ("OPENAI_BASE_URL", "http://api.openai.com/v1"),
    ("OPENAI_BASE_URL", "https://user@api.openai.com/v1"),
    ("OPENAI_BASE_URL", "https://api.openai.com/v1?x=1"),
    ("DEEPSEEK_BASE_URL", "https://api.deepseek.com.evil.test"),
    ("DEEPSEEK_BASE_URL", "https://api.deepseek.com/redirect"),
])
def test_real_endpoint_allowlist(url_key, value):
    with pytest.raises(ValueError, match="endpoint"):
        arena.Config(real_env(**{url_key: value}))


def test_real_agents_have_independent_configuration():
    env = real_env(ARENA_GPT_MONTHLY_USDT="2", ARENA_GPT_DAILY_REQUESTS="3",
                   ARENA_DEEPSEEK_MONTHLY_USDT="4", ARENA_DEEPSEEK_DAILY_REQUESTS="5")
    cfg = arena.Config(env)
    gpt, deep = cfg.providers["gpt"], cfg.providers["deepseek"]
    assert isinstance(gpt, Provider) and isinstance(deep, Provider)
    assert (gpt.name, gpt.model, gpt.url) == (
        "openai", "gpt-6-luna", "https://api.openai.com/v1")
    assert (deep.name, deep.model, deep.url) == (
        "deepseek", "deepseek-flash", "https://api.deepseek.com")
    assert gpt.key != deep.key
    assert "SECRET" not in repr(gpt) and "SECRET" not in repr(deep)
    assert cfg.real["gpt"].monthly == D("2") and cfg.real["gpt"].daily == 3
    assert cfg.real["deepseek"].monthly == D("4") and cfg.real["deepseek"].daily == 5
    assert cfg.real["gpt"].provider == "openai"


def test_real_usage_cached_reasoning_cost_and_contract(tmp_path, monkeypatch):
    requests = {}
    gpt_requests, deep_requests = [], []
    requests["gpt"] = gpt_requests
    requests["deepseek"] = deep_requests
    lab = real_lab(
        tmp_path, monkeypatch,
        handlers(
            responder('{"action":"BUY"}', requests=gpt_requests,
                      usage_value=usage(1000, 32, cached=200, reasoning=10)),
            responder('{"action":"HOLD"}', requests=deep_requests,
                      usage_value=usage(1000, 32, cached=0, reasoning=0)),
        ),
        env_overrides={"ARENA_USD_USDT_RATE": "1.1"},
    )
    with lab as (client, agents, cfg, stack):
        step((client, agents, cfg))
        gpt, deep = agents
        assert json.loads(gpt.context)["market"] == json.loads(deep.context)["market"]
        assert deep.db.portfolio().cash == D("10")
        # 800 * 0.10 + 200 * 0.01 + 32 * 0.50 = 0.000098 USD; * 1.1 = USDT.
        assert D(gpt.report()["api_known_usdt"]) == D("0.0001078")
        assert D(deep.report()["api_known_usdt"]) == D("0.00018612")
        assert gpt.report()["inputs"] == 1000 and gpt.report()["outputs"] == 32
        assert gpt.report()["cached"] == 200 and gpt.report()["reasoning"] == 10
        assert gpt.report()["provider_mode"] == "real"
        assert gpt.report()["model"] == "gpt-6-luna"
        assert gpt.db.portfolio().btc > 0 and deep.db.portfolio().cash == 10
        assert gpt_requests[0]["model"] == "gpt-6-luna"
        assert gpt_requests[0]["max_completion_tokens"] == 64
        assert gpt_requests[0]["response_format"]["type"] == "json_schema"
        assert gpt_requests[0]["response_format"]["json_schema"]["strict"] is True
        assert gpt_requests[0]["reasoning_effort"] == "none"
        assert deep_requests[0]["max_tokens"] == 64
        assert deep_requests[0]["response_format"] == {"type": "json_object"}
        assert deep_requests[0]["thinking"] == {"type": "disabled"}
        tariff = json.loads(gpt.sql.execute(
            "SELECT tariff FROM decisions").fetchone()[0])
        assert tariff["source"] == "openai" and tariff["currency"] == "USD"
        assert D(tariff["usd_usdt_rate"]) == D("1.1")
        dumped = json.dumps(arena.compare.__doc__ or "")
        assert "SECRET" not in dumped
        assert "SECRET" not in json.dumps([gpt.report(), deep.report()], default=str)


def test_deepseek_thinking_usage_is_billed_as_output_once(tmp_path, monkeypatch):
    requests = []
    lab = real_lab(
        tmp_path, monkeypatch,
        handlers(
            responder('{"action":"HOLD"}'),
            responder('{"action":"HOLD"}', requests=requests,
                      usage_value=usage(1000, 332, cached=0, reasoning=300)),
        ),
        env_overrides={
            "ARENA_DEEPSEEK_THINKING": "enabled",
            "ARENA_DEEPSEEK_REASONING_EFFORT": "low",
            "ARENA_DEEPSEEK_MAX_OUTPUT_TOKENS": "512",
        },
    )
    with lab as (client, agents, cfg, stack):
        step((client, agents, cfg))
        deep = agents[1]
        # 1000 * 0.15 + 332 * 0.60 = 0.0003492 USD (reasoning is part of completion).
        assert D(deep.report()["api_known_usdt"]) == D("0.0003492")
        assert deep.report()["reasoning"] == 300
        assert requests[0]["max_tokens"] == 512
        assert requests[0]["thinking"] == {"type": "enabled"}
        assert requests[0]["reasoning_effort"] == "low"
        assert not deep.db.orders()


def test_real_missing_usage_is_unknown_not_zero(tmp_path, monkeypatch):
    requests = []
    lab = real_lab(tmp_path, monkeypatch, handlers(
        gpt=responder('{"action":"HOLD"}', usage_value=None, requests=requests)))
    with lab as (client, agents, cfg, stack):
        step((client, agents, cfg))
        gpt = agents[0]
        assert len(requests) == 1
        assert gpt.report()["unknown_cost_calls"] == 1
        assert D(gpt.report()["api_known_usdt"]) == 0
        advance(client)
        step((client, agents, cfg))
        assert len(requests) == 1
        assert gpt.report()["last_reason"] == "unknown cost"


@pytest.mark.parametrize("bad_usage", [
    {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
     "prompt_tokens_details": {"cached_tokens": 11}},
    {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
     "completion_tokens_details": {"reasoning_tokens": 6}},
])
def test_real_invalid_usage_is_unknown(tmp_path, monkeypatch, bad_usage):
    lab = real_lab(tmp_path, monkeypatch, handlers(
        gpt=responder('{"action":"HOLD"}', usage_value=bad_usage)))
    with lab as (client, agents, cfg, stack):
        step((client, agents, cfg))
        gpt = agents[0]
        assert gpt.report()["unknown_cost_calls"] == 1
        row = gpt.sql.execute(
            "SELECT action,inputs,outputs,cost FROM decisions").fetchone()
        assert tuple(row) == ("HOLD", None, None, None)
        assert gpt.report()["last_reason"] == "held"


def test_real_deepseek_prompt_cache_hit_field_is_used(tmp_path, monkeypatch):
    raw = {"prompt_tokens": 1000, "completion_tokens": 20, "total_tokens": 1020,
           "prompt_cache_hit_tokens": 700, "prompt_cache_miss_tokens": 300}
    lab = real_lab(tmp_path, monkeypatch, handlers(
        deepseek=responder('{"action":"HOLD"}', usage_value=raw)),
        env_overrides={"ARENA_USD_USDT_RATE": "1"})
    with lab as (client, agents, cfg, stack):
        step((client, agents, cfg))
        deep = agents[1]
        # 300 * 0.15 + 700 * 0.003 + 20 * 0.60 = 0.0000591 USD.
        assert D(deep.report()["api_known_usdt"]) == D("0.0000591")
        assert deep.report()["cached"] == 700


def test_real_missing_cached_details_uses_conservative_input_rate(tmp_path, monkeypatch):
    lab = real_lab(tmp_path, monkeypatch, handlers(
        gpt=responder('{"action":"HOLD"}', usage_value=usage(1000, 0, cached=None))))
    with lab as (client, agents, cfg, stack):
        step((client, agents, cfg))
        # 1000 * 0.10 = 0.0001 USD, full input tariff without cache discount.
        assert D(agents[0].report()["api_known_usdt"]) == D("0.0001")
        assert agents[0].report()["cached"] == 0


@pytest.mark.parametrize("status,label", [(401, "provider:401"), (429, "provider:429"),
                                          (500, "provider:500"), (503, "provider:503")])
def test_real_http_errors_without_retry_and_other_agent_continues(
        tmp_path, monkeypatch, status, label):
    requests = []
    lab = real_lab(tmp_path, monkeypatch, handlers(
        gpt=responder(status=status, requests=requests),
        deepseek=responder('{"action":"HOLD"}')))
    with lab as (client, agents, cfg, stack):
        step((client, agents, cfg))
        gpt, deep = agents
        assert len(requests) == 1
        assert gpt.report()["last_reason"] == label
        assert gpt.report()["provider_errors"] == 1
        assert gpt.report()["unknown_cost_calls"] == 1
        assert not gpt.db.orders()
        assert deep.report()["last_reason"] == "held"
        assert deep.report()["requested"] == 1
        payload = json.dumps(gpt.report(), default=str)
        assert "SECRET" not in payload and "sk-test-not-in-log" not in payload


def test_real_http_error_does_not_log_secret(tmp_path, monkeypatch, caplog):
    lab = real_lab(tmp_path, monkeypatch, handlers(
        gpt=responder(status=500)))
    with caplog.at_level("DEBUG"):
        with lab as (client, agents, cfg, stack):
            step((client, agents, cfg))
    assert "SECRET" not in caplog.text
    assert "sk-test-not-in-log" not in caplog.text


def test_real_timeout_has_no_retry(tmp_path, monkeypatch):
    calls = []

    def timeout(request):
        calls.append(request)
        raise httpx2.ReadTimeout("secret timeout")

    lab = real_lab(tmp_path, monkeypatch, handlers(gpt=timeout))
    with lab as (client, agents, cfg, stack):
        step((client, agents, cfg))
        gpt = agents[0]
        assert len(calls) == 1
        assert gpt.report()["last_reason"] == "provider:APITimeoutError"
        assert gpt.report()["unknown_cost_calls"] == 1
        assert not gpt.db.orders()
        advance(client)
        step((client, agents, cfg))
        assert len(calls) == 1
        assert gpt.report()["last_reason"] == "unknown cost"


def test_real_stop_during_model_wait_and_stale_answer(tmp_path, monkeypatch):
    from babla_bot.models import Quote

    lab = real_lab(
        tmp_path, monkeypatch,
        handlers(gpt=responder('{"action":"BUY"}'),
                 deepseek=responder('{"action":"HOLD"}')),
    )
    with lab as (client, agents, cfg, stack):
        gpt, deep = agents
        step((client, agents, cfg))
        assert [o["side"] for o in gpt.db.orders()] == ["Buy"]
        advance(client)
        normal = client.get_quote()
        low = Quote(normal.bid * D(".95"), normal.ask * D(".95"), normal.timestamp)
        calls = {"quote": 0}

        def changing_quote():
            calls["quote"] += 1
            if calls["quote"] == 1 or len(gpt.db.orders()) >= 2:
                return normal
            return low

        monkeypatch.setattr(client, "get_quote", changing_quote)

        async def slow(request):
            for _ in range(200):
                if len(gpt.db.orders()) >= 2:
                    break
                await asyncio.sleep(.01)
            payload = completion('{"action":"BUY"}')
            payload["model"] = "gpt-6-luna"
            return httpx2.Response(200, json=payload)

        gpt.provider = replace(gpt.provider, transport=transport(slow))
        cfg.timeout = 3
        real_wait = asyncio.wait

        async def fast_wait(*args, **kwargs):
            kwargs["timeout"] = min(kwargs.get("timeout") or .01, .01)
            return await real_wait(*args, **kwargs)

        monkeypatch.setattr(arena.asyncio, "wait", fast_wait)
        step((client, agents, cfg))
        assert [o["side"] for o in gpt.db.orders()] == ["Buy", "Sell"]
        assert gpt.report()["last_reason"] == "position changed"
        assert gpt.report()["requested"] == 2
        assert deep.report()["requested"] == 2


@pytest.mark.parametrize("content,finish", [
    ("not json", "stop"),
    ('{"action":"BUY","risk":99}', "stop"),
    ('{"action":"BUY"}', "length"),
    ("", "stop"),
])
def test_real_invalid_response_never_trades(tmp_path, monkeypatch, content, finish):
    requests = []
    lab = real_lab(tmp_path, monkeypatch, handlers(
        gpt=responder(content, finish_reason=finish, requests=requests)))
    with lab as (client, agents, cfg, stack):
        step((client, agents, cfg))
        gpt = agents[0]
        assert len(requests) == 1
        assert not gpt.db.orders()
        assert gpt.report()["last_reason"] == "invalid JSON/contract"
        assert D(gpt.report()["api_known_usdt"]) > 0


def test_real_monthly_limit_checked_before_request(tmp_path, monkeypatch):
    requests = []
    lab = real_lab(
        tmp_path, monkeypatch,
        handlers(gpt=responder('{"action":"HOLD"}', requests=requests)),
        env_overrides={"ARENA_GPT_MONTHLY_USDT": "0.0001"},
    )
    with lab as (client, agents, cfg, stack):
        step((client, agents, cfg))
        gpt = agents[0]
        assert requests == []
        assert gpt.report()["requested"] == 0
        assert gpt.report()["last_reason"] == "monthly limit"
        assert D(gpt.report()["api_known_usdt"]) == 0


def test_real_daily_limit_and_restart_without_duplicate_call(tmp_path, monkeypatch):
    requests = []
    lab = real_lab(
        tmp_path, monkeypatch,
        handlers(gpt=responder('{"action":"BUY"}', requests=requests)),
        env_overrides={"ARENA_GPT_DAILY_REQUESTS": "1"},
    )
    with lab as (client, agents, cfg, stack):
        step((client, agents, cfg))
        assert len(requests) == 1
        orders = len(agents[0].db.orders())
        stack.close()
        with ExitStack() as new_stack:
            restarted = [arena.Agent(new_stack, cfg, name, False) for name in cfg.providers]
            step((client, restarted, cfg))
            assert len(requests) == 1
            assert len(restarted[0].db.orders()) == orders
            advance(client)
            step((client, restarted, cfg))
            assert len(requests) == 1
            assert restarted[0].report()["last_reason"] == "daily limit"
            assert restarted[0].report()["requested"] == 1


def test_real_interrupted_call_not_repeated_after_restart(tmp_path, monkeypatch):
    requests = []
    lab = real_lab(
        tmp_path, monkeypatch,
        handlers(gpt=responder('{"action":"HOLD"}', requests=requests)),
    )
    with lab as (client, agents, cfg, stack):
        step((client, agents, cfg))
        assert len(requests) == 1
        with agents[0].sql:
            agents[0].sql.execute(
                "UPDATE decisions SET cost=NULL,reason='pending',action=NULL")
        stack.close()
        with ExitStack() as new_stack:
            restarted = [arena.Agent(new_stack, cfg, name, False) for name in cfg.providers]
            step((client, restarted, cfg))
            assert len(requests) == 1
            assert restarted[0].report()["unknown_cost_calls"] == 1
            advance(client)
            step((client, restarted, cfg))
            assert len(requests) == 1
            assert restarted[0].report()["last_reason"] == "unknown cost"
            assert restarted[0].report()["requested"] == 1


def test_real_run_uses_only_paper_client_and_paper_executor(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in list(arena.os.environ):
        if key.startswith("ARENA_"):
            monkeypatch.delenv(key)
    monkeypatch.setattr(arena, "dotenv_values", lambda *args, **kwargs: real_env())
    calls = []

    class FakeProvider:
        def __init__(self, name, model, url, key, **kwargs):
            self.name = name
            self.model = model

        async def __call__(self, context):
            calls.append(self.name)
            return Reply('{"action":"HOLD"}', 100, 5, 0, 0)

    monkeypatch.setattr(arena, "Provider", FakeProvider)
    modes = []

    def fake_client(mode):
        modes.append(mode)
        assert mode == "paper"
        return arena.Recording()

    monkeypatch.setattr(arena, "BybitClient", fake_client)
    assert main(["arena", "--public", "--once"]) == 0
    assert modes == ["paper"]
    assert sorted(calls) == ["deepseek", "openai"]
    assert not hasattr(arena, "Executor")
    assert arena.PaperExecutor is not None


def test_real_cannot_reuse_stub_experiment_database(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in list(arena.os.environ):
        if key.startswith("ARENA_"):
            monkeypatch.delenv(key)
    with ExitStack() as stack:
        stub_cfg = arena.Config({"ARENA_EXPERIMENT_ID": "shared"})
        arena.Agent(stack, stub_cfg, "gpt", False)
    cfg = make_config({"ARENA_EXPERIMENT_ID": "shared"})
    with ExitStack() as stack:
        with pytest.raises(ValueError, match="другому API-аккаунту"):
            arena.Agent(stack, cfg, "gpt", False)


def test_real_endpoint_and_bot_env_not_loaded(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in list(arena.os.environ):
        if key.startswith("ARENA_"):
            monkeypatch.delenv(key)
    env = real_env()
    monkeypatch.setattr(arena, "dotenv_values", lambda *args, **kwargs: env)
    cfg = arena.Config(env)
    assert cfg.settings.mode == "paper"
    assert cfg.settings.initial_capital == D("10")
    seen = []

    def fake_dotenv(filename, **kwargs):
        seen.append(filename)
        return env

    monkeypatch.setattr(arena, "dotenv_values", fake_dotenv)
    monkeypatch.setattr(arena, "Config", lambda values: cfg)
    monkeypatch.setattr(arena, "Agent", lambda stack, cfg, name, public, report=False: None)
    compared = []
    monkeypatch.setattr(arena, "compare", lambda agents: compared.append(agents))
    # run with no agents still validates the env file name and comparison path.
    arena.run(type("Args", (), {"public": True, "report": True, "once": True})())
    assert seen == [".env.arena"]
    assert compared == [[None, None]]
    assert Path(".env").exists() is False and cfg.mode == "real"


def test_real_run_merges_provider_env_without_loading_bot_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in list(arena.os.environ):
        if key.startswith(("ARENA_", "OPENAI_", "DEEPSEEK_")):
            monkeypatch.delenv(key)
    (tmp_path / ".env").write_text(
        "BOT_INITIAL_CAPITAL_USDT=1\nBOT_RISK_PER_TRADE_USDT=0.9\nOPENAI_API_KEY=from-dotenv-file\n")
    dots = real_env()
    for key in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
        dots.pop(key)
    monkeypatch.setattr(arena, "dotenv_values", lambda *args, **kwargs: dots)
    monkeypatch.setenv("OPENAI_API_KEY", "from-process-env")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "from-process-env-deep")
    monkeypatch.setenv("BYBIT_LIVE_API_KEY", "must-not-be-used")
    seen = {}

    class FakeProvider:
        def __init__(self, name, model, url, key, **kwargs):
            seen[name] = key
            self.name = name
            self.model = model

        async def __call__(self, context):
            return Reply('{"action":"HOLD"}', 100, 5, 0, 0)

    monkeypatch.setattr(arena, "Provider", FakeProvider)
    monkeypatch.setattr(arena, "BybitClient", lambda mode: arena.Recording())
    assert main(["arena", "--public", "--once"]) == 0
    assert seen == {"openai": "from-process-env",
                    "deepseek": "from-process-env-deep"}
    cfg = arena.Config({**dots, "OPENAI_API_KEY": "a", "DEEPSEEK_API_KEY": "b"})
    assert cfg.settings.initial_capital == D("10")
    assert cfg.settings.risk_per_trade_usdt == D("0.25")


@pytest.mark.parametrize("route", ["openai", "deepseek", "mozg"])
@pytest.mark.parametrize("fault", ["missing", "alias", "choices", "refusal", "tools",
                                   "conflict", "secret", "role"])
def test_profile_contract_retains_billing(tmp_path, monkeypatch, route, fault):
    from tests import test_arena_mozg as mozg

    calls = []

    def handler(request):
        calls.append(request.url.host)
        assert "OpenAI-Organization" not in request.headers
        assert "OpenAI-Project" not in request.headers
        model = json.loads(request.content)["model"]
        payload = completion('{"action":"BUY"}')
        payload["model"] = model
        if route == "mozg":
            payload["mozg"] = {"credits_spent": 3, "debug": "opaque"}
        message = payload["choices"][0]["message"]
        if fault == "missing":
            del payload["model"]
        elif fault == "alias":
            payload["model"] += "-alias"
        elif fault == "choices":
            payload["choices"] *= 2
        elif fault == "refusal":
            message["refusal"] = "denied"
        elif fault == "tools":
            message["tool_calls"] = [{"type": "function"}]
        elif fault == "role":
            message["role"] = "user"
        elif fault == "secret":
            payload["model"] = "sk-private"
        elif route == "mozg":
            payload["mozg"]["model"] = "other"
        else:
            payload["provider"] = "other"
        rid = "sk-private" if fault == "secret" else "req-42"
        return httpx2.Response(200, json=payload, headers={"x-request-id": rid})

    lab = mozg.real_lab if route == "mozg" else real_lab
    index = int(route == "deepseek")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "foreign")
    monkeypatch.setenv("OPENAI_ORG_ID", "foreign")
    with lab(tmp_path, monkeypatch, {("deepseek" if index else "gpt"): handler}) as (
            client, agents, cfg, stack):
        agent = agents[index]
        step((client, [agent], cfg))
        row = agent.sql.execute("SELECT * FROM decisions").fetchone()
        assert len(calls) == 1 and not agent.db.orders()
        assert row["provider"] == route and row["requested_model"] == agent.model
        assert row["request_id"] == (None if fault == "secret" else "req-42")
        assert row["action"] is None and row["reason"] in {
            "invalid JSON/contract", "conflicting metadata", "unapproved response model"}
        assert "sk-private" not in str(tuple(row)) and "opaque" not in str(tuple(row))
        if fault == "alias":
            assert row["response_model"] == agent.model + "-alias"
        if route == "mozg":
            assert row["credits_spent"] == "3"
        else:
            assert D(row["cost"]) > 0


@pytest.mark.parametrize("bad", [
    None, usage() | {"total_tokens": 1}, usage(completion=65), usage(prompt=1000000),
    usage() | {"prompt_cache_hit_tokens": 1}, usage() | {"prompt_cache_miss_tokens": 2},
    usage() | {"completion_tokens": "32"}, usage() | {"prompt_tokens": True},
    usage() | {"input_tokens": 999}, usage() | {"prompt_tokens_details": "bad"},
])
def test_unpriced_buy_blocks_key_across_months(tmp_path, monkeypatch, bad):
    calls = []
    monkeypatch.setattr(arena.arena_budget, "utc_day", lambda: "2026-12-31")
    with real_lab(tmp_path, monkeypatch, handlers(
            gpt=responder('{"action":"BUY"}', usage_value=bad, requests=calls))) as (
            client, agents, cfg, stack):
        gpt = agents[0]
        step((client, agents, cfg))
        assert not gpt.db.orders()
        assert gpt.report()["last_reason"] == "unknown cost"
        assert gpt.report()["unknown_cost_calls"] == 1
        monkeypatch.setattr(arena.arena_budget, "utc_day", lambda: "2027-01-01")
        other = make_config({"ARENA_EXPERIMENT_ID": "second"})
        other.providers["gpt"] = gpt.provider
        second = arena.Agent(stack, other, "gpt", True)
        step((client, [second], other))
        assert len(calls) == 1 and second.report()["last_reason"] == "unknown cost"


def test_expensive_cache_and_shared_monthly_limit(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(arena.arena_budget, "utc_day", lambda: "2026-12-31")
    with real_lab(tmp_path, monkeypatch, handlers(gpt=responder(
            usage_value=usage(1000, 0, cached=None), requests=calls)),
            {"ARENA_GPT_CACHED_INPUT_USD_PER_M": "0.9"}) as (client, agents, cfg, stack):
        gpt = agents[0]
        step((client, agents, cfg))
        assert gpt.report()["api_known_usdt"] == D("0.0009")
        maximum = cfg.max_cost("gpt", gpt.context)
        other = make_config({"ARENA_EXPERIMENT_ID": "second",
                             "ARENA_GPT_CACHED_INPUT_USD_PER_M": "0.9",
                             "ARENA_GPT_MONTHLY_USDT": str(maximum + D("0.0001"))})
        other.providers["gpt"] = gpt.provider
        second = arena.Agent(stack, other, "gpt", True)
        step((client, [second], other))
        assert len(calls) == 1 and second.report()["last_reason"] == "monthly limit"
        monkeypatch.setattr(arena.arena_budget, "utc_day", lambda: "2027-01-01")
        advance(client)
        step((client, [second], other))
        assert len(calls) == 2


def test_unknown_billing_does_not_block_independent_stop(tmp_path, monkeypatch):
    from babla_bot.models import Quote

    calls = []
    with real_lab(tmp_path, monkeypatch, handlers(
            gpt=responder('{"action":"BUY"}', requests=calls))) as (client, agents, cfg, stack):
        gpt = agents[0]
        step((client, agents, cfg))
        advance(client)
        gpt.provider = replace(gpt.provider, transport=transport(responder(
            '{"action":"BUY"}', usage_value=None, requests=calls)))
        step((client, agents, cfg))
        assert gpt.report()["last_reason"] == "unknown cost"
        advance(client)
        q = client.get_quote()
        low = Quote(q.bid * D(".95"), q.ask * D(".95"), q.timestamp)
        monkeypatch.setattr(client, "get_quote", lambda: low)
        step((client, agents, cfg))
        assert [o["side"] for o in gpt.db.orders()] == ["Buy", "Sell"]
        assert len(calls) == 2


def test_shared_daily_limit_and_profile_binding(tmp_path, monkeypatch):
    calls = []
    with real_lab(tmp_path, monkeypatch, handlers(gpt=responder(requests=calls)),
                  {"ARENA_GPT_DAILY_REQUESTS": "1"}) as (client, agents, cfg, stack):
        step((client, agents, cfg))
        other = make_config({"ARENA_EXPERIMENT_ID": "second"})
        other.providers["gpt"] = agents[0].provider
        public = arena.Agent(stack, other, "gpt", True)
        step((client, [public], other))
        assert public.report()["last_reason"] == "daily limit"
        assert len(calls) == 1
        changed = make_config({"OPENAI_API_KEY": "different-key"})
        changed.providers["gpt"] = replace(changed.providers["gpt"], transport=transport(
            responder(requests=calls)))
        same = arena.Agent(stack, changed, "gpt", True)
        step((client, [same], changed))
        assert same.report()["last_reason"] == "profile changed" and len(calls) == 1


def test_atomic_reservation_crash_and_manual_verification(tmp_path):
    import sqlite3
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing
    from threading import Barrier

    cfg = make_config()
    key = cfg.key_ids["gpt"]
    barrier = Barrier(2)

    def reserve(experiment):
        budget = arena.arena_budget.Budget()
        with closing(budget.db):
            barrier.wait(timeout=5)
            return budget.reserve(key, experiment, "gpt", "public", 1,
                                  cfg.real["gpt"], D("0.01"))

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(reserve, ("one", "two")))
    assert sorted(reason for _, reason in results) == ["pending", "unknown cost"]
    call = next(token for token, _ in results if token)
    budget = arena.arena_budget.Budget()
    with closing(budget.db):
        row = budget.db.execute("SELECT * FROM calls").fetchone()
        assert row["reported"] is None and row["maximum"] == "0.01"
        budget.claim(call, key, cfg.real["gpt"].provider, cfg.real["gpt"].model)
        with pytest.raises(PermissionError):
            budget.claim(call, key, cfg.real["gpt"].provider, cfg.real["gpt"].model)
        assert cfg.providers["gpt"].key not in str(tuple(row))
        with pytest.raises(ValueError):
            budget.reconcile(call, "credits", "0", "a" * 64)
        with pytest.raises(ValueError):
            budget.reconcile(call, "USDT", "-1", "a" * 64)
        with pytest.raises(ValueError):
            budget.reconcile(call, "USDT", "0.1", "opaque")
        assert not budget.resolved(call)
        budget.reconcile(call, "USDT", "0.1", "a" * 64)
        with pytest.raises(sqlite3.IntegrityError):
            budget.reconcile(call, "USDT", "0", "b" * 64)
        assert budget.reserve(key, row["experiment"], "gpt", "public", 1,
                              cfg.real["gpt"], D(".01"))[1] == "already reserved"
        assert budget.reserve(key, "new", "gpt", "public", 2,
                              cfg.real["gpt"], D(".95"))[1] == "monthly limit"


def test_reconcile_timeout_without_retry(tmp_path, monkeypatch):
    calls = []

    def lost(request):
        calls.append(request)
        raise httpx2.ReadTimeout("secret", request=request)

    with real_lab(tmp_path, monkeypatch, handlers(gpt=lost)) as (client, agents, cfg, stack):
        gpt = agents[0]
        step((client, agents, cfg))
        assert len(calls) == 1
        call = gpt.sql.execute("SELECT reservation FROM decisions").fetchone()[0]
        advance(client)
        step((client, agents, cfg))
        assert len(calls) == 1 and gpt.report()["last_reason"] == "unknown cost"
        budget = arena.arena_budget.Budget()
        try:
            budget.reconcile(call, "USDT", "0.001", "a" * 64)
        finally:
            budget.db.close()
        step((client, agents, cfg))
        assert len(calls) == 1
        advance(client)
        step((client, agents, cfg))
        assert len(calls) == 2 and gpt.report()["last_reason"] == "provider:APITimeoutError"


@pytest.mark.parametrize("route", ["openai", "deepseek", "mozg"])
def test_error_header_is_filtered_before_sdk_debug(tmp_path, monkeypatch, caplog, route):
    from tests import test_arena_mozg as mozg

    def denied(request):
        return httpx2.Response(403, headers={"x-request-id": "sk-private",
                                              "x-secret": "opaque-private"},
                               json={"error": {"message": "opaque-private"}})

    lab = mozg.real_lab if route == "mozg" else real_lab
    index = int(route == "deepseek")
    with caplog.at_level("DEBUG"), lab(tmp_path, monkeypatch,
            {("deepseek" if index else "gpt"): denied}) as (client, agents, cfg, stack):
        agent = agents[index]
        step((client, [agent], cfg))
        row = agent.sql.execute("SELECT * FROM decisions").fetchone()
        assert row["request_id"] is None and row["reason"] == "provider:403"
        for secret in ("sk-private", "opaque-private"):
            assert secret not in caplog.text and secret not in str(tuple(row))


def test_paid_adapter_requires_reservation(tmp_path, monkeypatch):
    with real_lab(tmp_path, monkeypatch, handlers()) as (client, agents, cfg, stack):
        agent = agents[0]
        step((client, agents, cfg))
        with pytest.raises(PermissionError):
            asyncio.run(replace(agent.provider, transport=None)(agent.context))


@pytest.mark.parametrize("status,content", [
    (200, '{"action":[]}'), (200, '{"action":"BUY","action":"HOLD"}'),
    (400, '{"action":"BUY"}'), (503, '{"action":"BUY"}'),
])
def test_rejected_response_keeps_consistent_charges(tmp_path, monkeypatch, status, content):
    calls = []

    def handler(request):
        calls.append(request)
        payload = completion(content)
        payload["model"] = json.loads(request.content)["model"]
        payload["request_id"] = "request-body-42"
        return httpx2.Response(status, json=payload)

    with real_lab(tmp_path, monkeypatch, handlers(gpt=handler)) as (client, agents, cfg, stack):
        step((client, agents, cfg))
        agent = agents[0]
        row = agent.sql.execute("SELECT * FROM decisions").fetchone()
        assert not agent.db.orders() and row["action"] is None and len(calls) == 1
        assert row["request_id"] == "request-body-42" and D(row["cost"]) > 0
        assert row["reason"] == (f"provider:{status}" if status >= 400 else "invalid JSON/contract")


@pytest.mark.parametrize("key,value", [
    ("ARENA_GPT_REASONING_EFFORT", "high"), ("ARENA_GPT_MAX_OUTPUT_TOKENS", "256"),
    ("ARENA_TIMEOUT_SECONDS", "20"), ("ARENA_GPT_CACHED_INPUT_USD_PER_M", "0.66"),
    ("ARENA_DEEPSEEK_THINKING", "enabled"), ("ARENA_DEEPSEEK_MONTHLY_USDT", "5"),
])
def test_paid_profile_is_immutable_for_both_agents(tmp_path, monkeypatch, key, value):
    calls = []
    with real_lab(tmp_path, monkeypatch, handlers(gpt=responder(requests=calls))) as (
            client, agents, cfg, stack):
        step((client, agents, cfg))
        manifest = agents[0].profile_path.read_text()
        assert all(provider.key not in manifest for provider in cfg.providers.values())
        assert len(calls) == 1
        stack.close()
        changed = make_config({key: value})
        changed.providers["gpt"] = cfg.providers["gpt"]
        with ExitStack() as reopened:
            agent = arena.Agent(reopened, changed, "gpt", False)
            advance(client)
            step((client, [agent], changed))
            assert agent.profile_error and agent.report()["requested"] == 1
            assert len(calls) == 1 and agent.profile_path.read_text() == manifest


@pytest.mark.parametrize("route", ["openai", "deepseek", "mozg"])
def test_profile_messages_and_credentials_only_reach_intended_sdk(tmp_path, monkeypatch, caplog,
                                                                capsys, route):
    from tests import test_arena_mozg as mozg

    seen = []

    def paid(request):
        seen.append((request.headers, request.content))
        body = json.loads(request.content)
        payload = completion()
        payload["model"] = body["model"]
        if route == "mozg":
            payload["mozg"] = dict(credits_spent=2, header="foreign-canary")
        return httpx2.Response(200, json=payload)

    lab = mozg.real_lab if route == "mozg" else real_lab
    index = int(route == "deepseek")
    routes = {("deepseek" if index else "gpt"): paid}
    with lab(tmp_path, monkeypatch, routes) as (client, agents, cfg, stack):
        for key in ("OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_ADMIN_KEY",
                    "OPENAI_CUSTOM_HEADERS", "BYBIT_DEMO_API_KEY", "BYBIT_LIVE_API_SECRET",
                    "BOT_API_KEY", "HTTPS_PROXY"):
            monkeypatch.setenv(key, "foreign-canary")
        target = agents[index]
        step((client, [target], cfg))
        assert len(seen) == 1
        headers, body = seen[0]
        assert headers["authorization"] == "Bearer " + target.provider.key
        assert agents[1 - index].provider.key not in str((headers, body))
        assert json.loads(body)["messages"] == arena.arena_ai.messages(target.context)
        assert "foreign-canary" not in str((dict(headers), body))
        assert "foreign-canary" not in str(tuple(target.sql.execute("SELECT * FROM decisions").fetchone()))
        assert "foreign-canary" not in caplog.text + capsys.readouterr().out
        assert arena.os.environ["BYBIT_LIVE_API_SECRET"] == "foreign-canary"
        assert arena.os.environ["OPENAI_PROJECT_ID"] == "foreign-canary"


def test_budget_profile_binding_blocks_foreign_identity(tmp_path, monkeypatch):
    """L3: бюджетный журнал привязывает эксперимент+агент к отпечатку ключа,
    провайдеру и модели; чужой профиль под тем же экспериментом блокирует резерв."""
    from contextlib import closing

    cfg = make_config()
    key = cfg.key_ids["gpt"]
    profile = cfg.real["gpt"]

    def reserve(fingerprint, experiment, candle, prof):
        budget = arena.arena_budget.Budget()
        with closing(budget.db):
            return budget.reserve(fingerprint, experiment, "gpt", "public", candle,
                                  prof, D("0.01"))

    call, reason = reserve(key, "exp-alpha", 1, profile)
    assert reason == "pending" and call
    # Остаток по первому вызову подтверждается оператором — и только после этого
    # ключ разблокирован для новых экспериментов (L2-интерлок).
    budget = arena.arena_budget.Budget()
    with closing(budget.db):
        budget.record(call, D("0.01"), "req-1")
    # Новый эксперимент того же агента ведёт свою запись и не блокируется.
    call_b, reason_b = reserve(key, "exp-beta", 2, profile)
    assert reason_b == "pending" and call_b != call
    # Тот же эксперимент и агент с другим ключом — конфликт профиля, резерв отказан.
    other = make_config({"OPENAI_API_KEY": "sk-test-openai-other-01"})
    call_c, reason_c = reserve(other.key_ids["gpt"], "exp-alpha", 3, other.real["gpt"])
    assert reason_c == "profile changed" and call_c is None


def test_l4_buy_is_admitted_only_by_both_snapshots(tmp_path, monkeypatch):
    """L4: BUY допустим только если и исходный, и актуальный снимки позволяют
    покупку; отказ по текущему снимку не создаёт заявки, бюджет не увеличивается."""
    from contextlib import ExitStack

    monkeypatch.chdir(tmp_path)
    for k in list(arena.os.environ):
        if k.startswith("ARENA_"):
            monkeypatch.delenv(k)
    cfg = arena.Config({"ARENA_EXPERIMENT_ID": "l4", "ARENA_INITIAL_BALANCE": "10"})
    client = arena.Recording()
    original = arena.size_buy
    remaining = iter([D("6")])

    def sizing(state, price, instrument, settings, spread_bps=ZERO, max_notional=None):
        try:
            return next(remaining)
        except StopIteration:
            raise arena.RiskRejected("текущий снимок не допускает покупку")

    monkeypatch.setattr(arena, "size_buy", sizing)
    with ExitStack() as stack:
        gpt = arena.Agent(stack, cfg, "gpt", False)
        gpt.provider = Stub("BUY")
        step((client, [gpt], cfg))
        assert not gpt.db.orders() and not gpt.db.executed_orders()
        assert gpt.report()["last_reason"] and "не допускает" in gpt.report()["last_reason"]
        # Когда оба снимка допускают, покупка исполняется.
        monkeypatch.setattr(arena, "size_buy", original)
        advance(client)
        step((client, [gpt], cfg))
        assert gpt.db.portfolio().btc > 0 and gpt.db.orders()[0]["status"] == "Filled"


@pytest.mark.parametrize("flag", ["ARENA_DISABLED_AGENTS", "ARENA_BLOCK_ENTRIES"])
def test_paid_switches_limit_calls_or_buys_and_preserve_exit(tmp_path, monkeypatch, flag):
    calls = []
    lab = real_lab(tmp_path, monkeypatch,
                   handlers(gpt=responder('{"action":"BUY"}', requests=calls)),
                   {flag: "1" if flag.endswith("ENTRIES") else "gpt"})
    with lab as (client, agents, cfg, stack):
        step((client, agents, cfg))
        gpt, deep = agents
        assert not gpt.db.orders() and deep.report()["requested"] == 1
        if flag.endswith("ENTRIES"):
            assert len(calls) == 1 and gpt.report()["last_reason"] == "entries blocked"
            assert json.loads(gpt.context)["buy_limit_usdt"] == "0"
            assert gpt.report()["api_known_usdt"] > 0
        else:
            assert calls == [] and gpt.report()["requested"] == 0
            assert gpt.report()["last_reason"] == "agent disabled"
