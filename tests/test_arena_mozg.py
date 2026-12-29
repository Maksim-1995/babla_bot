import json
from contextlib import ExitStack, contextmanager
from dataclasses import replace

import httpx2
import pytest

from babla_bot import arena
from babla_bot.arena_ai import Provider, Reply
from babla_bot.cli import main
from babla_bot.models import D
from tests.test_arena import advance, step


def real_env(**overrides):
    env = {
        "ARENA_PROVIDER_MODE": "real",
        "ARENA_CONFIRM_PAID_LLM": arena.PAID_CONFIRMATION,
        "ARENA_EXPERIMENT_ID": "mozg1",
        "ARENA_USD_USDT_RATE": "1",
        "ARENA_GPT_PROVIDER": "mozg",
        "MOZG_API_KEY": "mori_sk-test-mozg-SECRET",
        "MOZG_BASE_URL": "https://api.mozg.world/v1",
        "MOZG_MODEL": "openai/gpt-6-luna",
        "DEEPSEEK_API_KEY": "sk-test-deepseek-SECRET",
        "DEEPSEEK_BASE_URL": "https://api.deepseek.com",
        "DEEPSEEK_MODEL": "deepseek-flash",
        "ARENA_GPT_DAILY_REQUESTS": "24",
        "ARENA_GPT_MAX_OUTPUT_TOKENS": "64",
        "ARENA_GPT_REASONING_EFFORT": "none",
        "ARENA_DEEPSEEK_INPUT_USD_PER_M": "0.30",
        "ARENA_DEEPSEEK_OUTPUT_USD_PER_M": "1.20",
        "ARENA_DEEPSEEK_CACHED_INPUT_USD_PER_M": "0.006",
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


def usage(prompt=1000, completion=32, cached=0):
    value = {"prompt_tokens": prompt, "completion_tokens": completion,
             "total_tokens": prompt + completion}
    if cached is not None:
        value["prompt_tokens_details"] = {"cached_tokens": cached}
    return value


def completion(content='{"action":"HOLD"}', *, model="openai/gpt-6-luna",
               usage_value="default", mozg="default"):
    payload = {
        "id": "id", "model": model, "created": 1, "object": "chat.completion",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": content}}],
    }
    if usage_value == "default":
        payload["usage"] = usage()
    elif usage_value is not None:
        payload["usage"] = usage_value
    if mozg == "default":
        payload["mozg"] = {"credits_spent": 7, "model": model}
    elif mozg is not None:
        payload["mozg"] = mozg
    return payload


def responder(content='{"action":"HOLD"}', *, status=200, model="openai/gpt-6-luna",
              usage_value="default", mozg="default", requests=None, urls=None,
              headers=None):
    def handler(request):
        if requests is not None:
            requests.append(json.loads(request.content))
        if urls is not None:
            urls.append((str(request.url), str(request.headers.get("authorization"))))
        if status != 200:
            return httpx2.Response(status, headers=headers or {}, json={
                "error": {"message": "secret body sk-test-not-in-log",
                          "type": "api_error", "code": "fixture"}})
        return httpx2.Response(
            status, headers=headers or {},
            json=completion(content, model=model, usage_value=usage_value, mozg=mozg))

    return handler


def transport(handler):
    return httpx2.MockTransport(handler)


def make_config(env_overrides=None):
    return arena.Config(real_env(**(env_overrides or {})))


@contextmanager
def real_lab(tmp_path, monkeypatch, handlers, env_overrides=None):
    monkeypatch.chdir(tmp_path)
    for key in list(arena.os.environ):
        if key.startswith(("ARENA_", "MOZG_", "OPENAI_", "DEEPSEEK_")):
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
        "deepseek": deepseek or responder('{"action":"HOLD"}', model="deepseek-flash",
                                          mozg=None),
    }


def test_mozg_config_uses_existing_openai_sdk_contract_and_isolates_provider():
    cfg = make_config({
        "ARENA_GPT_INPUT_USD_PER_M": "0.10",
        "ARENA_GPT_OUTPUT_USD_PER_M": "0.50",
        "ARENA_GPT_CACHED_INPUT_USD_PER_M": "0.01",
        "ARENA_GPT_MONTHLY_USDT": "1",
    })
    gpt, deep = cfg.providers["gpt"], cfg.providers["deepseek"]
    assert isinstance(gpt, Provider) and isinstance(deep, Provider)
    assert (gpt.name, gpt.model, gpt.url, gpt.tokens, gpt.reasoning_effort) == (
        "mozg", "openai/gpt-6-luna", "https://api.mozg.world/v1", 64, "none")
    assert (deep.name, deep.model, deep.url) == (
        "deepseek", "deepseek-flash", "https://api.deepseek.com")
    assert cfg.real["gpt"].provider == "mozg"
    assert cfg.real["gpt"].monthly is None
    assert cfg.real["gpt"].input is None
    assert cfg.real["deepseek"].monthly == D("1")
    assert "SECRET" not in repr(gpt) and "SECRET" not in repr(deep)


@pytest.mark.parametrize("key", [
    "MOZG_API_KEY", "MOZG_MODEL", "MOZG_BASE_URL", "ARENA_GPT_DAILY_REQUESTS",
    "DEEPSEEK_API_KEY", "ARENA_DEEPSEEK_MONTHLY_USDT", "ARENA_USD_USDT_RATE",
])
def test_mozg_real_requires_explicit_parameters(key):
    env = real_env()
    env.pop(key)
    with pytest.raises(ValueError, match="требуются|требуется|ARENA_"):
        arena.Config(env)


@pytest.mark.parametrize("url_key,value", [
    ("MOZG_BASE_URL", "https://evil.example/v1"),
    ("MOZG_BASE_URL", "http://api.mozg.world/v1"),
    ("MOZG_BASE_URL", "https://user@api.mozg.world/v1"),
    ("MOZG_BASE_URL", "https://api.mozg.world/v1?x=1"),
    ("MOZG_BASE_URL", "https://api.mozg.world.evil.test/v1"),
    ("MOZG_BASE_URL", "https://api.mozg.world/v2"),
])
def test_mozg_endpoint_allowlist(url_key, value):
    with pytest.raises(ValueError, match="endpoint"):
        arena.Config(real_env(**{url_key: value}))


def test_mozg_provider_and_effort_validation():
    with pytest.raises(ValueError, match="ARENA_GPT_PROVIDER"):
        arena.Config(real_env(ARENA_GPT_PROVIDER="unknown"))
    with pytest.raises(ValueError, match="reasoning_effort|не поддерживает"):
        arena.Config(real_env(ARENA_GPT_REASONING_EFFORT="minimal"))
    with pytest.raises(ValueError, match="stub-"):
        arena.Config(real_env(MOZG_MODEL="stub-BUY"))


def test_mozg_base_url_model_payload_metadata_and_separate_credits(tmp_path, monkeypatch):
    mozg_requests, mozg_urls, deep_requests = [], [], []
    lab = real_lab(
        tmp_path, monkeypatch,
        handlers(
            responder('{"action":"HOLD"}', requests=mozg_requests, urls=mozg_urls,
                      headers={"X-Request-Id": "req-mozg-1"},
                      usage_value=usage(1000, 32, cached=200),
                      mozg={"credits_spent": 7, "extra": {"k": "v"}}),
            responder('{"action":"HOLD"}', model="deepseek-flash", mozg=None,
                      requests=deep_requests, headers={"X-Request-Id": "req-deep-1"}),
        ),
    )
    with lab as (client, agents, cfg, stack):
        step((client, agents, cfg))
        gpt, deep = agents
        assert mozg_urls == [(
            "https://api.mozg.world/v1/chat/completions",
            "Bearer mori_sk-test-mozg-SECRET")]
        request = mozg_requests[0]
        assert request["model"] == "openai/gpt-6-luna"
        assert request["max_tokens"] == 64
        assert request["reasoning_effort"] == "none"
        assert request["response_format"] == {"type": "json_object"}
        assert "thinking" not in request
        assert deep_requests[0]["model"] == "deepseek-flash"
        assert deep_requests[0]["max_tokens"] == 64
        assert deep_requests[0]["response_format"] == {"type": "json_object"}
        assert deep_requests[0]["thinking"] == {"type": "disabled"}

        row = gpt.sql.execute("SELECT * FROM decisions").fetchone()
        assert row["action"] == "HOLD" and row["inputs"] == 1000 and row["outputs"] == 32
        assert row["cached"] == 200 and row["cost"] is None
        assert row["credits_spent"] == "7" and row["credits_rounded"] == 1
        assert row["response_model"] == "openai/gpt-6-luna"
        assert row["request_id"] == "req-mozg-1"
        assert json.loads(row["provider_data"]) == {
            "credits_spent": 7}
        assert "extra" not in row["provider_data"]
        tariff = json.loads(row["tariff"])
        assert tariff["source"] == "mozg" and tariff["currency"] == "credits"
        assert tariff["credits_reported"] == "rounded_up"
        assert tariff["usd_equivalent"] is None
        assert "input" not in tariff and "output" not in tariff

        report = gpt.report()
        assert report["provider"] == "MOZG"
        assert report["provider_mode"] == "real"
        assert report["tariff_currency"] == "credits"
        assert report["model"] == "openai/gpt-6-luna"
        assert report["response_model"] == "openai/gpt-6-luna"
        assert report["last_request_id"] == "req-mozg-1"
        assert report["credits_spent_reported_ceil"] == D("7")
        assert report["credits_rounded_up"] is True
        assert report["unknown_credits_calls"] == 0
        assert report["unknown_cost_calls"] == 0
        assert report["api_known_usdt"] is None
        assert report["after_known_usdt"] is None
        assert D(deep.report()["api_known_usdt"]) > 0
        assert deep.report()["tariff_currency"] == "USD"


@pytest.mark.parametrize("model", ["openai/gpt-6-luna", "openai/gpt-6-sol"])
def test_mozg_model_selection_and_reasoning_effort(tmp_path, monkeypatch, model):
    requests, urls = [], []
    lab = real_lab(
        tmp_path, monkeypatch,
        handlers(responder('{"action":"HOLD"}', model=model, requests=requests,
                           urls=urls)),
        env_overrides={"MOZG_MODEL": model},
    )
    with lab as (client, agents, cfg, stack):
        step((client, agents, cfg))
        assert requests[0]["model"] == model
        assert requests[0]["max_tokens"] == 64
        assert requests[0]["reasoning_effort"] == "none"
        assert agents[0].report()["model"] == model


@pytest.mark.parametrize("mozg", [None, {}, {"credits_spent": None},
                                  {"credits_spent": -1}, {"credits_spent": "bad"}])
def test_mozg_missing_or_invalid_credits_is_unknown_not_zero(tmp_path, monkeypatch, mozg):
    requests = []
    lab = real_lab(tmp_path, monkeypatch, handlers(
        responder('{"action":"HOLD"}', mozg=mozg, requests=requests)))
    with lab as (client, agents, cfg, stack):
        step((client, agents, cfg))
        gpt = agents[0]
        row = gpt.sql.execute("SELECT * FROM decisions").fetchone()
        assert row["action"] == "HOLD"
        assert row["credits_spent"] is None and row["credits_rounded"] is None
        report = gpt.report()
        assert report["unknown_credits_calls"] == 1
        assert report["unknown_cost_calls"] == 1
        assert report["credits_spent_reported_ceil"] is None
        assert report["api_known_usdt"] is None
        assert len(requests) == 1
        advance(client)
        step((client, agents, cfg))
        assert len(requests) == 1
        assert gpt.report()["last_reason"] == "unknown credits"
        assert gpt.report()["requested"] == 1


@pytest.mark.parametrize("status", [401, 402, 403, 429, 500, 502, 503])
def test_mozg_http_errors_no_retry_other_agent_continues_and_no_secrets(
        tmp_path, monkeypatch, caplog, status):
    requests = []
    lab = real_lab(tmp_path, monkeypatch, handlers(
        responder(status=status, requests=requests,
                  headers={"X-Request-Id": f"req-err-{status}"}),
        responder('{"action":"HOLD"}', model="deepseek-flash", mozg=None),
    ))
    with caplog.at_level("DEBUG"):
        with lab as (client, agents, cfg, stack):
            step((client, agents, cfg))
            gpt, deep = agents
            assert len(requests) == 1
            assert gpt.report()["last_reason"] == f"provider:{status}"
            assert gpt.report()["provider_errors"] == 1
            assert gpt.report()["unknown_credits_calls"] == 1
            assert gpt.report()["unknown_cost_calls"] == 1
            assert gpt.sql.execute(
                "SELECT request_id FROM decisions").fetchone()[0] == f"req-err-{status}"
            assert not gpt.db.orders()
            assert deep.report()["last_reason"] == "held"
            assert deep.report()["requested"] == 1
            payload = json.dumps(gpt.report(), default=str)
            assert "SECRET" not in payload
            assert "mori_sk-test-mozg-SECRET" not in payload
            assert "sk-test-not-in-log" not in payload
    assert "SECRET" not in caplog.text
    assert "mori_sk-test-mozg-SECRET" not in caplog.text
    assert "sk-test-not-in-log" not in caplog.text


def test_mozg_timeout_has_no_retry_and_blocks_next_request(tmp_path, monkeypatch):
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
        assert gpt.report()["unknown_credits_calls"] == 1
        assert not gpt.db.orders()
        advance(client)
        step((client, agents, cfg))
        assert len(calls) == 1
        assert gpt.report()["last_reason"] == "unknown credits"


def test_mozg_daily_limit_still_checked_before_request(tmp_path, monkeypatch):
    requests = []
    lab = real_lab(
        tmp_path, monkeypatch,
        handlers(responder('{"action":"HOLD"}', requests=requests)),
        env_overrides={"ARENA_GPT_DAILY_REQUESTS": "1"},
    )
    with lab as (client, agents, cfg, stack):
        step((client, agents, cfg))
        assert len(requests) == 1
        advance(client)
        step((client, agents, cfg))
        assert len(requests) == 1
        assert agents[0].report()["last_reason"] == "daily limit"


def test_mozg_reuses_no_stub_experiment_and_keeps_paper_executor(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in list(arena.os.environ):
        if key.startswith(("ARENA_", "MOZG_", "OPENAI_", "DEEPSEEK_")):
            monkeypatch.delenv(key)
    with ExitStack() as stack:
        stub_cfg = arena.Config({"ARENA_EXPERIMENT_ID": "shared"})
        arena.Agent(stack, stub_cfg, "gpt", False)
    cfg = make_config({"ARENA_EXPERIMENT_ID": "shared"})
    with ExitStack() as stack:
        with pytest.raises(ValueError, match="другому API-аккаунту"):
            arena.Agent(stack, cfg, "gpt", False)
    assert arena.PaperExecutor is not None
    assert not hasattr(arena, "Executor")


def test_mozg_run_merges_mozg_env_and_uses_only_paper(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in list(arena.os.environ):
        if key.startswith(("ARENA_", "MOZG_", "OPENAI_", "DEEPSEEK_")):
            monkeypatch.delenv(key)
    dots = real_env()
    dots.pop("MOZG_API_KEY")
    monkeypatch.setattr(arena, "dotenv_values", lambda *args, **kwargs: dots)
    monkeypatch.setenv("MOZG_API_KEY", "mori_sk-process-env-SECRET")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-used")
    monkeypatch.setenv("BYBIT_LIVE_API_KEY", "must-not-be-used")
    seen = {}

    class FakeProvider:
        def __init__(self, name, model, url, key, **kwargs):
            seen[name] = (model, url, key)
            self.name = name
            self.model = model

        async def __call__(self, context):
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
    assert seen["mozg"] == (
        "openai/gpt-6-luna", "https://api.mozg.world/v1", "mori_sk-process-env-SECRET")
    assert set(seen) == {"mozg", "deepseek"}


@pytest.mark.parametrize("charge", [None, False, "NaN", "Infinity", -1, 0.5])
def test_mozg_unverified_buy_blocks_other_experiment(tmp_path, monkeypatch, charge):
    calls = []
    with real_lab(tmp_path, monkeypatch, handlers(responder(
            '{"action":"BUY"}', mozg={"credits_spent": charge}, requests=calls))) as (
            client, agents, cfg, stack):
        gpt = agents[0]
        step((client, agents, cfg))
        assert not gpt.db.orders() and gpt.report()["last_reason"] == "unknown credits"
        other = make_config({"ARENA_EXPERIMENT_ID": "second"})
        other.providers["gpt"] = gpt.provider
        public = arena.Agent(stack, other, "gpt", True)
        step((client, [public], other))
        assert public.report()["last_reason"] == "unknown credits" and len(calls) == 1


def test_mozg_invalid_usage_keeps_rounded_credits(tmp_path, monkeypatch):
    with real_lab(tmp_path, monkeypatch, handlers(responder(
            '{"action":"BUY"}', usage_value=None))) as (client, agents, cfg, stack):
        step((client, agents, cfg))
        gpt = agents[0]
        assert not gpt.db.orders() and gpt.report()["last_reason"] == "invalid usage"
        assert gpt.report()["credits_spent_reported_ceil"] == 7
        assert gpt.report()["api_known_usdt"] is None


def test_mozg_rounded_charge_and_shared_daily_limit(tmp_path, monkeypatch):
    calls = []
    with real_lab(tmp_path, monkeypatch, handlers(responder(
            '{"action":"BUY"}', model="unapproved", requests=calls)),
            {"ARENA_GPT_DAILY_REQUESTS": "1"}) as (client, agents, cfg, stack):
        gpt = agents[0]
        step((client, agents, cfg))
        assert not gpt.db.orders()
        other = make_config({"ARENA_EXPERIMENT_ID": "second"})
        other.providers["gpt"] = gpt.provider
        public = arena.Agent(stack, other, "gpt", True)
        step((client, [public], other))
        assert len(calls) == 1 and public.report()["last_reason"] == "daily limit"
        budget = arena.arena_budget.Budget()
        try:
            row = budget.db.execute("SELECT * FROM calls WHERE unit='credits'").fetchone()
            assert row["maximum"] is None and row["monthly"] is None
            assert row["reported"] == "7"
        finally:
            budget.db.close()
