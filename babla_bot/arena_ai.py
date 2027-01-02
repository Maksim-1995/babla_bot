"""Trade contract, offline stubs and the OpenAI-compatible provider adapter."""

import hashlib
import json
import os
import re
from collections.abc import Callable
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlsplit

from .arena_budget import Budget
from .models import D, ZERO
from . import multi_context
from .prompts import load_prompt, prompt_sha256

VERSION = "spot-v1"
try:
    PROMPT = load_prompt(VERSION)
except (OSError, ValueError):
    # Reports and local stop supervision must survive a damaged installation.
    PROMPT = ""
PROMPT_SHA256 = hashlib.sha256(PROMPT.encode()).hexdigest()
CONTEXT_SCHEMA_VERSION = "context-v1"

# Mozg documents these values for reasoning_effort. Per-model availability is
# reported by GET /v1/models as `efforts`; only models in this conservative
# profile table are allowed to send reasoning_effort without an operator check.
MOZG_EFFORTS = {"none", "low", "medium", "high", "max"}
MOZG_MODEL_PROFILES = {
    "openai/gpt-6-luna": {
        "chat_completions": True,
        "max_tokens": True,
        "response_format": "json_object",
        "efforts": MOZG_EFFORTS,
    },
    "openai/gpt-6-sol": {
        "chat_completions": True,
        "max_tokens": True,
        "response_format": "json_object",
        "efforts": MOZG_EFFORTS,
    },
}

PROVIDER_ENDPOINTS = {
    "openai": {"https://api.openai.com/v1"},
    "deepseek": {"https://api.deepseek.com", "https://api.deepseek.com/v1"},
    "mozg": {"https://api.mozg.world/v1"},
}
APPROVED_MODELS = {
    "openai": {"gpt-6-luna": {"gpt-6-luna"}},
    "deepseek": {"deepseek-flash": {"deepseek-flash"}},
    "mozg": {
        "openai/gpt-6-luna": {"openai/gpt-6-luna"},
        "openai/gpt-6-sol": {"openai/gpt-6-sol"},
    },
}
_CONTEXT_KEYS = {
    "market", "cash_usdt", "btc", "equity_usdt", "entry",
    "buy_limit_usdt", "last_action", "fee_rate", "slippage_bps",
}
_MARKET_KEYS = {
    "symbol", "timestamp_ms", "bid", "ask", "price", "spread_bps",
    "closed_ms", "change_1h_pct", "hourly_ohlcv",
}
_ALLOWED_ACTIONS = {"BUY", "SELL", "HOLD"}


def code_revision():
    """Deterministic hash of the local execution and decision code."""
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for name in sorted(p.name for p in root.glob("*.py")):
        path = root / name
        if path.exists():
            digest.update(name.encode("utf-8") + b"\0" + path.read_bytes())
    return digest.hexdigest()


def validate_endpoint(provider, url):
    allowed = PROVIDER_ENDPOINTS.get(provider)
    if not allowed or not isinstance(url, str):
        raise ValueError("Неизвестный LLM-провайдер или endpoint")
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.username or parsed.password
            or parsed.query or parsed.fragment or url not in allowed):
        raise ValueError("Неподтверждённый endpoint: разрешены только официальные")
    return url


def validate_model(provider, model):
    models = APPROVED_MODELS.get(provider)
    if not models or model not in models:
        raise ValueError("Модель не входит в утверждённый профиль провайдера")
    return models[model]


def response_model_approved(provider, requested, returned):
    allowed = APPROVED_MODELS.get(provider, {}).get(requested)
    return isinstance(returned, str) and allowed is not None and returned in allowed


def mozg_request(model, tokens, reasoning_effort=None, response_format="json_object"):
    """Validate Mozg Chat Completions parameters before spending credits."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Модель Mozg не задана")
    if type(tokens) is not int or tokens < 1:
        raise ValueError("Некорректный max_tokens для Mozg")
    if reasoning_effort and reasoning_effort not in MOZG_EFFORTS:
        raise ValueError("reasoning_effort не поддерживается Mozg")
    profile = MOZG_MODEL_PROFILES.get(model)
    if profile is not None:
        if not profile.get("chat_completions") or not profile.get("max_tokens"):
            raise ValueError("Модель Mozg не поддерживает Chat Completions/max_tokens")
        if profile.get("response_format") != response_format:
            raise ValueError("Модель Mozg не поддерживает выбранный response_format")
        if reasoning_effort and reasoning_effort not in profile.get("efforts", set()):
            raise ValueError("Модель Mozg не поддерживает reasoning_effort=" + reasoning_effort)
    else:
        raise ValueError("Модель Mozg не входит в утверждённый профиль")
    params = {
        "model": model,
        "max_tokens": tokens,
        "response_format": {"type": response_format},
    }
    if reasoning_effort:
        params["reasoning_effort"] = reasoning_effort
    return params


def validate(raw):
    def unique(pairs):
        if len(pairs) != 1:
            raise ValueError
        return dict(pairs)

    if not isinstance(raw, str) or len(raw) > 256:
        raise ValueError("invalid response")
    value = json.loads(raw, object_pairs_hook=unique)
    if (not isinstance(value, dict) or not isinstance(value.get("action"), str)
            or value["action"] not in _ALLOWED_ACTIONS):
        raise ValueError("invalid action")
    return value["action"]


@dataclass(frozen=True)
class Reply:
    content: str
    inputs: int | None = None
    outputs: int | None = None
    cached: int | None = None
    reasoning: int | None = None
    response_model: str | None = None
    request_id: str | None = None
    credits_spent: Decimal | None = None
    credits_rounded: bool | None = None
    rejection: str | None = None
    http_error: int | None = None


@dataclass(frozen=True)
class Stub:
    action: str

    async def __call__(self, context):
        validate_context(context)
        raw = json.dumps({"action": self.action})
        return Reply(raw, len(PROMPT) + len(context), len(raw))


def _text(value, limit=256):
    if not isinstance(value, str) or not value or len(value) > limit:
        return None
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        return None
    lowered = value.lower()
    if ("sk-" in lowered or "mori_sk" in lowered or "bearer " in lowered
            or "secret" in lowered):
        return None
    return value


def parse_credits(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str) and not re.fullmatch(r"[0-9]{1,19}(?:[.]0{1,12})?", value):
        return None
    try:
        value = Decimal(str(value))
    except Exception:
        return None
    if not value.is_finite() or not 0 <= value < 2**63 or value != value.to_integral_value():
        return None
    return Decimal(int(value))


def safe_id(value, secrets=()):
    if not _text(value) or not re.fullmatch(r"[a-zA-Z0-9_./:-]+", value):
        return None
    if any(secret and secret.casefold() in value.casefold() for secret in secrets):
        return None
    return value


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate response field")
        result[key] = value
    return result


def _parse_decimal(value, *, positive=False, nonnegative=False):
    if not isinstance(value, str) or not value or len(value) > 100:
        raise ValueError("Некорректное число контекста")
    try:
        number = D(value)
    except Exception:
        raise ValueError("Некорректное число контекста") from None
    if not number.is_finite():
        raise ValueError("Некорректное число контекста")
    if positive and number <= ZERO:
        raise ValueError("Некорректное число контекста")
    if nonnegative and number < ZERO:
        raise ValueError("Некорректное число контекста")
    return number


def system_prompt(context):
    if isinstance(context, multi_context.ExperimentalBatch):
        return load_prompt(multi_context.EXPERIMENTAL)
    if isinstance(context, (multi_context.FlexBatch, multi_context.PromptTrialBatch)):
        return load_prompt(multi_context.FLEX)
    if isinstance(context, multi_context.Batch):
        return load_prompt(multi_context.HYBRID if isinstance(context, multi_context.HybridBatch)
                           else multi_context.VERSION)
    return PROMPT


def messages(context):
    return [{"role": "system", "content": system_prompt(context)}, {"role": "user", "content": context}]


def input_bound(context):
    return len((system_prompt(context) + context).encode("utf-8")) + 64


def schema_digest():
    keys = [sorted(_CONTEXT_KEYS), sorted(_MARKET_KEYS), sorted(_ALLOWED_ACTIONS)]
    return hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()


def validate_context(context):
    """Closed, explicit schema for every model request; no free-form text."""
    if isinstance(context, multi_context.Batch):
        return multi_context.validate(context)
    if not isinstance(context, str) or len(context) > 512_000:
        raise ValueError("Некорректный контекст")
    try:
        value = json.loads(context, object_pairs_hook=_unique_fields)
    except Exception:
        raise ValueError("Некорректный JSON контекста") from None
    if not isinstance(value, dict) or set(value) != _CONTEXT_KEYS:
        raise ValueError("Нарушена закрытая схема контекста")
    market = value["market"]
    if not isinstance(market, dict) or set(market) != _MARKET_KEYS:
        raise ValueError("Нарушена схема рыночного контекста")
    if market["symbol"] != "BTCUSDT":
        raise ValueError("Недопустимый символ в контексте")
    for key in ("timestamp_ms", "closed_ms"):
        if type(market[key]) is not int or market[key] < 0:
            raise ValueError("Некорректное время в контексте")
    bid = _parse_decimal(market["bid"], positive=True)
    ask = _parse_decimal(market["ask"], positive=True)
    if ask < bid:
        raise ValueError("Некорректный стакан в контексте")
    _parse_decimal(market["price"], positive=True)
    _parse_decimal(market["spread_bps"], nonnegative=True)
    _parse_decimal(market["change_1h_pct"])
    rows = market["hourly_ohlcv"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Некорректный список свечей в контексте")
    for row in rows:
        if not isinstance(row, list) or len(row) != 6 or type(row[0]) is not int:
            raise ValueError("Некорректная свеча в контексте")
        for cell in row[1:5]:
            _parse_decimal(cell, positive=True)
        _parse_decimal(row[5], nonnegative=True)
    _parse_decimal(value["cash_usdt"], nonnegative=True)
    _parse_decimal(value["btc"], nonnegative=True)
    _parse_decimal(value["equity_usdt"], nonnegative=True)
    if value["entry"] is not None:
        _parse_decimal(value["entry"], positive=True)
    _parse_decimal(value["buy_limit_usdt"], nonnegative=True)
    _parse_decimal(value["fee_rate"], positive=True)
    _parse_decimal(value["slippage_bps"], positive=True)
    if value["last_action"] is not None and (not isinstance(value["last_action"], str)
            or value["last_action"] not in _ALLOWED_ACTIONS):
        raise ValueError("Недопустимый last_action в контексте")
    return value


def _usage_value(usage, name):
    if isinstance(usage, dict):
        return usage.get(name)
    return getattr(usage, name, None)


def _normalize_usage(usage, context, tokens):
    """Return validated (inputs, outputs, cached, reasoning); invalid -> all None."""
    if not isinstance(usage, dict):
        return None, None, None, None
    inputs = _usage_value(usage, "prompt_tokens")
    outputs = _usage_value(usage, "completion_tokens")
    total = _usage_value(usage, "total_tokens")
    if any(type(n) is not int or n < 0 or n >= 2**63 for n in (inputs, outputs, total)):
        return None, None, None, None
    if inputs == 0 or total != inputs + outputs:
        return None, None, None, None
    max_input = input_bound(context)
    if inputs > max_input or outputs > tokens:
        return None, None, None, None
    details = _usage_value(usage, "prompt_tokens_details")
    cdetails = _usage_value(usage, "completion_tokens_details")
    if any(item is not None and not isinstance(item, dict) for item in (details, cdetails)):
        return None, None, None, None
    cached = _usage_value(details, "cached_tokens")
    hit = _usage_value(usage, "prompt_cache_hit_tokens")
    miss = _usage_value(usage, "prompt_cache_miss_tokens")
    reasoning = _usage_value(cdetails, "reasoning_tokens")
    for value, limit in ((cached, inputs), (hit, inputs), (miss, inputs), (reasoning, outputs)):
        if value is not None and (type(value) is not int or not 0 <= value <= limit):
            return None, None, None, None
    if cached is None:
        cached = hit
    if cached is not None and hit is not None and cached != hit:
        return None, None, None, None
    if miss is not None and cached is not None and cached + miss != inputs:
        return None, None, None, None
    for field, expected in (("input_tokens", inputs), ("output_tokens", outputs)):
        value = _usage_value(usage, field)
        if value is not None and (type(value) is not int or value != expected):
            return None, None, None, None
    return inputs, outputs, cached, reasoning


@contextmanager
def _sdk_env_guard():
    """Isolate SDK client construction from executor and provider environment."""
    prefixes = ("OPENAI_", "DEEPSEEK_", "MOZG_", "ARENA_", "BYBIT_", "BOT_")
    saved = {}
    for key in list(os.environ):
        if key.startswith(prefixes):
            saved[key] = os.environ.pop(key)
    try:
        yield
    finally:
        os.environ.update(saved)


@dataclass(frozen=True)
class Provider:
    name: str
    model: str
    url: str
    key: str = field(repr=False)
    timeout: float = 12.0
    tokens: int = 64
    thinking: str = "disabled"
    reasoning_effort: str | None = None
    allow_network: bool = False
    reservation: str | None = None
    multi_demo: bool = False
    transport: object | None = field(default=None, repr=False, compare=False)
    on_dispatch: Callable[[], None] | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_env(cls, name, env):
        prefix = name.upper()
        return cls(name, env[prefix + "_MODEL"], env[prefix + "_BASE_URL"],
                   env[prefix + "_API_KEY"])

    async def __call__(self, context):
        validate_context(context)
        if not PROMPT or prompt_sha256(VERSION) != PROMPT_SHA256:
            raise ValueError("Недостоверный промпт")
        return await self.complete(context, self.timeout, self.tokens)

    async def complete(self, context, timeout, tokens, *, mock_transport=None):
        import httpx2
        from openai import APIStatusError, AsyncOpenAI

        if isinstance(context, multi_context.Batch):
            if not self.multi_demo or self.name not in ("deepseek", "mozg"):
                raise PermissionError("Требуется пакетный профиль Demo")
            validate_context(context)
        elif self.multi_demo:
            raise ValueError("Требуется пакетный контекст")
        if self.name not in {"openai", "deepseek", "mozg"}:
            raise ValueError("Неизвестный LLM-провайдер")
        if type(tokens) is not int or tokens < 1:
            raise ValueError("Некорректный лимит вывода")
        if mock_transport is not None:
            if type(mock_transport) is not httpx2.MockTransport:
                raise PermissionError("Платные запросы отключены")
            transport = mock_transport
        elif self.transport is not None:
            if type(self.transport) is not httpx2.MockTransport:
                raise PermissionError("Платные запросы отключены")
            transport = self.transport
        elif self.allow_network:
            # Network access is authorised only together with the approved
            # endpoint and exact model profile, in this single place.
            validate_context(context)
            validate_endpoint(self.name, self.url)
            validate_model(self.name, self.model)
            if not self.reservation or tokens != self.tokens:
                raise PermissionError("Требуется резерв расходов")
            budget = Budget()
            with closing(budget.db):
                budget.claim(self.reservation, hashlib.sha256(self.key.encode()).hexdigest(),
                             self.name, self.model)
            transport = None
        else:
            raise PermissionError("Платные запросы отключены")

        if self.name == "mozg":
            params = mozg_request(self.model, tokens, self.reasoning_effort)
            params["messages"] = messages(context)
        elif self.name == "openai":
            params = {
                "model": self.model,
                "messages": messages(context),
                "max_completion_tokens": tokens,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "trade_decision",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "action": {"type": "string", "enum": ["BUY", "SELL", "HOLD"]}
                            },
                            "required": ["action"],
                            "additionalProperties": False,
                        },
                    },
                },
            }
            if self.reasoning_effort:
                params["reasoning_effort"] = self.reasoning_effort
        else:
            params = {
                "model": self.model,
                "messages": messages(context),
                "max_tokens": tokens,
                "response_format": {"type": "json_object"},
                "extra_body": {"thinking": {"type": self.thinking}},
            }
            if self.thinking == "enabled" and self.reasoning_effort:
                params["reasoning_effort"] = self.reasoning_effort

        async def dispatch(request):
            if self.on_dispatch:
                self.on_dispatch()

        async def filter_response(response):
            # The SDK debug logger reads this header before returning a response.
            if not safe_id(response.headers.get("x-request-id"), (self.key,)):
                response.headers.pop("x-request-id", None)

        http_client = httpx2.AsyncClient(transport=transport, trust_env=False,
                                         follow_redirects=False,
                                         event_hooks={"request": [dispatch], "response": [filter_response]})
        with _sdk_env_guard():
            client = AsyncOpenAI(api_key=self.key, base_url=self.url, timeout=timeout,
                                 max_retries=0, http_client=http_client)
        http_error = None
        async with client:
            try:
                raw = await client.chat.completions.with_raw_response.create(**params)
            except APIStatusError as exc:
                if not self.reservation:
                    raise
                # An HTTP failure can still carry billable usage.
                raw = exc.response
                http_error = exc.status_code
        # Preserve original field types and prefer the HTTP request ID over body metadata.
        request_id = safe_id(raw.headers.get("x-request-id"), (self.key,))
        try:
            response = json.loads(raw.content, object_pairs_hook=_unique_fields)
        except (ValueError, RecursionError):
            return Reply("", request_id=request_id, rejection="invalid envelope", http_error=http_error)
        if not isinstance(response, dict):
            return Reply("", request_id=request_id, rejection="invalid envelope", http_error=http_error)
        if request_id is None:
            request_id = safe_id(response.get("request_id"), (self.key,))
        response_model = safe_id(response.get("model"), (self.key,))
        choices = response.get("choices")
        choice = choices[0] if isinstance(choices, list) and len(choices) == 1 else None
        choice = choice if isinstance(choice, dict) else {}
        message = choice.get("message")
        message = message if isinstance(message, dict) else {}
        valid = (
            choice.get("index") == 0 and type(choice.get("index")) is int
            and choice.get("finish_reason") == "stop"
            and message.get("role") == "assistant"
        )
        extra = response.get("mozg")
        metadata = [response, choice, message]
        rejection = None
        if isinstance(extra, dict):
            metadata.append(extra)
        elif extra is not None:
            rejection = "conflicting metadata"
        if response.get("object") != "chat.completion" or response.get("n", 1) != 1:
            rejection = "conflicting metadata"
        for item in metadata:
            if (item.get("model", response_model) != response_model
                    or item.get("requested_model", self.model) != self.model
                    or item.get("response_model", response_model) != response_model
                    or item.get("provider", self.name) != self.name
                    or item.get("request_id", request_id) != request_id):
                rejection = "conflicting metadata"
        if any(item.get("error") is not None or item.get("refusal") not in (None, "")
               or item.get("tool_calls") not in (None, []) or item.get("function_call") is not None
               for item in metadata):
            valid = False
        content = message.get("content") if valid else ""
        usage = response.get("usage")
        inputs, outputs, cached, reasoning = _normalize_usage(usage, context, tokens)
        credits = None
        if self.name == "mozg" and isinstance(extra, dict):
            credits = parse_credits(extra.get("credits_spent"))
        return Reply(content if isinstance(content, str) else "", inputs, outputs,
                     cached, reasoning, response_model=response_model, request_id=request_id,
                     credits_spent=credits, credits_rounded=True if credits is not None else None,
                     rejection=rejection, http_error=http_error)
