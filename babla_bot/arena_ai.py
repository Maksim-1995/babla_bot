"""Trade contract, offline stubs and the OpenAI-compatible provider adapter."""

import hashlib
import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlsplit

from .models import D, ZERO
from .prompts import load_prompt, prompt_sha256

VERSION = "spot-v1"
PROMPT = load_prompt(VERSION)
PROMPT_SHA256 = prompt_sha256(VERSION)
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
_SAFE_KEY = re.compile(r"[A-Za-z0-9_.-]{1,64}$")
_SECRET_KEY_MARKERS = (
    "secret", "api_key", "apikey", "token", "authorization", "password",
    "cookie", "credential", "header", "prompt", "content", "message",
)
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
    for name in ("arena.py", "arena_ai.py", "execution.py", "risk.py", "storage.py"):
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
    if not isinstance(value, dict) or value.get("action") not in _ALLOWED_ACTIONS:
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
    provider_data: str | None = None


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


def _credits(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        value = Decimal(str(value))
    except Exception:
        return None
    if not value.is_finite() or value < 0:
        return None
    return value


def _safe_metadata(value, *, secret_values=(), depth=0):
    if depth > 4:
        return None
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value if abs(value) < 2**63 else None
    if isinstance(value, float):
        return value if value == value and value not in (float("inf"), float("-inf")) else None
    if isinstance(value, Decimal):
        return str(value) if value.is_finite() else None
    if isinstance(value, str):
        if len(value) > 1024 or any(ord(c) < 32 or ord(c) == 127 for c in value):
            return None
        lowered = value.lower()
        if ("sk-" in lowered or "mori_sk" in lowered or "bearer " in lowered
                or "secret" in lowered):
            return None
        if any(secret and secret in value for secret in secret_values):
            return None
        return value
    if isinstance(value, list):
        if len(value) > 16:
            return None
        result = []
        for item in value[:16]:
            clean = _safe_metadata(item, secret_values=secret_values, depth=depth + 1)
            if clean is not None:
                result.append(clean)
        return result
    if isinstance(value, dict):
        if len(value) > 32:
            return None
        result = {}
        for key, item in value.items():
            if not isinstance(key, str) or not _SAFE_KEY.fullmatch(key):
                continue
            lowered = key.lower()
            if key != "credits_spent" and any(marker in lowered for marker in _SECRET_KEY_MARKERS):
                continue
            clean = _safe_metadata(item, secret_values=secret_values, depth=depth + 1)
            if clean is not None:
                result[key] = clean
        return result
    return None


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


def validate_context(context):
    """Closed, explicit schema for every model request; no free-form text."""
    if not isinstance(context, str) or len(context) > 512_000:
        raise ValueError("Некорректный контекст")
    try:
        value = json.loads(context)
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
    if value["last_action"] is not None and value["last_action"] not in _ALLOWED_ACTIONS:
        raise ValueError("Недопустимый last_action в контексте")
    return value


def _usage_value(usage, name):
    if isinstance(usage, dict):
        return usage.get(name)
    return getattr(usage, name, None)


def _normalize_usage(usage, context, tokens):
    """Return validated (inputs, outputs, cached, reasoning); invalid -> all None."""
    if usage is None:
        return None, None, None, None
    inputs = _usage_value(usage, "prompt_tokens")
    outputs = _usage_value(usage, "completion_tokens")
    total = _usage_value(usage, "total_tokens")
    if any(type(n) is not int or n < 0 or n >= 2**63 for n in (inputs, outputs, total)):
        return None, None, None, None
    if total != inputs + outputs:
        return None, None, None, None
    max_input = len((PROMPT + context).encode("utf-8")) + 64
    if inputs > max_input or outputs > tokens:
        return None, None, None, None
    details = _usage_value(usage, "prompt_tokens_details")
    cached = getattr(details, "cached_tokens", None) if details is not None else None
    if cached is None and not isinstance(details, dict):
        cached = getattr(usage, "prompt_cache_hit_tokens", None)
    elif isinstance(details, dict):
        cached = details.get("cached_tokens")
    if cached is None:
        cached = getattr(usage, "prompt_cache_hit_tokens", None)
    if cached is not None and (type(cached) is not int or cached < 0 or cached > inputs):
        return None, None, None, None
    cdetails = _usage_value(usage, "completion_tokens_details")
    reasoning = getattr(cdetails, "reasoning_tokens", None) if cdetails is not None else None
    if isinstance(cdetails, dict):
        reasoning = cdetails.get("reasoning_tokens")
    if reasoning is not None and (
            type(reasoning) is not int or reasoning < 0 or reasoning > outputs):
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
    transport: object | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_env(cls, name, env):
        prefix = name.upper()
        return cls(name, env[prefix + "_MODEL"], env[prefix + "_BASE_URL"],
                   env[prefix + "_API_KEY"])

    async def __call__(self, context):
        validate_context(context)
        return await self.complete(context, self.timeout, self.tokens)

    async def complete(self, context, timeout, tokens, *, mock_transport=None):
        import httpx2
        from openai import AsyncOpenAI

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
            transport = None
        else:
            raise PermissionError("Платные запросы отключены")

        if self.name == "mozg":
            params = mozg_request(self.model, tokens, self.reasoning_effort)
            params["messages"] = [{"role": "system", "content": PROMPT},
                                  {"role": "user", "content": context}]
        elif self.name == "openai":
            params = {
                "model": self.model,
                "messages": [{"role": "system", "content": PROMPT},
                             {"role": "user", "content": context}],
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
                "messages": [{"role": "system", "content": PROMPT},
                             {"role": "user", "content": context}],
                "max_tokens": tokens,
                "response_format": {"type": "json_object"},
                "extra_body": {"thinking": {"type": self.thinking}},
            }
            if self.thinking == "enabled" and self.reasoning_effort:
                params["reasoning_effort"] = self.reasoning_effort

        http_client = httpx2.AsyncClient(transport=transport, trust_env=False)
        with _sdk_env_guard():
            client = AsyncOpenAI(api_key=self.key, base_url=self.url, timeout=timeout,
                                 max_retries=0, http_client=http_client)
        async with client:
            response = await client.chat.completions.create(**params)
        choices = getattr(response, "choices", None)
        choice = choices[0] if isinstance(choices, (list, tuple)) and len(choices) == 1 else None
        message = getattr(choice, "message", None) if choice is not None else None
        valid_choice = (
            choice is not None
            and getattr(choice, "finish_reason", None) == "stop"
            and message is not None
            and getattr(message, "refusal", None) in (None, "")
            and getattr(message, "tool_calls", None) in (None, [])
        )
        content = getattr(message, "content", "") if valid_choice else ""
        if not isinstance(content, str):
            content = ""
        usage = getattr(response, "usage", None)
        inputs, outputs, cached, reasoning = _normalize_usage(usage, context, tokens)
        response_model = _text(getattr(response, "model", None))
        request_id = _text(getattr(response, "_request_id", None))
        if self.name != "mozg":
            return Reply(content, inputs, outputs, cached, reasoning,
                         response_model=response_model, request_id=request_id)

        extra = getattr(response, "mozg", None)
        if extra is None:
            model_extra = getattr(response, "model_extra", None)
            if isinstance(model_extra, dict):
                extra = model_extra.get("mozg")
        provider_data = None
        credits_spent = None
        credits_rounded = None
        if isinstance(extra, dict):
            credits_raw = extra.get("credits_spent")
            credits_spent = _credits(credits_raw)
            if credits_spent is not None:
                credits_rounded = True
            clean = _safe_metadata(extra, secret_values=(self.key,))
            if isinstance(clean, dict) and clean:
                try:
                    serialized = json.dumps(clean, ensure_ascii=False, default=str,
                                            separators=(",", ":"))
                    if len(serialized) <= 16384:
                        provider_data = serialized
                except (TypeError, ValueError):
                    provider_data = None
        return Reply(content, inputs, outputs, cached, reasoning,
                     response_model=response_model, request_id=request_id,
                     credits_spent=credits_spent, credits_rounded=credits_rounded,
                     provider_data=provider_data)
