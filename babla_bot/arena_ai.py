"""Trade contract, offline stubs and the OpenAI-compatible provider adapter."""

import json
from dataclasses import dataclass, field
from decimal import Decimal

VERSION = "spot-v1"
PROMPT = """You independently trade BTCUSDT spot, long only. Assess closed hourly
OHLCV, bid/ask, your holdings, fees, slippage and downside risk. Protect capital.
HOLD when evidence is weak. No obligation to trade. Return only one JSON object
with exactly one field "action" equal to "BUY", "SELL" or "HOLD".
Example: {"action":"HOLD"}."""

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
}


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
    # For a model outside the profile the caller must verify GET /v1/models;
    # the generic parameter contract above and API validation still apply.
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
    if not isinstance(value, dict) or value.get("action") not in ("BUY", "SELL", "HOLD"):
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
        raw = json.dumps({"action": self.action})
        return Reply(raw, len(PROMPT) + len(context), len(raw))


def _text(value):
    return value if isinstance(value, str) and value else None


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
        return await self.complete(context, self.timeout, self.tokens,
                                   allow_network=self.allow_network)

    async def complete(self, context, timeout, tokens, *, mock_transport=None,
                       allow_network=False):
        import httpx2
        from openai import AsyncOpenAI

        if self.name not in {"openai", "deepseek", "mozg"}:
            raise ValueError("Неизвестный LLM-провайдер")
        if mock_transport is not None:
            if type(mock_transport) is not httpx2.MockTransport:
                raise PermissionError("Платные запросы отключены")
            transport = mock_transport
        elif self.transport is not None:
            if type(self.transport) is not httpx2.MockTransport:
                raise PermissionError("Платные запросы отключены")
            transport = self.transport
        elif allow_network or self.allow_network:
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
        async with AsyncOpenAI(api_key=self.key, base_url=self.url, timeout=timeout,
                               max_retries=0, http_client=http_client) as client:
            response = await client.chat.completions.create(**params)
        choices = getattr(response, "choices", None) or []
        choice = choices[0] if choices else None
        content = (choice.message.content
                   if choice is not None and choice.finish_reason == "stop" else "")
        if not isinstance(content, str):
            content = ""
        usage = getattr(response, "usage", None)
        if usage is None:
            inputs = outputs = cached = reasoning = None
        else:
            inputs = getattr(usage, "prompt_tokens", None)
            outputs = getattr(usage, "completion_tokens", None)
            pdetails = getattr(usage, "prompt_tokens_details", None)
            cached = getattr(pdetails, "cached_tokens", None) if pdetails is not None else None
            if cached is None:
                cached = getattr(usage, "prompt_cache_hit_tokens", None)
            cdetails = getattr(usage, "completion_tokens_details", None)
            reasoning = getattr(cdetails, "reasoning_tokens", None) if cdetails is not None else None
        if self.name != "mozg":
            return Reply(content, inputs, outputs, cached, reasoning)

        response_model = _text(getattr(response, "model", None))
        request_id = _text(getattr(response, "_request_id", None))
        extra = getattr(response, "mozg", None)
        if extra is None:
            model_extra = getattr(response, "model_extra", None)
            if isinstance(model_extra, dict):
                extra = model_extra.get("mozg")
        provider_data = None
        credits_spent = None
        credits_rounded = None
        if isinstance(extra, dict):
            try:
                provider_data = json.dumps(extra, ensure_ascii=False, default=str)
            except (TypeError, ValueError):
                provider_data = None
            if "credits_spent" in extra:
                credits_spent = _credits(extra.get("credits_spent"))
                if credits_spent is not None:
                    # Mozg support reports that mozg.credits_spent is rounded up;
                    # keep that semantic separate from an exact charge.
                    credits_rounded = True
        return Reply(content, inputs, outputs, cached, reasoning,
                     response_model=response_model, request_id=request_id,
                     credits_spent=credits_spent, credits_rounded=credits_rounded,
                     provider_data=provider_data)
