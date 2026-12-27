"""Trade contract, offline stubs and the OpenAI-compatible provider adapter."""

import json
from dataclasses import dataclass, field

VERSION = "spot-v1"
PROMPT = """You independently trade BTCUSDT spot, long only. Assess closed hourly
OHLCV, bid/ask, your holdings, fees, slippage and downside risk. Protect capital.
HOLD when evidence is weak. No obligation to trade. Return only one JSON object
with exactly one field "action" equal to "BUY", "SELL" or "HOLD".
Example: {"action":"HOLD"}."""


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


@dataclass(frozen=True)
class Stub:
    action: str

    async def __call__(self, context):
        raw = json.dumps({"action": self.action})
        return Reply(raw, len(PROMPT) + len(context), len(raw))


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

        if self.name not in {"openai", "deepseek"}:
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

        params = {
            "model": self.model,
            "messages": [{"role": "system", "content": PROMPT},
                         {"role": "user", "content": context}],
            "max_completion_tokens" if self.name == "openai" else "max_tokens": tokens,
        }
        if self.name == "openai":
            params["response_format"] = {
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
            }
            if self.reasoning_effort:
                params["reasoning_effort"] = self.reasoning_effort
        else:
            params["response_format"] = {"type": "json_object"}
            params["extra_body"] = {"thinking": {"type": self.thinking}}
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
        usage = response.usage
        if usage is None:
            return Reply(content)
        inputs = getattr(usage, "prompt_tokens", None)
        outputs = getattr(usage, "completion_tokens", None)
        pdetails = getattr(usage, "prompt_tokens_details", None)
        cached = getattr(pdetails, "cached_tokens", None) if pdetails is not None else None
        if cached is None:
            cached = getattr(usage, "prompt_cache_hit_tokens", None)
        cdetails = getattr(usage, "completion_tokens_details", None)
        reasoning = getattr(cdetails, "reasoning_tokens", None) if cdetails is not None else None
        return Reply(content, inputs, outputs, cached, reasoning)
