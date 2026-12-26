"""No paid transport is enabled in the arena CLI."""

import json
from dataclasses import dataclass, field

VERSION = "spot-v1"
PROMPT = """You independently trade BTCUSDT spot, long only. Assess closed hourly
OHLCV, bid/ask, your holdings, fees, slippage and downside risk. Protect capital.
HOLD when evidence is weak. No obligation to trade. Return only one JSON object
with exactly one field "action" equal to "BUY", "SELL" or "HOLD"."""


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

    @classmethod
    def from_env(cls, name, env):
        prefix = name.upper()
        return cls(name, env[prefix + "_MODEL"], env[prefix + "_BASE_URL"],
                   env[prefix + "_API_KEY"])

    async def complete(self, context, timeout, tokens, *, mock_transport=None):
        # Only the SDK's in-memory test transport is allowed in this release.
        import httpx2
        from openai import AsyncOpenAI

        if type(mock_transport) is not httpx2.MockTransport:
            raise PermissionError("Платные запросы отключены")
        limit = {"openai": "max_completion_tokens", "deepseek": "max_tokens"}[self.name]
        async with AsyncOpenAI(api_key=self.key, base_url=self.url, timeout=timeout,
                               max_retries=0, http_client=httpx2.AsyncClient(
                                   transport=mock_transport, trust_env=False)) as client:
            response = await client.chat.completions.create(
                model=self.model, messages=[{"role": "system", "content": PROMPT},
                                            {"role": "user", "content": context}],
                **{limit: tokens})
        choice = response.choices[0]
        usage = response.usage
        return Reply(choice.message.content if choice.finish_reason == "stop" else "",
                     usage.prompt_tokens if usage else None,
                     usage.completion_tokens if usage else None)
