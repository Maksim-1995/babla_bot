import json

import pytest

from babla_bot import arena_ai, hybrid, multi_context as mc
from babla_bot.flex_trials import scenarios, snapshot
from babla_bot.hybrid_replay import simulate
from babla_bot.models import Candle, D, HOUR_MS, Instrument, ZERO
from babla_bot.config import Settings
from babla_bot.prompts import load_prompt
from tests.test_arena_llm import local_platform
from tests.test_hybrid import simulate_uptrend
from tests.test_multi_demo import lab, tick


@pytest.fixture
def filters():
    return Instrument(D(5), D(".0001"), D(".01")), Settings(mode="backtest")


@pytest.mark.parametrize("name,expected", [
    ("uptrend", ["continuation"]), ("pullback", ["pullback"]),
    ("breakout", ["continuation", "breakout"]), ("false_breakout", []),
    ("range", ["range_recovery"]), ("downtrend", []), ("shock", []),
])
def test_closed_bar_hypotheses(name, expected, filters):
    bars = dict(scenarios())[name]
    pairs, row = snapshot(bars, *filters)
    assert row["setups"] == expected
    assert row["prior_high"] == max(b[1] for b in bars[-21:-1])
    assert bool(pairs["selection"][1]) == bool(expected)
    if name == "pullback":
        assert pairs["selection"][0] is None
        assert row["macd"] <= row["signal"]
    if name == "shock":
        assert row["reason"] == "shock"


def test_ab_changes_one_variable(filters):
    pairs, _ = snapshot(dict(scenarios())["uptrend"], *filters)
    a, b = pairs["prompt"]
    assert a.encode() == b.encode()
    assert arena_ai.system_prompt(a) == load_prompt(mc.HYBRID)
    assert arena_ai.system_prompt(b) == load_prompt(mc.FLEX)
    a, b = pairs["selection"]
    assert arena_ai.system_prompt(a) == arena_ai.system_prompt(b) == load_prompt(mc.FLEX)
    assert a == b
    with pytest.raises(ValueError):
        mc.HybridBatch(b)
    doc = json.loads(b)
    doc["markets"][0]["setups"].append("guaranteed")
    with pytest.raises(ValueError):
        mc.FlexBatch(json.dumps(doc))


def test_flex_prompt_contract():
    text = load_prompt(mc.FLEX)
    for example in ('{"action":"BUY","symbol":"ETHUSDT"}',
                    '{"action":"SELL","symbol":"ETHUSDT"}',
                    '{"action":"HOLD","symbol":null}'):
        assert example in text, example
    for required in ("Trend continuation", "Pullback", "Breakout", "Range recovery",
                     "Position management", "HOLD is valid",
                     "Trading frequency is not a performance objective",
                     "Never use leverage, short selling, or unauthorized instruments",
                     "action and symbol fields"):
        assert required in text, required
    assert "Do not specify order size" in text
    assert "protective stops" in text


def test_guards_ranking_and_exit():
    bars = dict(scenarios())["uptrend"]
    def screen(symbol, amount=D(9), reason=None, active=False):
        market = dict(symbol=symbol, ask=D(100), bid=D(100), ohlcv=bars, min_usdt=D(5))
        return hybrid.screen(market, amount, reason, D(".001"), D(10), active=active,
                             holding=D(".09"), flexible=True)

    rows = [screen(s) for s in ("XRPUSDT", "ETHUSDT", "BTCUSDT", "ADAUSDT")]
    denied = screen("SOLUSDT", ZERO, "loss limit")
    assert [r["symbol"] for r in hybrid.shortlist([denied, *rows], None)] == [
        "ADAUSDT", "BTCUSDT", "ETHUSDT"]
    assert rows[0]["reason"] == "rank" and rows[0]["rank"] == 4
    assert denied["reason"] == "loss limit" and not denied["setups"]
    bars[-1][1] += 100
    active = screen("SOLUSDT", ZERO, "blocked", True)
    assert active["regime"] == "shock" and not active["eligible"]
    assert hybrid.shortlist([*rows, active], "SOLUSDT") == [active]
    bars.pop()
    assert not hybrid.shortlist([screen("ETHUSDT")], None)


@pytest.mark.parametrize("trial,schema", [("", mc.FLEX), ("selection", mc.FLEX), ("prompt", mc.HYBRID)])
def test_mock_demo_request(lab, capsys, trial, schema):
    venue, start, _ = lab
    agent = start(MULTI_PROMPT=mc.FLEX, MULTI_AB=trial, ARENA_CANDLES="60", MULTI_REQUESTS="3")
    simulate_uptrend(venue)
    venue.answer = '{"action":"HOLD","symbol":null}'
    tick(agent)
    messages = venue.calls[0]["messages"]
    assert messages[0]["content"] == load_prompt(mc.FLEX)
    doc = json.loads(messages[1]["content"])
    assert doc["schema"] == schema
    assert ("setups" in doc["markets"][0]) == (schema == mc.FLEX)
    event = next(e for e in map(json.loads, capsys.readouterr().err.splitlines()) if "window" in e)
    assert event["checked"] == event["eligible"] == event["candidates"] == 2
    assert event["sent"] and event["action"] == "HOLD" and not event["risk_rejection"]
    assert not venue.placed and agent.spec.requests == 3


def test_empty_flex_skips_reservation(lab):
    venue, start, _ = lab
    agent = start(MULTI_PROMPT=mc.FLEX, ARENA_CANDLES="60")
    tick(agent)
    tick(agent)
    assert not venue.calls and not venue.placed
    assert [tuple(r) for r in agent.sql.execute("SELECT requested,reservation FROM decisions")] == [(0, None)]


def test_flex_rejects_bad_config(lab):
    _, start, _ = lab
    for prompt, trial, count in [(mc.FLEX, "", 59), (mc.HYBRID, "prompt", 60), (mc.FLEX, "bad", 60)]:
        with pytest.raises(ValueError):
            start(MULTI_PROMPT=prompt, MULTI_AB=trial, ARENA_CANDLES=str(count))


def test_no_future_bar_or_paid_request(filters):
    bars = [Candle(i * HOUR_MS, *bar) for i, bar in enumerate(dict(scenarios())["uptrend"])]
    events = []
    for price in (160, 80):
        new = Candle(60 * HOUR_MS, D(price), D(price + 1), D(price - 1), D(price), D(10))
        result = simulate([*bars, new], 60, 61, *filters, False, version=mc.FLEX, trace=events.append)
        assert not result["sent"] and not result["model_actions"]
    assert events[0]["markets"] == events[1]["markets"]
    assert events[0]["stub_action"] == events[1]["stub_action"] == "BUY"
    assert events[0]["model_action"] is None and events[0]["would_request"]


def test_fee_and_risk_separate_from_stub(filters):
    bars = [Candle(i * HOUR_MS, *bar) for i, bar in enumerate(dict(scenarios())["uptrend"])]
    bars.append(Candle(60 * HOUR_MS, D(160), D(161), D(140), D(150)))
    events = []
    result = simulate(bars, 60, 61, *filters, False, version=mc.FLEX, trace=events.append)
    assert result["buys"] == result["sells"] == result["stops"] == 1
    assert result["fees_usdt"] > 0 and result["pnl"] < 0
    assert not events[0]["risk_rejection"]
    denied = simulate(bars, 60, 61, Instrument(D(11), D(".001"), D(".1")), filters[1],
                      False, version=mc.FLEX, trace=events.append)
    assert denied["calls"] == denied["eligible"] == 0
    assert events[1]["risk_rejection"] and events[1]["stub_action"] is None


EXPERIMENTAL_ENV = dict(MULTI_PROMPT=mc.EXPERIMENTAL, ARENA_CANDLES="60", MULTI_MINUTES="5",
                        MULTI_DECISION_MINUTES="5", BOT_INITIAL_CAPITAL_USDT="100")


def test_experimental_top_five():
    flat = [(D(100), D(101), D(99), D(100), ZERO)] * 60
    rows = []
    for i in range(7):
        row = dict(symbol=f"A{i}USDT", ask=D(100), bid=D(100), ohlcv=flat, min_usdt=D(5))
        rows.append(hybrid.screen(row, D(24) if i else ZERO, None if i else "blocked",
                                  D(".001"), D(10), experimental=True))
    selected = hybrid.shortlist(rows, None, limit=5)
    assert [r["symbol"] for r in selected] == [f"A{i}USDT" for i in range(1, 6)]
    assert rows[0]["reason"] == "blocked" and rows[-1]["reason"] == "rank"
    assert all(not r["setups"] for r in selected)


@pytest.mark.parametrize("changes", [
    {"MULTI_PROMPT": mc.FLEX}, {"BOT_INITIAL_CAPITAL_USDT": "101"},
    {"MULTI_REQUESTS": "13", "ARENA_DEEPSEEK_DAILY_REQUESTS": "13"},
    {"MULTI_DECISION_MINUTES": "15"}, {"MULTI_POSITIONS": "2"},
])
def test_experimental_profile_guards(lab, changes):
    venue, start, _ = lab
    with pytest.raises(ValueError):
        start(**{**EXPERIMENTAL_ENV, **changes})
    assert not venue.calls and not venue.placed


def test_experimental_entry_and_timeout(lab):
    venue, start, stack = lab
    agent = start(**EXPERIMENTAL_ENV)
    tick(agent)
    messages = venue.calls[0]["messages"]
    assert messages[0]["content"] == load_prompt(mc.EXPERIMENTAL)
    doc = json.loads(messages[1]["content"])
    assert doc["schema"] == mc.EXPERIMENTAL and not doc["markets"][0]["setups"]
    assert D(doc["cash_usdt"]) == 100
    assert D("24") < D(doc["markets"][0]["limit_usdt"]) <= 25
    assert agent.db.assets()["ETHUSDT"][0] > 0
    assert agent.db.portfolio().cash >= 75
    stack.close()
    venue.now += 3600000
    agent = start(**EXPERIMENTAL_ENV)
    tick(agent)
    assert agent.protection_only and agent.active == "ETHUSDT"
    assert len(venue.calls) == 1
    venue.pair_price = D(90)
    venue.now += 30000
    tick(agent)
    assert [r["side"] for r in agent.db.orders()] == ["Buy", "Sell"]
    assert agent.stopped.is_set() and len(venue.calls) == 1


def test_experimental_expiry_with_no_position(lab):
    venue, start, _ = lab
    agent = start(**EXPERIMENTAL_ENV)
    agent.db.set_meta("experimental_end_ms", venue.now)
    tick(agent)
    assert agent.stopped.is_set() and not venue.calls and not venue.placed
