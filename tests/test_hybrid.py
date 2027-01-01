import asyncio
import json
from unittest.mock import Mock

import pytest

from babla_bot import hybrid, multi_context
from babla_bot.config import Settings
from babla_bot.demo_metrics import DemoMetrics
from babla_bot.exchange import ExchangeError
from babla_bot.hybrid_replay import simulate
from babla_bot.models import Candle, D, Instrument, HOUR_MS, ZERO
from tests.test_arena_llm import local_platform
from tests.test_multi_demo import lab, tick


def trend(delta):
    return [[p, p + 1, p - 1, p, D(1)] for p in (D(100 + delta * i) for i in range(60))]


@pytest.mark.parametrize("delta,regime,rsi", [(1, "up", 100), (-1, "down", 0), (0, "range", 50)])
def test_features(delta, regime, rsi):
    bars = trend(delta)
    values = hybrid.features(bars)
    assert values["regime"] == regime and values["rsi14"] == rsi
    assert values["atr14"] == 2 and values["relative_volume"] == 1
    if not delta:
        assert values["signal"] == values["macd"] == values["volatility_bps"] == 0
    assert hybrid.features(bars) == values
    with pytest.raises(ValueError):
        hybrid.features(bars[:-1])
    bars[-1][1] += 100
    assert hybrid.features(bars)["regime"] == "shock"


def test_rank_and_position_priority():
    rows = [dict(symbol=str(i), eligible=i > 0, reason=None, score=i) for i in range(10)]
    assert [r["symbol"] for r in hybrid.shortlist(rows, None)] == ["9", "8", "7"]
    assert hybrid.shortlist(rows, "0") == [rows[0]]


def test_skip_without_reservation_and_repeat(lab, capsys):
    venue, start, _ = lab
    agent = start(MULTI_PROMPT=multi_context.HYBRID, ARENA_CANDLES="60")
    tick(agent)
    tick(agent)
    assert not venue.calls and not venue.placed
    assert [tuple(r) for r in agent.sql.execute("SELECT requested,reservation,reason FROM decisions")] == [
        (0, None, "no candidates")]
    event = next(e for e in map(json.loads, capsys.readouterr().err.splitlines()) if "window" in e)
    assert event["checked"] == event["eligible"] == 2
    assert not event["sent"] and not event["valid"]
    assert event["markets"][0]["reason"] == "range"
    assert event["markets"][0]["entry_cost_usdt"] != "0"


def simulate_uptrend(venue):
    def rising(limit, end):
        step = venue.minutes * 60000
        return [Candle(end + 1 - (limit - i) * step, *row) for i, row in enumerate(trend(1))]

    venue.get_candles = rising


def test_hybrid_guard(lab, capsys):
    venue, start, _ = lab
    with pytest.raises(ValueError):
        start(MULTI_PROMPT=multi_context.HYBRID, ARENA_CANDLES="24")
    agent = start(MULTI_PROMPT=multi_context.HYBRID, ARENA_CANDLES="60")

    simulate_uptrend(venue)
    venue.answer = '{"action":"HOLD","symbol":null}'
    tick(agent)
    assert len(venue.calls) == 1 and not venue.placed
    doc = json.loads(venue.calls[0]["messages"][1]["content"])
    assert doc["schema"] == multi_context.HYBRID
    assert "ohlcv" not in doc["markets"][0]
    assert len(doc["markets"]) == 2
    with pytest.raises(ValueError):
        multi_context.Batch(json.dumps(doc))
    doc["markets"][0]["key"] = "denied"
    with pytest.raises(ValueError):
        multi_context.HybridBatch(json.dumps(doc))
    event = next(e for e in map(json.loads, capsys.readouterr().err.splitlines()) if "window" in e)
    assert event["sent"] and event["valid"] and event["action"] == "HOLD"


def test_offline_roundtrip_and_gap():
    bars = [Candle(i * HOUR_MS, *row) for i, row in enumerate(trend(1))]
    bars.extend([Candle(i * HOUR_MS, D(160), D(161), D(159), D(160), D(1)) for i in (60, 61)])
    inst = Instrument(D(5), D(".0001"), D(".01"))
    settings = Settings(mode="backtest")
    result = simulate(bars, 60, 62, inst, settings, True, lambda doc: "SELL" if doc["active"] else "BUY")
    assert result["buys"] == result["sells"] == 1 and result["pnl"] < 0
    bars[61] = Candle(61 * HOUR_MS, D(140), D(141), D(138), D(140))
    gap = simulate(bars, 60, 62, inst, settings, True, lambda doc: "HOLD" if doc["active"] else "BUY")
    assert gap["stops"] == 1 and gap["pnl"] < result["pnl"]
    denied = simulate(bars, 60, 62, Instrument(D(11), D(".001"), D(".1")), settings, True)
    assert denied["calls"] == denied["buys"] == 0 and denied["pnl"] == ZERO


def test_replay_trace_fields():
    inst = Instrument(D(5), D(".0001"), D(".01"))
    settings = Settings(mode="backtest")
    bars = [Candle(i * HOUR_MS, *bar) for i, bar in enumerate(trend(1))]
    bars.append(Candle(60 * HOUR_MS, D(160), D(161), D(159), D(160), D(10)))
    events = []
    simulate(bars, 60, 61, inst, settings, False, version=multi_context.FLEX, trace=events.append)
    event = events[0]
    for field in ("checked", "eligible", "candidates", "would_request", "sent",
                  "model_action", "stub_action", "risk_rejection", "regime",
                  "setups", "exclusion_reason", "score", "rank"):
        assert field in event, field
    assert event["sent"] is False and event["model_action"] is None
    assert event["stub_action"] == "BUY"
    assert event["regime"] == "up" and "continuation" in event["setups"]
    assert event["candidates"] == 1 and event["exclusion_reason"] is None
    assert event["score"] is not None and event["rank"] == 1

    down = [Candle(i * HOUR_MS, *bar) for i, bar in enumerate(trend(-1))]
    down.append(Candle(60 * HOUR_MS, D(40), D(41), D(39), D(40), D(10)))
    events.clear()
    simulate(down, 60, 61, inst, settings, False, version=multi_context.FLEX, trace=events.append)
    event = events[0]
    assert event["stub_action"] is None and event["candidates"] == 0
    assert event["exclusion_reason"] == "no setup"
    assert event["score"] is None and event["rank"] is None


def test_sdk_sanitised_failure_and_retry(monkeypatch):
    monkeypatch.setattr("babla_bot.demo_metrics.time.sleep", lambda _: None)
    log = []
    metrics = DemoMetrics(lambda **fields: log.append(fields))
    request = Mock(side_effect=[TimeoutError("secret"), {"retCode": 10006, "key": "secret"}])
    with pytest.raises(ExchangeError) as exc:
        metrics.request("get_open_orders", request, {}, write=False, before_post=None)
    assert "secret" not in str(log) + str(exc.value)
    assert log[0]["exception"] == "TimeoutError" and log[1]["code"] == 10006
    assert request.call_count == 2 and metrics.retries == 1
    failed = Mock(return_value={"retCode": 10006})
    with pytest.raises(ExchangeError):
        metrics.request("get_server_time", failed, {}, write=False, before_post=None)
    assert failed.call_count == 1


def test_reconcile_failure_cannot_refresh_protection(lab, capsys):
    venue, start, _ = lab
    agent = start(MULTI_PROMPT=multi_context.HYBRID, ARENA_CANDLES="60")
    venue.open_orders = Mock(side_effect=ExchangeError("orders unverified"))
    watchdog = Mock()
    last = agent.last_protection
    with pytest.raises(ExchangeError):
        asyncio.run(agent.monitored_cycle(asyncio.Event(), watchdog))
    assert agent.last_protection == last and not venue.calls and not venue.placed
    watchdog.touch.assert_not_called()
    assert "fresh_age_ms" in capsys.readouterr().err


def test_invalid_action_is_not_hold(lab, capsys):
    venue, start, _ = lab
    agent = start(MULTI_PROMPT=multi_context.HYBRID, ARENA_CANDLES="60")

    simulate_uptrend(venue)
    venue.answer = '{"action":"BUY","symbol":"DOGEUSDT"}'
    tick(agent)
    event = next(e for e in map(json.loads, capsys.readouterr().err.splitlines()) if "window" in e)
    assert event["sent"] and not event["valid"] and not venue.placed
    assert event["action"] is None and event["reason"] == "invalid JSON/contract"


def test_api_write_guard_never_retries():
    request = Mock(side_effect=TimeoutError("secret"))
    guard = Mock()
    metrics = DemoMetrics(lambda **fields: None)
    with pytest.raises(ExchangeError):
        metrics.request("write_example", request, {}, write=True, before_post=guard)
    guard.assert_called_once_with()
    request.assert_called_once_with()
    assert not metrics.retries


def test_hybrid_active_market_survives_entry_block(lab):
    venue, start, _ = lab
    agent = start(MULTI_PROMPT=multi_context.HYBRID, ARENA_CANDLES="60")
    # Seed the local and mock wallet views together, without submitting an order.
    agent.reconcile()
    agent.executor.select("ETHUSDT")
    state = agent.db.portfolio()
    state.cash = D("1")
    state.btc = D(".09")
    state.cost_basis = D("9")
    agent.db.save_portfolio(state)
    venue.balance["ETH"] += state.btc
    venue.balance["USDT"] -= D("9")
    venue.answer = '{"action":"HOLD","symbol":null}'
    (agent.root / "BLOCK_ENTRIES").touch()
    tick(agent)
    doc = json.loads(venue.calls[0]["messages"][1]["content"])
    assert doc["active"] == "ETHUSDT" and len(doc["markets"]) == 1
    assert doc["markets"][0]["eligible"] is False
    assert D(doc["markets"][0]["exit_cost_usdt"]) > 0
    assert not venue.placed


def test_stale_data_halts_before_reserve(lab):
    from dataclasses import replace
    from babla_bot.execution import TradingHalt

    venue, start, _ = lab
    agent = start(MULTI_PROMPT=multi_context.HYBRID, ARENA_CANDLES="60")
    book = venue.get_quote
    venue.get_quote = lambda: replace(book(), timestamp=venue.now - 15001)
    with pytest.raises(TradingHalt):
        tick(agent)
    assert not venue.calls and not venue.placed
    assert agent.sql.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 0
