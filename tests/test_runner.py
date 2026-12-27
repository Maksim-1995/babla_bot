"""Offline end-to-end loop checks with a public-data-only fake exchange."""

import json
import signal as os_signal
from dataclasses import replace

import pytest

from babla_bot.config import Settings
from babla_bot.models import Candle, D, Fill, HOUR_MS, Instrument, Quote
from babla_bot.runner import run, validate_market
from babla_bot.storage import ProcessLock, Storage

NOW = 1_793_188_800_000 + 1_800_000


class PublicMarket:
    """Expose no private or order placement methods at all."""

    def __init__(self, now=NOW, bid="100000", ask="100001"):
        self.now = now
        self.bid, self.ask = D(bid), D(ask)
        self.calls = []

    def server_time(self):
        self.calls.append("server_time")
        return self.now

    def get_candles(self, limit=200):
        self.calls.append("get_candles")
        current_hour = self.now // HOUR_MS * HOUR_MS
        return [Candle(current_hour - (60 - i) * HOUR_MS,
                       D("100000"), D("100000"), D("100000"), D("100000"))
                for i in range(61)]

    def get_quote(self):
        self.calls.append("get_quote")
        return Quote(self.bid, self.ask, self.now)

    def get_instrument(self):
        self.calls.append("get_instrument")
        return Instrument(D("1"), D("0.00000001"), D("0.01"))


@pytest.fixture
def fixed_clock(monkeypatch):
    monkeypatch.setattr("babla_bot.runner.time.time", lambda: NOW / 1000)


def test_paper_once_uses_public_market_only_and_persists_restart_state(tmp_path, fixed_clock):
    settings = replace(Settings(), data_dir=tmp_path)
    public = PublicMarket()
    report_path = run(settings, once=True, client=public)
    assert report_path.is_file()
    report = json.loads(report_path.read_text())
    assert report["mode"] == "paper"
    assert report["initial_capital_usdt"] == "10"
    assert report["trade_count"] == 0
    first = Storage(tmp_path / "paper.sqlite3", "paper", D("10"))
    consumed_candle = first.portfolio().last_candle
    first.close()

    # A second launch reads the durable candle marker and remains virtual.
    public.now += 1000
    run(settings, once=True, client=public)
    reopened = Storage(tmp_path / "paper.sqlite3", "paper", D("10"))
    assert reopened.portfolio().last_candle == consumed_candle
    assert reopened.portfolio().cash == D("10")
    assert reopened.orders() == []
    reopened.close()
    assert set(public.calls) == {"server_time", "get_candles", "get_quote", "get_instrument"}


def test_stop_exit_is_still_executed_when_daily_and_drawdown_limits_are_reached(tmp_path, fixed_clock):
    settings = replace(Settings(), data_dir=tmp_path, max_daily_loss_usdt=D("0.01"),
                       max_drawdown_pct=D("0.001"), max_trades_per_day=1)
    store = Storage(tmp_path / "paper.sqlite3", "paper", D("10"))
    store.reserve_order("owned-btc", "Buy", D("8"), NOW - 1000)
    store.apply_fill(Fill("owned-fill", "owned-btc", "Buy", D("0.00008"),
                          D("100000"), D("0.00000008"), "BTC", NOW - 1000))
    store.update_order("owned-btc", "Filled")
    state = store.portfolio()
    state.day_start_equity = D("10")
    state.peak_equity = D("10")
    state.trades_today = 10
    store.save_portfolio(state)
    store.close()

    run(settings, once=True, client=PublicMarket(bid="97000", ask="97001"))

    reopened = Storage(tmp_path / "paper.sqlite3", "paper", D("10"))
    sells = [order for order in reopened.orders() if order["side"] == "Sell"]
    assert len(sells) == 1
    assert sells[0]["status"] == "Filled"
    assert reopened.portfolio().btc < D("0.0000001")
    assert reopened.portfolio().realized_pnl < 0
    reopened.close()


def test_paper_restart_resolves_durable_prepared_intent_before_new_buy(tmp_path, fixed_clock, monkeypatch):
    settings = replace(Settings(), data_dir=tmp_path)
    store = Storage(tmp_path / "paper.sqlite3", "paper", D("10"))
    store.reserve_order("crashed-paper-intent", "Buy", D("1"), NOW - 1000)
    store.close()
    monkeypatch.setattr("babla_bot.runner.signal", lambda *args: "buy")

    run(settings, once=True, client=PublicMarket())

    reopened = Storage(tmp_path / "paper.sqlite3", "paper", D("10"))
    old = next(order for order in reopened.orders() if order["link"] == "crashed-paper-intent")
    assert old["status"] == "Cancelled"
    assert reopened.pending_orders() == []
    assert len([order for order in reopened.orders() if order["status"] == "Filled"]) == 1
    assert reopened.portfolio().btc > 0
    reopened.close()


def test_paper_first_point_includes_initial_capital_before_first_fee(tmp_path, fixed_clock, monkeypatch):
    settings = replace(Settings(), data_dir=tmp_path)
    monkeypatch.setattr("babla_bot.runner.signal", lambda *args: "buy")
    run(settings, once=True, client=PublicMarket())
    store = Storage(tmp_path / "paper.sqlite3", "paper", D("10"))
    points = store.equity_points()
    assert len(points) >= 2
    assert D(points[0]["equity"]) == D("10")
    assert D(points[-1]["equity"]) < D("10")
    assert points[0]["timestamp"] <= points[-1]["timestamp"]
    store.close()


def test_market_validation_excludes_current_candle(fixed_clock):
    public = PublicMarket()
    raw = public.get_candles()
    assert raw[-1].timestamp + HOUR_MS > NOW
    closed = validate_market(raw, public.get_quote(), NOW, slow_ema=50)
    assert len(closed) == len(raw) - 1
    assert all(candle.timestamp + HOUR_MS <= NOW for candle in closed)


def test_market_validation_rejects_a_missing_hour(fixed_clock):
    public = PublicMarket()
    raw = public.get_candles()
    del raw[20]
    with pytest.raises(ValueError, match="Пропущены"):
        validate_market(raw, public.get_quote(), NOW, slow_ema=50)


def test_market_validation_rejects_stale_quotes_and_clock_drift(fixed_clock):
    public = PublicMarket()
    with pytest.raises(ValueError, match="устаревшая"):
        validate_market(public.get_candles(), Quote(D("100"), D("101"), NOW - 15001), NOW, 50)
    with pytest.raises(ValueError, match="NTP"):
        validate_market(public.get_candles(), public.get_quote(), NOW + 5001, 50)


def test_runner_closes_storage_when_report_generation_fails(tmp_path, fixed_clock, monkeypatch):
    opened = []

    class TrackedStorage(Storage):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.closed = False
            opened.append(self)

        def close(self):
            self.closed = True
            return super().close()

    def failed_report(*args, **kwargs):
        raise RuntimeError("report unavailable")

    monkeypatch.setattr("babla_bot.storage.Storage", TrackedStorage)
    monkeypatch.setattr("babla_bot.reporting.build_report", failed_report)
    handlers = {sig: os_signal.getsignal(sig) for sig in (os_signal.SIGINT, os_signal.SIGTERM)}
    with pytest.raises(RuntimeError, match="report unavailable"):
        run(replace(Settings(), data_dir=tmp_path), once=True, client=PublicMarket())
    assert opened and opened[0].closed
    for sig, previous in handlers.items():
        assert os_signal.getsignal(sig) is previous
    # A failed run must allow the next process to acquire the same state lock.
    with ProcessLock(tmp_path / "paper.lock"):
        pass


def test_final_report_remains_under_the_same_process_lock(tmp_path, fixed_clock, monkeypatch):
    from babla_bot.runner import _write_json

    written = []

    def exclusive_write(path, payload):
        with pytest.raises(RuntimeError, match="Другой экземпляр"):
            with ProcessLock(tmp_path / "paper.lock"):
                pass
        written.append(path)
        _write_json(path, payload)

    monkeypatch.setattr("babla_bot.runner._write_json", exclusive_write)
    run(replace(Settings(), data_dir=tmp_path), once=True, client=PublicMarket())
    assert written


def test_sigterm_during_market_read_prevents_a_new_submission(tmp_path, fixed_clock, monkeypatch):
    class StoppingMarket(PublicMarket):
        def get_instrument(self):
            instrument = super().get_instrument()
            if self.calls.count("get_instrument") == 2:
                handler = os_signal.getsignal(os_signal.SIGTERM)
                handler(os_signal.SIGTERM, None)
            return instrument

    monkeypatch.setattr("babla_bot.runner.signal", lambda *args: "buy")
    run(replace(Settings(), data_dir=tmp_path), once=True, client=StoppingMarket())
    store = Storage(tmp_path / "paper.sqlite3", "paper", D("10"))
    assert store.orders() == []
    assert store.portfolio().cash == D("10")
    store.close()


def test_live_refreshes_fee_before_sizing_and_timestamps_snapshot_after_submission(tmp_path, fixed_clock, monkeypatch):
    submissions = []

    class LiveMarket(PublicMarket):
        mode = "live"
        fee_calls = 0
        time_calls = 0

        def fee_rate(self):
            self.fee_calls += 1
            return D("0.001") if self.fee_calls == 1 else D("0.002")

        def server_time(self):
            self.time_calls += 1
            return self.now + self.time_calls * 100

    class FakeExecutor:
        def __init__(self, client, storage, slippage_bps, *, fee_rate, instrument, settings=None, _factory=None):
            self.fee_rate = fee_rate
            self.instrument = instrument
            self.settings = settings
            self.guard = None

        def recover(self):
            pass

        def reconcile(self):
            pass

        def submit(self, side, qty, timestamp):
            submissions.append((side, qty, timestamp, self.fee_rate))
            return "offline-fake-order"

    monkeypatch.setattr("babla_bot.execution.Executor", FakeExecutor)
    monkeypatch.setattr("babla_bot.runner.signal", lambda *args: "buy")
    from babla_bot.config import LIVE_CONFIRMATION, RISK_ENV

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BOT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BOT_INITIAL_CAPITAL_USDT", "10")
    monkeypatch.setenv("BOT_LIVE_CONFIRM", LIVE_CONFIRMATION)
    monkeypatch.setenv("BYBIT_LIVE_API_KEY", "fake-key")
    monkeypatch.setenv("BYBIT_LIVE_API_SECRET", "fake-secret")
    for field, name in RISK_ENV.items():
        monkeypatch.setenv(name, str(getattr(Settings(), field)))
    settings = Settings.from_env("live", live_confirmed=True)
    public = LiveMarket()
    run(settings, once=True, client=public)
    assert len(submissions) == 1
    side, amount, submitted_at, fee_rate = submissions[0]
    assert side == "Buy"
    assert fee_rate == D("0.002")
    assert amount * (1 + fee_rate) <= settings.max_position_usdt
    assert public.fee_calls >= 2
    store = Storage(tmp_path / "live.sqlite3", "live", D("10"))
    assert store.equity_points()[-1]["timestamp"] > submitted_at
    store.close()


def test_final_report_keeps_confirmed_fill_if_following_server_time_request_fails(tmp_path, fixed_clock, monkeypatch):
    from babla_bot.execution import PaperExecutor

    submitted = []

    class FailingMarket(PublicMarket):
        def server_time(self):
            if submitted:
                raise RuntimeError("server clock unavailable")
            return super().server_time()

    class FilledExecutor(PaperExecutor):
        def submit(self, *args, **kwargs):
            link = super().submit(*args, **kwargs)
            submitted.append(link)
            return link

    monkeypatch.setattr("babla_bot.execution.PaperExecutor", FilledExecutor)
    monkeypatch.setattr("babla_bot.runner.signal", lambda *args: "buy")
    with pytest.raises(RuntimeError, match="server clock unavailable"):
        run(replace(Settings(), data_dir=tmp_path), once=True, client=FailingMarket())
    store = Storage(tmp_path / "paper.sqlite3", "paper", D("10"))
    state = store.portfolio()
    report = json.loads((tmp_path / "paper-report.json").read_text())
    assert state.btc > 0
    assert D(report["final_equity_usdt"]) == state.equity(D("100000"))
    assert D(store.equity_points()[-1]["btc"]) == state.btc
    assert report["trade_count"] == 1
    assert any("новый рыночный снимок не подтверждён" in note for note in report["notes"])
    store.close()


@pytest.mark.parametrize("event", [
    "stop_balance", "stop_filters", "stop_quote", "stop_clock", "stop_before_sdk",
    "slow_filters", "slow_before_sdk", "stale_quote", "new_hour", "spread", "filters", "valid",
])
def test_private_final_guard_posts_only_valid_intent(tmp_path, monkeypatch, event):
    from unittest.mock import Mock

    from babla_bot import runner
    from babla_bot.exchange import BybitClient

    def stop():
        os_signal.getsignal(os_signal.SIGTERM)(os_signal.SIGTERM, None)

    class Market(PublicMarket, BybitClient):
        mode = "demo"
        private = Mock()
        elapsed = 0

        def open_orders(self):
            return []

        def balances(self):
            self.calls.append("balance")
            if event == "stop_balance" and self.calls.count("balance") == 2:
                stop()
            return {"BTC": D(0), "USDT": D(10)}

        def get_instrument(self):
            instrument = super().get_instrument()
            if self.calls.count("get_instrument") == 3:
                if event == "stop_filters":
                    stop()
                if event == "slow_filters":
                    self.now += 16_000
                if event == "filters":
                    return replace(instrument, min_notional=D(12))
            return instrument

        def get_quote(self):
            quote = super().get_quote()
            if self.calls.count("get_instrument") == 3:
                if event == "stop_quote":
                    stop()
                if event == "spread":
                    return replace(quote, ask=self.bid * D("1.01"))
                if event == "stale_quote":
                    return replace(quote, timestamp=self.now - 15_001)
            return quote

        def server_time(self):
            if self.calls.count("server_time") == 2:
                if event == "stop_clock":
                    stop()
                if event == "new_hour":
                    self.now += 1000
            return super().server_time()

        def _call(self, method, **kwargs):
            assert method == "place_order"
            assert self.calls[-3:] == ["get_instrument", "get_quote", "server_time"]
            if event == "stop_before_sdk":
                stop()
            if event == "slow_before_sdk":
                self.elapsed += 16
                self.now += 16_000
            return super()._call(method, **kwargs)

        def find_order(self, link):
            params = self.private.place_order.call_args.kwargs
            return dict(params, orderId="id", orderStatus="New", cumExecQty="0", cumExecValue="0")

        def fills(self, link):
            return []

    market = Market(now=NOW // HOUR_MS * HOUR_MS + HOUR_MS - 500 if event == "new_hour" else NOW)
    market.private.place_order.side_effect = lambda **params: {
        "retCode": 0, "result": {"orderId": "id", "orderLinkId": params["orderLinkId"]}}
    monkeypatch.setattr(runner.time, "time", lambda: market.now / 1000)
    monkeypatch.setattr(runner.time, "monotonic", lambda: market.elapsed)
    monkeypatch.setattr(runner, "signal", lambda *args: "buy")
    sizes = []
    original = runner.size_buy

    def track_size(state, price, instrument, *args):
        sizes.append(instrument.min_notional)
        return original(state, price, instrument, *args)

    monkeypatch.setattr(runner, "size_buy", track_size)
    settings = Settings(mode="demo", data_dir=tmp_path, api_key="dummy", api_secret="dummy")
    run(settings, once=True, client=market)
    if event == "filters":
        assert sizes == [D(1), D(12)]
    db = Storage(tmp_path / "demo.sqlite3", "demo", D(10))
    try:
        if event == "valid":
            market.private.place_order.assert_called_once()
            params = market.private.place_order.call_args.kwargs
            assert "before_post" not in params
            assert db.pending_orders()[0]["link"] == params["orderLinkId"]
            assert db.pending_orders()[0]["status"] == "New"
            assert db.portfolio().btc == 0
            return
        market.private.place_order.assert_not_called()
        assert [row["status"] for row in db.orders()] == ["Cancelled"]
        assert not db.pending_orders() and db.portfolio().cash == D(10)
    finally:
        db.close()


def test_watchdog_warns_once_per_interruption_and_rearms():
    from babla_bot.runner import ProtectionWatchdog

    messages = []
    watchdog = ProtectionWatchdog(5, notify=messages.append, clock=lambda: 0)
    assert watchdog.check(5)
    assert not watchdog.check(6)
    watchdog.check(8)
    assert len(messages) == 1
    watchdog.touch(9)
    assert not watchdog.check(15)
    assert len(messages) == 2


def test_outage_restart_blocks_entries_until_verified_ack(tmp_path, fixed_clock, monkeypatch, capsys):
    from babla_bot.exchange import ExchangeError

    class Offline(PublicMarket):
        def get_quote(self):
            raise ExchangeError("потеря связи")

    settings = Settings(data_dir=tmp_path)
    monkeypatch.setattr("babla_bot.runner.signal", lambda *args: "buy")
    with pytest.raises(ExchangeError):
        run(settings, once=True, client=Offline(), resume_entries=True)
    assert "Контроль позиции прерван" in capsys.readouterr().out
    run(settings, once=True, client=PublicMarket())
    db = Storage(tmp_path / "paper.sqlite3", "paper", 10)
    assert db.get_meta("block_entries") == "1"
    assert db.get_meta("halt_reason") == "потеря связи"
    assert not db.orders()
    assert db.get_meta("last_poll_ts") == str(NOW)
    db.close()
    run(replace(settings, block_entries=True), once=True, client=PublicMarket(), resume_entries=True)
    db = Storage(tmp_path / "paper.sqlite3", "paper", 10)
    assert db.get_meta("block_entries") == "1"
    db.close()
    run(settings, once=True, client=PublicMarket(), resume_entries=True)
    db = Storage(tmp_path / "paper.sqlite3", "paper", 10)
    assert db.get_meta("block_entries") == "0"
    assert not db.get_meta("halt_reason")
    assert not db.orders()
    db.close()


@pytest.mark.parametrize("sig", [os_signal.SIGINT, os_signal.SIGTERM])
def test_shutdown_warns_and_keeps_stop_intent_after_price_recovers(
        tmp_path, fixed_clock, monkeypatch, capsys, sig):
    class StoppingMarket(PublicMarket):
        def get_instrument(self):
            result = super().get_instrument()
            if self.calls.count("get_instrument") == 2:
                os_signal.getsignal(sig)(sig, None)
            return result

    db = Storage(tmp_path / "paper.sqlite3", "paper", 10)
    db.reserve_order("own", "Buy", D(8), NOW - 1000)
    db.apply_fill(Fill("first", "own", "Buy", D(".00008"), D(100000),
                       D(".00000008"), "BTC", NOW - 1000))
    db.update_order("own", "Filled")
    db.set_meta("last_poll_ts", NOW - 180000)
    db.close()
    settings = Settings(data_dir=tmp_path, block_entries=True)
    monkeypatch.setattr("babla_bot.runner.signal", lambda *args: "hold")
    previous = os_signal.getsignal(sig)
    run(settings, once=True, client=StoppingMarket(bid="97000", ask="97001"))
    assert os_signal.getsignal(sig) == previous
    out = capsys.readouterr().out
    assert "без контроля" in out and "программный стоп не работает" in out
    db = Storage(tmp_path / "paper.sqlite3", "paper", 10)
    assert db.get_meta("exit_pending") == "1"
    assert not db.get_meta("block_entries")
    assert not db.get_meta("halt_reason")
    assert len(db.orders()) == 1
    db.halt("ручная сверка")
    db.close()
    run(settings, once=True, client=PublicMarket(bid="102000", ask="102001"))
    db = Storage(tmp_path / "paper.sqlite3", "paper", 10)
    assert [row["side"] for row in db.orders()] == ["Buy", "Sell"]
    assert db.get_meta("block_entries") == "1"
    assert db.get_meta("halt_reason") == "ручная сверка"
    db.close()


def test_gap_below_minimum_retains_exit_until_sellable(tmp_path, fixed_clock, monkeypatch):
    db = Storage(tmp_path / "paper.sqlite3", "paper", 10)
    db.reserve_order("partial", "Buy", D(6), NOW - 1000)
    db.apply_fill(Fill("first", "partial", "Buy", D(".000011"), D(100000),
                       D(".00000001"), "BTC", NOW - 1000))
    db.update_order("partial", "PartiallyFilledCanceled")
    db.halt("ручная сверка")
    db.close()
    settings = Settings(data_dir=tmp_path)
    monkeypatch.setattr("babla_bot.runner.signal", lambda *args: "buy")
    run(settings, once=True, client=PublicMarket(bid="80000", ask="80001"), resume_entries=True)
    db = Storage(tmp_path / "paper.sqlite3", "paper", 10)
    assert db.get_meta("exit_pending") == "1"
    assert db.get_meta("block_entries") == "1"
    assert "сверк" in db.get_meta("dust_warning")
    assert len(db.orders()) == 1
    db.close()
    run(settings, once=True, client=PublicMarket(bid="105000", ask="105001"))
    db = Storage(tmp_path / "paper.sqlite3", "paper", 10)
    assert [row["side"] for row in db.orders()] == ["Buy", "Sell"]
    db.close()


def test_demo_unknown_order_prevents_even_stop_and_manual_unlock(tmp_path, fixed_clock):
    from babla_bot.execution import TradingHalt

    class UnknownMarket(PublicMarket):
        mode = "demo"

        def find_order(self, link):
            assert link == "unknown"
            return None

        def place_market(self, *args, **kwargs):
            pytest.fail("Недопустим повторный POST")

    settings = Settings(mode="demo", data_dir=tmp_path, api_key="dummy", api_secret="dummy")
    db = Storage(tmp_path / "demo.sqlite3", "demo", 10)
    db.reserve_order("own", "Buy", D(8), NOW - 1000)
    db.apply_fill(Fill("first", "own", "Buy", D(".00008"), D(100000),
                       D(".00000008"), "BTC", NOW - 1000))
    db.update_order("own", "Filled")
    db.reserve_order("unknown", "Sell", D(".00007"), NOW - 1)
    db.update_order("unknown", "Unknown")
    db.set_meta("exit_pending", "1")
    db.close()
    for _ in range(2):
        with pytest.raises(TradingHalt, match="неизвестно"):
            run(settings, once=True, client=UnknownMarket(bid="97000", ask="97001"), resume_entries=True)
    db = Storage(tmp_path / "demo.sqlite3", "demo", 10)
    assert db.get_meta("block_entries") == "1"
    assert db.get_meta("exit_pending") == "1"
    assert len(db.orders()) == 2
    assert db.pending_orders()[0]["link"] == "unknown"
    db.close()


def test_manual_resume_poll_only_reconciles_and_does_not_buy(tmp_path, fixed_clock, monkeypatch):
    db = Storage(tmp_path / "paper.sqlite3", "paper", 10)
    db.halt("пауза")
    db.close()
    monkeypatch.setattr("babla_bot.runner.signal", lambda *args: "buy")
    settings = Settings(data_dir=tmp_path)
    run(settings, once=True, resume_entries=True, client=PublicMarket())
    db = Storage(tmp_path / "paper.sqlite3", "paper", 10)
    assert db.get_meta("block_entries") == "0"
    assert not db.orders()
    db.close()
    monkeypatch.setattr("babla_bot.runner.time.time", lambda: (NOW + HOUR_MS) / 1000)
    run(settings, once=True, client=PublicMarket(now=NOW + HOUR_MS))
    db = Storage(tmp_path / "paper.sqlite3", "paper", 10)
    assert [row["side"] for row in db.orders()] == ["Buy"]
    db.close()
