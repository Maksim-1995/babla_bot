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
        fee_calls = 0
        time_calls = 0

        def fee_rate(self):
            self.fee_calls += 1
            return D("0.001") if self.fee_calls == 1 else D("0.002")

        def server_time(self):
            self.time_calls += 1
            return self.now + self.time_calls * 100

    class FakeExecutor:
        def __init__(self, client, storage, slippage_bps, *, fee_rate, instrument):
            self.fee_rate = fee_rate
            self.instrument = instrument

        def recover(self):
            pass

        def reconcile(self):
            pass

        def submit(self, side, qty, timestamp):
            submissions.append((side, qty, timestamp, self.fee_rate))
            return "offline-fake-order"

    monkeypatch.setattr("babla_bot.execution.Executor", FakeExecutor)
    monkeypatch.setattr("babla_bot.runner.signal", lambda *args: "buy")
    settings = replace(Settings(), mode="live", data_dir=tmp_path, api_key="fake-key", api_secret="fake-secret")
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
