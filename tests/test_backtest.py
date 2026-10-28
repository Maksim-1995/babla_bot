from dataclasses import replace
from datetime import datetime, timezone

import pytest

from babla_bot.backtest import _simulate, load_candles, run_backtest, save_candles, validate_candles
from babla_bot.config import Settings
from babla_bot.models import Candle, D, HOUR_MS, Instrument, Portfolio, ZERO
from babla_bot.reporting import build_report


def market(prices, *, first=0):
    return [Candle(first + i * HOUR_MS, D(p), D(p) * D("1.01"), D(p) * D(".99"), D(p), D("1")) for i, p in enumerate(prices)]


@pytest.fixture
def settings():
    return Settings(mode="backtest", fast_ema=2, slow_ema=3, risk_per_trade_usdt=D("9"), max_position_usdt=D("9"),
                    stop_pct=D(".5"), max_slippage_bps=D("1"), simulation_spread_bps=ZERO)


@pytest.fixture
def instrument():
    return Instrument(D(".01"), D(".000001"), D(".01"))


def test_signal_fills_next_open_instead_of_previous_close(settings, instrument):
    candles = market([100, 90, 80, 70, 60, 120, 121, 122, 123])
    candles[6] = Candle(6 * HOUR_MS, D("200"), D("201"), D("120"), D("121"))
    report = _simulate(candles, [], settings, instrument)
    buy = next(trade for trade in report["trades"] if trade["side"] == "Buy")
    assert buy["timestamp"] == 6 * HOUR_MS
    assert D(buy["price"]) == D("200.02")
    assert D(buy["price"]) != candles[5].close


def test_later_prices_cannot_change_earlier_trades(settings, instrument):
    initial = market([100, 90, 80, 70, 60, 120, 121, 122, 123])
    longer = initial + market([300, 250, 230, 100], first=len(initial) * HOUR_MS)
    first = _simulate(initial, [], settings, instrument)
    second = _simulate(longer, [], settings, instrument)
    old_trades = [trade for trade in second["trades"] if trade["timestamp"] < len(initial) * HOUR_MS]
    assert first["trades"] == old_trades


def test_gap_through_stop_uses_worse_open_and_pays_exit_costs(settings, instrument):
    candles = market([100, 90, 80, 70, 60, 120, 121, 40, 45])
    report = _simulate(candles, [], settings, instrument)
    stop = next(trade for trade in report["trades"] if trade["reason"] == "STOP")
    assert stop["timestamp"] == 7 * HOUR_MS
    assert D(stop["price"]) == D("40") * D(".9999")
    assert D(stop["fee"]) > ZERO
    assert D(report["realized_pnl_usdt"]) < ZERO
    assert report["conclusion"].startswith("На этом периоде стратегия убыточна")


def test_higher_costs_reduce_buy_and_hold_profit(settings, instrument):
    candles = market([100, 90, 80, 70, 60, 120, 121, 122, 123])
    cheap = _simulate(candles, [], settings, instrument)
    expensive = _simulate(candles, [], replace(settings, fee_rate=D(".005"), simulation_spread_bps=D("5")), instrument)
    assert D(expensive["benchmarks"]["buy_and_hold_profit_usdt"]) < D(cheap["benchmarks"]["buy_and_hold_profit_usdt"])


def test_development_validation_are_separate_and_validation_uses_past_warmup(settings, instrument):
    candles = market([100, 90, 80, 70, 60, 120, 121, 122, 123, 124])
    report = run_backtest(candles, settings, instrument, D(".6"))
    assert report["development"]["trade_count"] == 0
    assert report["validation"]["warmup_candles"] == 6
    assert report["validation"]["initial_capital_usdt"] == "10"
    assert report["validation"]["trades"][0]["timestamp"] == candles[6].timestamp


@pytest.mark.parametrize("kind", ["duplicate", "gap", "unsorted", "bad_ohlc"])
def test_rejects_invalid_ohlc_or_time(kind):
    candles = market([100, 110, 120])
    if kind == "duplicate":
        candles[1] = replace(candles[1], timestamp=0)
    elif kind == "gap":
        candles[1] = replace(candles[1], timestamp=2 * HOUR_MS)
    elif kind == "unsorted":
        candles.reverse()
    else:
        candles[1] = replace(candles[1], low=D("999"))
    with pytest.raises(ValueError):
        validate_candles(candles)


def test_csv_round_trip_and_strict_schema(tmp_path):
    path = tmp_path / "candles.csv"
    candles = market([100, 110, 120])
    save_candles(path, candles)
    assert load_candles(path) == candles
    path.write_text("time,open\n0,1\n")
    with pytest.raises(ValueError, match="CSV должен"):
        load_candles(path)


def test_subscription_fx_is_not_assumed(settings):
    state = Portfolio(cash=D("10"))
    report = build_report([], state, D("10"), replace(settings, subscription_cost=D("20")), [])
    assert report["subscription"]["cost_usdt"] is None
    assert report["subscription"]["required_monthly_return_pct"] is None
    report = build_report([], state, D("10"), replace(settings, subscription_cost=D("20"), subscription_usdt_per_unit=D("1")), [])
    assert D(report["subscription"]["required_monthly_return_pct"]) == D("200")


def test_missing_subscription_price_does_not_become_a_free_target(settings):
    report = build_report([], Portfolio(cash=D("10")), D("10"),
                          replace(settings, subscription_currency="USDT"), [])
    assert report["subscription"]["cost_usdt"] is None
    assert report["subscription"]["required_monthly_return_pct"] is None
    assert report["subscription"]["months_covered_by_realized_profit"] == []


def test_partial_month_is_not_counted_as_subscription_coverage(settings):
    state = Portfolio(cash=D("30"), realized_pnl=D("20"))
    points = [{"timestamp": HOUR_MS * i, "equity": D("10") + D(i), "cash": D("10") + D(i),
               "btc": ZERO, "realized_pnl": D(i)} for i in range(21)]
    report = build_report(points, state, D("10"), replace(settings, subscription_cost=D("1"), subscription_currency="USDT"), [])
    assert not report["months"][0]["complete_month"]
    assert report["subscription"]["months_covered_by_realized_profit"] == []


def test_full_month_realized_profit_can_cover_subscription(settings):
    start = int(datetime(2025, 2, 1, tzinfo=timezone.utc).timestamp() * 1000)
    points = [{"timestamp": start + HOUR_MS * i, "equity": D("10") + D(i) / 1000,
               "realized_pnl": D(i) / 1000} for i in range(28 * 24 + 1)]
    state = Portfolio(cash=D("10.672"), realized_pnl=D(".672"))
    report = build_report(points, state, D("10"), replace(settings, subscription_cost=D(".5"), subscription_currency="USDT"), [])
    assert report["months"][0]["complete_month"]
    assert report["subscription"]["months_covered_by_realized_profit"] == ["2025-02"]


def test_capital_limit_also_applies_to_direct_backtest_call(settings, instrument):
    # An object bypassing Settings validation still cannot bypass the engine.
    object.__setattr__(settings, "initial_capital", D("10.01"))
    with pytest.raises(ValueError, match="не более 10"):
        run_backtest(market([100] * 10), settings, instrument)


def test_report_accepts_initial_balance_and_fill_with_same_timestamp(settings):
    state = Portfolio(cash=D("9"), btc=D(".009"), cost_basis=D("1"))
    points = [{"timestamp": HOUR_MS, "equity": D("10"), "realized_pnl": ZERO},
              {"timestamp": HOUR_MS, "equity": D("9.9"), "realized_pnl": ZERO}]
    report = build_report(points, state, D("10"), settings, [])
    assert D(report["net_profit_usdt"]) == D("-.1")


def test_frequent_runtime_points_do_not_fake_thirty_days_of_history(settings):
    state = Portfolio(cash=D("10"))
    points = [{"timestamp": 30000 * i, "equity": D("10"), "realized_pnl": ZERO} for i in range(721)]
    report = build_report(points, state, D("10"), settings, [])
    assert any("короче 30 дней" in note for note in report["notes"])


def test_runtime_month_boundaries_have_explicit_tolerance_marker(settings):
    month_start = int(datetime(2025, 2, 1, tzinfo=timezone.utc).timestamp() * 1000)
    points = [{"timestamp": month_start - 10000 + HOUR_MS * i, "equity": D("10") + D(i) / 1000,
               "realized_pnl": D(i) / 1000} for i in range(28 * 24 + 2)]
    state = Portfolio(cash=D("10.673"), realized_pnl=D(".673"))
    report = build_report(points, state, D("10"), replace(settings, subscription_cost=D(".5"), subscription_currency="USDT"), [])
    february = next(month for month in report["months"] if month["month"] == "2025-02")
    assert february["complete_month"]
    assert february["boundary_estimate"]
    assert report["subscription"]["months_covered_by_realized_profit"] == ["2025-02"]


def test_fee_dust_does_not_permanently_disable_later_entries(settings, instrument):
    settings = replace(settings, max_daily_loss_usdt=D("9"), max_drawdown_pct=D(".9"),
                       max_trades_per_day=20, stop_pct=D(".9"))
    candles = market([100, 90, 80, 70, 60, 120, 121, 122, 60, 50, 45, 100, 120, 121])
    report = _simulate(candles, [], settings, instrument)
    buys = [trade for trade in report["trades"] if trade["side"] == "Buy"]
    assert len(buys) == 2
    assert buys[0]["timestamp"] < buys[1]["timestamp"]


def test_fills_at_exact_month_boundary_belong_to_new_month(settings):
    start = int(datetime(2025, 2, 1, tzinfo=timezone.utc).timestamp() * 1000)
    points = [{"timestamp": start, "equity": D("10"), "realized_pnl": ZERO},
              {"timestamp": start, "equity": D("9.9"), "realized_pnl": ZERO}]
    points.extend({"timestamp": start + HOUR_MS * i, "equity": D("9.9") + D(i) / 1000,
                   "realized_pnl": D(i) / 1000} for i in range(1, 28 * 24 + 1))
    end = start + HOUR_MS * 28 * 24
    points.append({"timestamp": end, "equity": D("10.552"), "realized_pnl": D(".672")})
    state = Portfolio(cash=D("10.552"), realized_pnl=D(".672"))
    report = build_report(points, state, D("10"), settings, [])
    february = next(month for month in report["months"] if month["month"] == "2025-02")
    march = next(month for month in report["months"] if month["month"] == "2025-03")
    assert D(february["net_profit_usdt"]) == D(".572")
    assert D(march["net_profit_usdt"]) == D("-.02")
    assert sum(D(month["net_profit_usdt"]) for month in report["months"]) == D(report["net_profit_usdt"])
