"""Safety checks for configuration, strategy and deterministic risk arithmetic."""

import os
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from babla_bot.config import LIVE_CONFIRMATION, RISK_ENV, Settings
from babla_bot.models import Candle, D, HOUR_MS, Instrument, Portfolio, Quote, floor_step
from babla_bot.risk import RiskRejected, can_buy, size_buy, update_day
from babla_bot.strategy import ema_values, signal


@pytest.fixture
def clean_env(monkeypatch):
    """Never read a real developer key or .env while exercising launch guards."""
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)
    for key in tuple(os.environ):
        if key.startswith(("BOT_", "BYBIT_", "SUBSCRIPTION_", "SERVER_")):
            monkeypatch.delenv(key)
    return monkeypatch


def live_env(monkeypatch):
    settings = Settings()
    monkeypatch.setenv("BOT_INITIAL_CAPITAL_USDT", "10")
    for field, name in RISK_ENV.items():
        monkeypatch.setenv(name, str(getattr(settings, field)))
    monkeypatch.setenv("BOT_LIVE_CONFIRM", LIVE_CONFIRMATION)
    monkeypatch.setenv("BYBIT_LIVE_API_KEY", "local-live-key")
    monkeypatch.setenv("BYBIT_LIVE_API_SECRET", "local-live-secret")


def candles(closes):
    return [Candle(i * HOUR_MS, D(v), D(v), D(v), D(v)) for i, v in enumerate(closes)]


def test_default_mode_is_paper_and_never_loads_private_keys(clean_env):
    clean_env.setenv("BYBIT_LIVE_API_KEY", "must-not-load")
    clean_env.setenv("BYBIT_LIVE_API_SECRET", "must-not-load")
    settings = Settings.from_env()
    assert settings.mode == "paper"
    assert settings.initial_capital == D("10")
    assert settings.api_key == settings.api_secret == ""


@pytest.mark.parametrize("capital", ["0", "-1", "10.00000001", "100"])
@pytest.mark.parametrize("mode", ["paper", "backtest", "demo", "live"])
def test_capital_limit_applies_to_every_mode(capital, mode):
    with pytest.raises(ValueError, match="10 USDT"):
        Settings(mode=mode, initial_capital=D(capital))


def test_lower_budget_adapts_paper_position_size(clean_env):
    settings = Settings.from_env(budget="2")
    assert settings.initial_capital == D("2")
    assert settings.max_position_usdt <= settings.initial_capital


def test_live_cannot_start_with_demonstration_defaults(clean_env):
    with pytest.raises(ValueError, match="явных параметров"):
        Settings.from_env("live", live_confirmed=True)


@pytest.mark.parametrize("missing", ["BOT_INITIAL_CAPITAL_USDT", *RISK_ENV.values()])
def test_live_requires_each_budget_and_risk_setting(clean_env, missing):
    live_env(clean_env)
    clean_env.delenv(missing)
    with pytest.raises(ValueError, match=missing):
        Settings.from_env("live", live_confirmed=True)


@pytest.mark.parametrize("flag,confirmation", [(False, LIVE_CONFIRMATION), (True, ""), (True, "true")])
def test_live_requires_both_confirmation_mechanisms(clean_env, flag, confirmation):
    live_env(clean_env)
    clean_env.setenv("BOT_LIVE_CONFIRM", confirmation)
    with pytest.raises(ValueError, match="confirm-live"):
        Settings.from_env("live", live_confirmed=flag)


def test_live_uses_only_live_credentials_and_hides_secrets_in_repr(clean_env):
    live_env(clean_env)
    clean_env.setenv("BYBIT_DEMO_API_KEY", "local-demo-key")
    clean_env.setenv("BYBIT_DEMO_API_SECRET", "local-demo-secret")
    settings = Settings.from_env("live", live_confirmed=True)
    assert settings.api_key == "local-live-key"
    assert settings.api_secret == "local-live-secret"
    assert "local-live" not in repr(settings)


def test_demo_cannot_fall_back_to_live_credentials(clean_env):
    live_env(clean_env)
    with pytest.raises(ValueError, match="BYBIT_DEMO_API_KEY"):
        Settings.from_env("demo")
    clean_env.setenv("BYBIT_DEMO_API_KEY", "local-demo-key")
    clean_env.setenv("BYBIT_DEMO_API_SECRET", "local-demo-secret")
    settings = Settings.from_env("demo")
    assert settings.api_key == "local-demo-key"
    assert settings.api_secret == "local-demo-secret"


def test_live_budget_override_cannot_replace_explicit_environment_budget(clean_env):
    live_env(clean_env)
    with pytest.raises(ValueError, match="совпадать"):
        Settings.from_env("live", live_confirmed=True, budget="9")


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_environment_numeric_parser_rejects_non_finite_amounts(value):
    with pytest.raises(ValueError, match="конечным"):
        D(value)


@pytest.mark.parametrize("field", ["initial_capital", "fee_rate", "stop_pct", "subscription_cost"])
def test_direct_settings_cannot_contain_nan(field):
    with pytest.raises(ValueError, match="конечными"):
        replace(Settings(), **{field: Decimal("NaN")})


def test_decimal_step_rounding_does_not_round_up():
    assert floor_step(D("0.000099999"), D("0.000001")) == D("0.000099")
    assert floor_step(D("0.000100"), D("0.000001")) == D("0.000100")


def test_buy_sizing_preserves_budget_fees_and_exchange_step():
    settings = Settings()
    state = Portfolio(cash=D("10"), peak_equity=D("10"), day_start_equity=D("10"))
    instrument = Instrument(D("1"), D("0.000001"), D("0.01"))
    price = D("100000")
    quote_amount = size_buy(state, price, instrument, settings, D("2"))
    worst_price = price * (1 + settings.max_slippage_bps / 10000)
    assert isinstance(quote_amount, Decimal)
    assert quote_amount * (1 + settings.fee_rate) <= state.cash
    assert quote_amount * (1 + settings.fee_rate) <= settings.max_position_usdt
    assert (quote_amount / worst_price) % instrument.qty_step == 0


def test_trade_risk_budget_restricts_size_before_total_capital():
    settings = replace(Settings(), risk_per_trade_usdt=D("0.01"))
    instrument = Instrument(D("0.001"), D("0.00000001"), D("0.01"))
    amount = size_buy(Portfolio(cash=D("10")), D("100000"), instrument, settings, D("2"))
    loss_fraction = settings.stop_pct + 2 * settings.fee_rate + 2 * settings.max_slippage_bps / 10000 + D("2") / 10000
    assert amount * loss_fraction <= settings.risk_per_trade_usdt
    assert amount < D("1")


def test_current_cash_limits_buy_even_if_wallet_initial_budget_is_larger():
    settings = replace(Settings(), max_position_usdt=D("10"))
    instrument = Instrument(D("0.01"), D("0.00000001"), D("0.01"))
    state = Portfolio(cash=D("3"))
    amount = size_buy(state, D("100000"), instrument, settings)
    assert amount * (1 + settings.fee_rate) <= D("3")


def test_realized_profit_cannot_expand_bot_capital_allocation():
    settings = replace(Settings(), max_position_usdt=D("10"), risk_per_trade_usdt=D("10"))
    instrument = Instrument(D("1"), D("0.00000001"), D("0.01"))
    amount = size_buy(Portfolio(cash=D("25")), D("100000"), instrument, settings)
    assert amount * (1 + settings.fee_rate) <= D("10")


def test_owned_unsellable_dust_allows_next_entry_and_counts_toward_position_cap():
    settings = Settings()
    instrument = Instrument(D("1"), D("0.000001"), D("0.01"))
    state = Portfolio(cash=D("9.70"), btc=D("0.00000008"), cost_basis=D("0.008"))
    amount = size_buy(state, D("100000"), instrument, settings)
    assert amount > 0
    assert amount * (1 + settings.fee_rate) + state.btc * D("100000") <= settings.max_position_usdt
    assert state.btc == D("0.00000008")  # Sizing must preserve owned BTC.


@pytest.mark.parametrize("instrument", [
    Instrument(D("10"), D("0.000001"), D("0.01")),
    Instrument(D("1"), D("0.000001"), D("0.01"), min_qty=D("0.001")),
    Instrument(D("1"), D("0.001"), D("0.01")),
])
def test_exchange_minimum_skips_purchase_without_increasing_budget(instrument):
    with pytest.raises(RiskRejected, match="минимума"):
        size_buy(Portfolio(cash=D("10")), D("100000"), instrument, Settings())


@pytest.mark.parametrize("state,spread,reason", [
    (Portfolio(cash=D("9.5"), day_start_equity=D("10")), D("0"), "дневной"),
    (Portfolio(cash=D("9"), peak_equity=D("10")), D("0"), "просадки"),
    (Portfolio(cash=D("10"), trades_today=4), D("0"), "заявок"),
    (Portfolio(cash=D("10")), D("10.00001"), "Спред"),
    (Portfolio(cash=D("5"), btc=D("0.00005")), D("0"), "одна"),
])
def test_risk_limits_block_new_buy_at_limit_boundary(state, spread, reason):
    assert reason in can_buy(state, D("100000"), Settings(), spread)


def test_spread_at_exact_limit_is_permitted():
    assert can_buy(Portfolio(cash=D("10")), D("100000"), Settings(), D("10")) is None


def test_utc_day_boundary_resets_daily_limit_without_resetting_drawdown():
    before = int(datetime(2026, 10, 28, 23, 59, tzinfo=timezone.utc).timestamp() * 1000)
    state = Portfolio(cash=D("9.8"), peak_equity=D("10"), day_start_equity=D("10"), day="2026-10-28", trades_today=4)
    update_day(state, before, D("100000"))
    assert state.trades_today == 4
    update_day(state, before + 60_000, D("100000"))
    assert state.day == "2026-10-29"
    assert state.day_start_equity == D("9.8")
    assert state.trades_today == 0
    assert state.peak_equity == D("10")


def test_ema_cross_needs_sufficient_history_and_uses_only_passed_candles():
    prefix = candles(["100", "100", "100"])
    assert signal(prefix, fast=2, slow=3) == "hold"
    assert signal(prefix + candles(["101"]), fast=2, slow=3) == "buy"
    assert signal(prefix + candles(["99"]), fast=2, slow=3) == "sell"
    assert signal(prefix, fast=2, slow=3) == "hold"


def test_ema_signal_does_not_repeat_after_crossover():
    assert signal(candles(["100", "100", "100", "101", "102"]), fast=2, slow=3) == "hold"


def test_ema_arithmetic_uses_decimal():
    assert ema_values([D("1"), D("2"), D("3")], period=3) == [D("1"), D("1.5"), D("2.25")]


@pytest.mark.parametrize("bid,ask", [("0", "1"), ("100", "99")])
def test_invalid_quote_cannot_be_used_for_risk_assessment(bid, ask):
    with pytest.raises(ValueError, match="bid/ask"):
        _ = Quote(D(bid), D(ask), 0).spread_bps


def test_stop_below_minimum_rejects_valid_entry_without_increasing_capital():
    settings = replace(Settings(), initial_capital=D("5.10"), max_position_usdt=D("5.10"))
    instrument = Instrument(D(5), D(".000001"), D(".1"), quote_step=D(".0000001"))
    with pytest.raises(RiskRejected, match="стопу"):
        size_buy(Portfolio(cash=D("5.10")), D(50000), instrument, settings)


def test_combined_stop_includes_dust_cost_and_quantity():
    from babla_bot.risk import check_buy_exit

    instrument = Instrument(D(5), D(".000001"), D(".1"))
    args = D("5.1"), D(50000), instrument, Settings(), D(0)
    with pytest.raises(RiskRejected, match="стопу"):
        check_buy_exit(*args, Portfolio(cash=D(10)))
    check_buy_exit(*args, Portfolio(cash=D(9), btc=D(".000002"), cost_basis=D(".10")))
    with pytest.raises(RiskRejected, match="стопу"):
        check_buy_exit(*args, Portfolio(cash=D(9), btc=D(".000002"), cost_basis=D(".01")))


def test_live_flags_alone_cannot_authorize_default_limits(clean_env, tmp_path):
    from babla_bot.execution import validate_private_settings
    from babla_bot.runner import run

    settings = replace(Settings(), mode="live", api_key="fake", api_secret="fake-secret",
                       data_dir=tmp_path, live_confirmed=True, limits_confirmed=True)
    with pytest.raises(PermissionError):
        validate_private_settings(settings)
    with pytest.raises(PermissionError):
        run(settings, once=True)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", ["demo", "live"])
def test_direct_private_construction_fails_before_sdk(clean_env, mode, monkeypatch):
    from unittest.mock import Mock
    from babla_bot.exchange import BybitClient
    from babla_bot.execution import Executor, PaperExecutor
    from babla_bot.storage import Storage

    sdk = Mock()
    monkeypatch.setattr("pybit.unified_trading.HTTP", sdk)
    with pytest.raises(PermissionError):
        BybitClient(mode, "fake", "secret", live_confirmed=True)
    sdk.assert_not_called()
    storage = Storage(":memory:", mode, D(10))
    try:
        with pytest.raises(PermissionError):
            Executor(Mock(), storage, D(5))
        with pytest.raises(PermissionError):
            PaperExecutor(storage, D(".001"), D(5))
    finally:
        storage.close()


def test_only_explicit_live_configuration_survives_private_gate(clean_env):
    from babla_bot.execution import validate_private_settings

    live_env(clean_env)
    settings = Settings.from_env("live", live_confirmed=True)
    assert validate_private_settings(settings) is settings
    with pytest.raises(PermissionError):
        validate_private_settings(replace(settings, max_trades_per_day=100))
    clean_env.setenv("BYBIT_DEMO_API_KEY", settings.api_key)
    with pytest.raises(ValueError, match="разных"):
        Settings.from_env("live", live_confirmed=True)


@pytest.mark.parametrize("field", ["BOT_INITIAL_CAPITAL_USDT", *RISK_ENV.values()])
def test_missing_single_live_limit_denies_launch(clean_env, field):
    live_env(clean_env)
    clean_env.delenv(field)
    with pytest.raises(ValueError, match=field):
        Settings.from_env("live", live_confirmed=True)


def test_stop_rounds_quote_and_reserves_sell_fee_before_minimum():
    from babla_bot.risk import sell_quantity

    instrument = Instrument(D("5.005"), D(".000001"), D(".1"), quote_step=D(".01"))
    assert sell_quantity(D(".0001001"), D("50050"), instrument, D(".001")) is None
    assert sell_quantity(D(".0001001"), D("50100"), instrument, D(".001")) == D(".000100")
    assert sell_quantity(D(".0001000"), D("50100"), instrument, D(".001")) is None


def test_cli_resume_does_not_confirm_live_or_change_mode(clean_env, monkeypatch):
    from babla_bot.cli import main

    seen = []
    monkeypatch.setattr("babla_bot.runner.run", lambda settings, **kw: seen.append((settings.mode, kw)))
    live_env(clean_env)
    assert main(["live", "--resume-entries"]) == 2
    assert not seen
    assert main(["paper", "--resume-entries", "--once"]) == 0
    assert seen == [("paper", {"once": True, "max_iterations": None, "resume_entries": True})]


def test_invalid_operator_block_flag_fails_closed(clean_env):
    clean_env.setenv("BOT_BLOCK_ENTRIES", "treu")
    with pytest.raises(ValueError, match="BOT_BLOCK_ENTRIES"):
        Settings.from_env("paper")
