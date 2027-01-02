"""Explicit live configuration; demonstration limits never enable live."""

import os
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from .models import D, ZERO

MAX_INITIAL_CAPITAL = Decimal("10")
LIVE_CONFIRMATION = "I_UNDERSTAND_REAL_MONEY"

RISK_ENV = {
    "max_position_usdt": "BOT_MAX_POSITION_USDT",
    "risk_per_trade_usdt": "BOT_RISK_PER_TRADE_USDT",
    "stop_pct": "BOT_STOP_PCT",
    "max_daily_loss_usdt": "BOT_MAX_DAILY_LOSS_USDT",
    "max_drawdown_pct": "BOT_MAX_DRAWDOWN_PCT",
    "max_trades_per_day": "BOT_MAX_TRADES_PER_DAY",
    "max_spread_bps": "BOT_MAX_SPREAD_BPS",
    "max_slippage_bps": "BOT_MAX_SLIPPAGE_BPS",
    "fee_rate": "BOT_FEE_RATE",
}


@dataclass(frozen=True)
class Settings:
    mode: str = "paper"
    initial_capital: Decimal = Decimal("10")
    max_position_usdt: Decimal = Decimal("9.50")
    risk_per_trade_usdt: Decimal = Decimal("0.25")
    stop_pct: Decimal = Decimal("0.02")
    max_daily_loss_usdt: Decimal = Decimal("0.50")
    max_drawdown_pct: Decimal = Decimal("0.10")
    max_trades_per_day: int = 4
    max_spread_bps: Decimal = Decimal("10")
    max_slippage_bps: Decimal = Decimal("10")
    fee_rate: Decimal = Decimal("0.001")
    simulation_spread_bps: Decimal = Decimal("2")
    fast_ema: int = 20
    slow_ema: int = 50
    subscription_cost: Decimal = ZERO
    subscription_currency: str = "USD"
    subscription_usdt_per_unit: Decimal | None = None
    server_cost_usdt: Decimal = ZERO
    poll_seconds: int = 30
    watchdog_seconds: int = 60
    data_dir: Path = Path("data")
    api_key: str = field(default="", repr=False)
    api_secret: str = field(default="", repr=False)
    live_confirmed: bool = False
    # Set only by from_env after budget and every live limit were given explicitly.
    limits_confirmed: bool = False
    _explicit_live: bool = field(default=False, init=False, repr=False, compare=False)
    block_entries: bool = False
    experimental_demo: bool = False

    def __post_init__(self):
        decimal_fields = [name for name, value in vars(self).items() if isinstance(value, Decimal)]
        if any(not getattr(self, name).is_finite() for name in decimal_fields):
            raise ValueError("Денежные параметры должны быть конечными числами")
        if self.mode not in {"paper", "demo", "live", "backtest"}:
            raise ValueError("Режим должен быть paper, demo, live или backtest")
        if self.experimental_demo:
            if (self.mode != "demo" or self.initial_capital != 100 or self.max_position_usdt != 25
                    or self.risk_per_trade_usdt != Decimal("0.625")
                    or self.max_daily_loss_usdt != Decimal("0.625")):
                raise ValueError("Experimental требует фиксированный профиль Demo 100/25 USDT")
        elif not ZERO < self.initial_capital <= MAX_INITIAL_CAPITAL:
            raise ValueError("Начальный капитал должен быть больше 0 и не более 10 USDT")
        for name in RISK_ENV:
            value = getattr(self, name)
            if value <= ZERO:
                raise ValueError(f"{RISK_ENV[name]} должен быть положительным")
        if self.max_position_usdt > self.initial_capital:
            raise ValueError("Максимальная позиция не может превышать выделенный бюджет")
        for name in ("stop_pct", "max_drawdown_pct", "fee_rate"):
            if getattr(self, name) >= 1:
                raise ValueError(f"{name} задаётся долей от 0 до 1")
        if not Decimal("1") <= self.max_slippage_bps <= Decimal("1000"):
            raise ValueError("Проскальзывание API: 1..1000 bps")
        if self.max_slippage_bps != self.max_slippage_bps.to_integral_value():
            raise ValueError("Проскальзывание должно быть кратно 1 bps")
        if not 1 <= self.fast_ema < self.slow_ema:
            raise ValueError("Нужно 1 <= fast EMA < slow EMA")
        if self.slow_ema >= 1000:
            raise ValueError("slow EMA должна быть меньше 1000 свечей")
        if self.poll_seconds < 5:
            raise ValueError("Интервал опроса должен быть не меньше 5 секунд")
        if self.watchdog_seconds < 1:
            raise ValueError("Интервал watchdog должен быть положительным")
        if min(self.simulation_spread_bps, self.subscription_cost, self.server_cost_usdt) < ZERO:
            raise ValueError("Издержки не могут быть отрицательными")
        if self.subscription_usdt_per_unit is not None and self.subscription_usdt_per_unit <= ZERO:
            raise ValueError("Курс валюты подписки к USDT должен быть положительным")

    @classmethod
    def from_env(cls, mode="paper", *, live_confirmed=False, budget=None):
        from dotenv import load_dotenv

        load_dotenv(Path.cwd() / ".env", override=False)
        if mode == "live":
            required = ["BOT_INITIAL_CAPITAL_USDT", *RISK_ENV.values()]
            missing = [name for name in required if not os.getenv(name, "").strip()]
            if missing:
                raise ValueError("Live требует явных параметров: " + ", ".join(missing))
            if live_confirmed is not True or os.getenv("BOT_LIVE_CONFIRM") != LIVE_CONFIRMATION:
                raise ValueError("Live требует --confirm-live и BOT_LIVE_CONFIRM=I_UNDERSTAND_REAL_MONEY")
        kwargs = {"mode": mode, "live_confirmed": bool(mode == "live" and live_confirmed),
                  "limits_confirmed": mode == "live"}
        for name, env in RISK_ENV.items():
            if os.getenv(env, "").strip():
                kwargs[name] = int(os.environ[env]) if name == "max_trades_per_day" else D(os.environ[env])
        configured_budget = os.getenv("BOT_INITIAL_CAPITAL_USDT", "").strip()
        if budget is not None:
            if mode == "live" and D(budget) != D(configured_budget):
                raise ValueError("CLI-бюджет live должен совпадать с BOT_INITIAL_CAPITAL_USDT")
            kwargs["initial_capital"] = D(budget)
        elif configured_budget:
            kwargs["initial_capital"] = D(configured_budget)
        if mode != "live" and "max_position_usdt" not in kwargs:
            kwargs["max_position_usdt"] = min(Decimal("9.50"), kwargs.get("initial_capital", MAX_INITIAL_CAPITAL) * Decimal("0.95"))
        decimal_envs = {
            "simulation_spread_bps": "BOT_SIMULATION_SPREAD_BPS",
            "subscription_cost": "SUBSCRIPTION_COST",
            "subscription_usdt_per_unit": "SUBSCRIPTION_USDT_PER_UNIT",
            "server_cost_usdt": "SERVER_COST_USDT",
        }
        for name, env in decimal_envs.items():
            if os.getenv(env, "").strip():
                kwargs[name] = D(os.environ[env])
        for name, env in {"fast_ema": "BOT_FAST_EMA", "slow_ema": "BOT_SLOW_EMA",
                          "poll_seconds": "BOT_POLL_SECONDS",
                          "watchdog_seconds": "BOT_WATCHDOG_SECONDS"}.items():
            if os.getenv(env, "").strip():
                kwargs[name] = int(os.environ[env])
        kwargs["subscription_currency"] = os.getenv("SUBSCRIPTION_CURRENCY") or "USD"
        kwargs["data_dir"] = Path(os.getenv("BOT_DATA_DIR") or "data")
        block = os.getenv("BOT_BLOCK_ENTRIES", "").strip().lower()
        if block not in {"", "0", "false", "no", "off", "1", "true", "yes", "on"}:
            raise ValueError("Некорректный BOT_BLOCK_ENTRIES")
        kwargs["block_entries"] = block in {"1", "true", "yes", "on"}
        if mode in {"demo", "live"}:
            prefix = "BYBIT_DEMO" if mode == "demo" else "BYBIT_LIVE"
            kwargs["api_key"] = os.getenv(f"{prefix}_API_KEY", "")
            kwargs["api_secret"] = os.getenv(f"{prefix}_API_SECRET", "")
            if not kwargs["api_key"] or not kwargs["api_secret"]:
                raise ValueError(f"Нужны локальные {prefix}_API_KEY и {prefix}_API_SECRET")
            other = "BYBIT_LIVE" if mode == "demo" else "BYBIT_DEMO"
            if kwargs["api_key"] == os.getenv(f"{other}_API_KEY"):
                raise ValueError("Demo и Live требуют разных API-ключей")
        settings = cls(**kwargs)
        # init=False deliberately invalidates authorisation on dataclasses.replace.
        if mode == "live":
            object.__setattr__(settings, "_explicit_live", True)
        return settings
