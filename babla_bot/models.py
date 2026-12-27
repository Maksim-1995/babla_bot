"""Shared domain objects. All amounts use Decimal, timestamps UTC milliseconds."""

from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN

EXEC_VALUE_TOLERANCE = Decimal("0.000001")  # USDT rounding only
ZERO = Decimal("0")
ONE = Decimal("1")
HOUR_MS = 3_600_000


def D(value) -> Decimal:
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError("Число должно быть конечным")
    return result


def floor_step(value: Decimal, step: Decimal) -> Decimal:
    if step <= ZERO:
        raise ValueError("Шаг должен быть положительным")
    return (value / step).to_integral_value(rounding=ROUND_DOWN) * step


@dataclass(frozen=True)
class Candle:
    timestamp: int
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal = ZERO


@dataclass(frozen=True)
class Instrument:
    min_notional: Decimal
    qty_step: Decimal
    price_step: Decimal
    min_qty: Decimal = ZERO
    max_qty: Decimal = Decimal("1000000")
    quote_step: Decimal = Decimal("0.00000001")


@dataclass(frozen=True)
class Quote:
    bid: Decimal
    ask: Decimal
    timestamp: int

    @property
    def spread_bps(self) -> Decimal:
        if self.bid <= ZERO or self.ask < self.bid:
            raise ValueError("Некорректный bid/ask")
        return (self.ask - self.bid) / ((self.ask + self.bid) / 2) * 10000


@dataclass
class Portfolio:
    cash: Decimal
    btc: Decimal = ZERO
    cost_basis: Decimal = ZERO
    realized_pnl: Decimal = ZERO
    peak_equity: Decimal = ZERO
    day_start_equity: Decimal = ZERO
    day: str = ""
    trades_today: int = 0
    last_candle: int = 0

    def equity(self, price: Decimal) -> Decimal:
        return self.cash + self.btc * price


@dataclass(frozen=True)
class Fill:
    exec_id: str
    order_link_id: str
    side: str
    qty: Decimal
    price: Decimal
    fee: Decimal
    fee_coin: str
    timestamp: int
    exec_value: Decimal | None = None
    order_id: str | None = None
    symbol: str | None = None
