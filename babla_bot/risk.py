"""Conservative sizing reserves both fees, spread, slippage and a stop."""

from datetime import datetime, timezone
from decimal import Decimal

from .models import Instrument, ONE, Portfolio, ZERO, floor_step


class RiskRejected(ValueError):
    pass


def update_day(state: Portfolio, timestamp: int, price: Decimal):
    day = datetime.fromtimestamp(timestamp / 1000, timezone.utc).date().isoformat()
    equity = state.equity(price)
    if state.day != day:
        state.day = day
        state.day_start_equity = equity
        state.trades_today = 0
    state.peak_equity = max(state.peak_equity, equity)


def can_buy(state: Portfolio, price: Decimal, settings, spread_bps=ZERO, *, dust_qty=ZERO) -> str | None:
    if price <= ZERO:
        return "Недостоверная цена"
    if state.btc > ZERO and state.btc >= dust_qty:
        return "Уже есть позиция BTC; допускается только одна"
    if spread_bps > settings.max_spread_bps:
        return "Спред превышает лимит"
    equity = state.equity(price)
    if state.day_start_equity - equity >= settings.max_daily_loss_usdt:
        return "Достигнут дневной лимит убытка"
    if state.peak_equity > ZERO and (state.peak_equity - equity) / state.peak_equity >= settings.max_drawdown_pct:
        return "Достигнут лимит просадки"
    if state.trades_today >= settings.max_trades_per_day:
        return "Достигнут лимит заявок за день"
    return None


def sell_quantity(btc: Decimal, price: Decimal, instrument: Instrument, fee_rate: Decimal,
                  *, reserve_base_fee: bool = True) -> Decimal | None:
    """Single sell-size rule: optional BTC fee reserve and exchange filters."""
    if price <= ZERO or btc <= ZERO:
        return None
    base = btc / (ONE + fee_rate) if reserve_base_fee else btc
    qty = floor_step(min(base, instrument.max_qty), instrument.qty_step)
    value = floor_step(qty * price, instrument.quote_step)
    if qty <= ZERO or qty < instrument.min_qty or value < instrument.min_notional:
        return None
    return qty


def is_unsellable_dust(btc: Decimal, price: Decimal, instrument: Instrument,
                       fee_rate: Decimal = ZERO) -> bool:
    """True when a non-zero BTC remainder cannot be sold under current filters."""
    if btc <= ZERO:
        return False
    if price <= ZERO:
        return True
    return sell_quantity(btc, price, instrument, fee_rate, reserve_base_fee=True) is None


def buy_fill(quote_amount: Decimal, price: Decimal, instrument: Instrument) -> tuple[Decimal, Decimal]:
    """Single full-fill rule for quoteCoin market Buy: base qty and spent quote."""
    if quote_amount <= ZERO or price <= ZERO:
        return ZERO, ZERO
    quote_amount = floor_step(quote_amount, instrument.quote_step)
    base = floor_step(quote_amount / price, instrument.qty_step)
    if base <= ZERO:
        return ZERO, ZERO
    base = min(base, instrument.max_qty)
    return base, base * price


def buy_notional(notional: Decimal, price: Decimal, instrument: Instrument, settings,
                 spread_bps=ZERO, *, state: Portfolio) -> Decimal:
    """Validate that a quoteCoin Buy can be entered and stopped out safely."""
    if price <= ZERO or notional <= ZERO:
        raise RiskRejected("Размер после комиссий/округления меньше минимума Bybit; бюджет не увеличивается")
    slippage = settings.max_slippage_bps / 10000
    # Reserve enough for the adverse API execution boundary and quote fee.
    worst_price = price * (ONE + slippage)
    qty = floor_step(min(notional / worst_price, instrument.max_qty), instrument.qty_step)
    quote_amount = floor_step(qty * worst_price, instrument.quote_step)
    check_buy_exit(quote_amount, worst_price, instrument, settings, spread_bps, state)
    return quote_amount


def check_buy_exit(quote_amount: Decimal, worst_price: Decimal, instrument: Instrument,
                   settings, spread_bps: Decimal, state: Portfolio) -> None:
    """Check the exact submitted amount, including the cost basis of owned dust."""
    base, value = buy_fill(quote_amount, worst_price, instrument)
    if (base < instrument.min_qty or base <= ZERO or quote_amount < instrument.min_notional
            or floor_step(value, instrument.quote_step) < instrument.min_notional):
        raise RiskRejected("Размер после комиссий/округления меньше минимума Bybit; бюджет не увеличивается")
    fee = settings.fee_rate
    received = base * (ONE - fee) + state.btc
    entry_price = (value + state.cost_basis) / received
    stop_price = entry_price * (ONE - settings.stop_pct)
    exit_price = floor_step(stop_price * (ONE - settings.max_slippage_bps / 10000)
                            * (ONE - spread_bps / 10000), instrument.price_step)
    sellable = sell_quantity(received, exit_price, instrument, fee)
    if sellable is None or received / (ONE + fee) >= instrument.max_qty + instrument.qty_step:
        raise RiskRejected(
            "Расчётный выход по стопу после комиссий и округления вне лимитов Bybit; вход пропущен без увеличения бюджета")


def size_buy(state: Portfolio, price: Decimal, instrument: Instrument, settings, spread_bps=ZERO,
             *, max_notional: Decimal | None = None) -> Decimal:
    # Unsellable dust may join the next entry; its value stays inside every cap.
    dust_qty = (state.btc + instrument.qty_step
                if is_unsellable_dust(state.btc, price, instrument, settings.fee_rate) else ZERO)
    reason = can_buy(state, price, settings, spread_bps, dust_qty=dust_qty)
    if reason:
        raise RiskRejected(reason)
    fee = settings.fee_rate
    slippage = settings.max_slippage_bps / 10000
    spread = spread_bps / 10000
    loss_fraction = settings.stop_pct + 2 * fee + 2 * slippage + spread
    existing_value = max(state.cost_basis, state.btc * price)
    limits = [
        state.cash / (ONE + fee),
        (settings.initial_capital - existing_value) / (ONE + fee),
        (settings.max_position_usdt - existing_value) / (ONE + fee),
        settings.risk_per_trade_usdt / loss_fraction - existing_value,
    ]
    if max_notional is not None:
        limits.append(max_notional)
    notional = min(limits)
    return buy_notional(notional, price, instrument, settings, spread_bps, state=state)
