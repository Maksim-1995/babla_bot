"""Conservative sizing reserves both fees, spread, slippage and a stop."""

from datetime import datetime, timezone
from decimal import Decimal

from .models import Instrument, Portfolio, ZERO, floor_step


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


def size_buy(state: Portfolio, price: Decimal, instrument: Instrument, settings, spread_bps=ZERO) -> Decimal:
    dust_qty = max(instrument.qty_step, instrument.min_notional / price) if price > ZERO else ZERO
    reason = can_buy(state, price, settings, spread_bps, dust_qty=dust_qty)
    if reason:
        raise RiskRejected(reason)
    fee = settings.fee_rate
    slippage = settings.max_slippage_bps / 10000
    spread = spread_bps / 10000
    loss_fraction = settings.stop_pct + 2 * fee + 2 * slippage + spread
    existing_value = state.btc * price
    notional = min(
        state.cash / (1 + fee),
        (settings.initial_capital - existing_value) / (1 + fee),
        (settings.max_position_usdt - existing_value) / (1 + fee),
        settings.risk_per_trade_usdt / loss_fraction,
    )
    # Reserve enough for the adverse API execution boundary and quote fee.
    worst_price = price * (1 + slippage)
    qty = floor_step(min(notional / worst_price, instrument.max_qty), instrument.qty_step)
    quote_amount = floor_step(qty * worst_price, getattr(instrument, "quote_step", Decimal("0.00000001")))
    if qty < instrument.min_qty or quote_amount < instrument.min_notional or qty <= ZERO:
        raise RiskRejected("Размер после комиссий/округления меньше минимума Bybit; бюджет не увеличивается")
    return quote_amount
