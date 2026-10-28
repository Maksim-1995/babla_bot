"""Economic reports; money remains Decimal until the JSON boundary."""

from __future__ import annotations

from collections import defaultdict
from bisect import bisect_left
from datetime import datetime, timezone
from decimal import Decimal
from typing import TYPE_CHECKING

from .models import D, HOUR_MS, ONE, ZERO, Portfolio

if TYPE_CHECKING:
    from .config import Settings


def json_ready(value):
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def _utc(timestamp: int) -> datetime:
    return datetime.fromtimestamp(timestamp / 1000, timezone.utc)


def _month_bounds(month: str) -> tuple[int, int]:
    start = datetime.strptime(month, "%Y-%m").replace(tzinfo=timezone.utc)
    end = start.replace(year=start.year + 1, month=1) if start.month == 12 else start.replace(month=start.month + 1)
    return int(start.timestamp() * 1000), int(end.timestamp() * 1000)


def _boundary_index(timestamps: list[int], boundary: int) -> int:
    index = bisect_left(timestamps, boundary)
    # At an exact boundary, the first snapshot is the balance before any
    # instantaneous fill at that boundary. Its fee belongs to the new month.
    if index < len(timestamps) and timestamps[index] == boundary:
        return index
    return index - 1


def build_report(
    points: list[dict],
    state: Portfolio,
    initial_capital: Decimal,
    settings: Settings,
    trades: list[dict] | None = None,
) -> dict:
    """Report paid trading costs, open inventory and explicit currency assumptions.

    `points` include the initial balance and subsequent observations. A calendar
    month counts towards subscription coverage only when observations span it,
    boundaries are known within the polling tolerance and data are continuous.
    """
    if not ZERO < initial_capital <= D("10"):
        raise ValueError("Начальный капитал должен быть больше 0 и не более 10 USDT")
    trades = trades or []
    for previous, current in zip(points, points[1:]):
        if int(current["timestamp"]) < int(previous["timestamp"]):
            raise ValueError("Наблюдения отчёта не могут убывать по времени")
    final_equity = D(points[-1]["equity"]) if points else state.cash
    net_profit = final_equity - initial_capital
    unrealized = final_equity - state.cash - state.cost_basis
    peak = initial_capital
    max_drawdown = ZERO
    for point in points:
        equity = D(point["equity"])
        peak = max(peak, equity)
        if peak > ZERO:
            max_drawdown = max(max_drawdown, (peak - equity) / peak)

    subscription_fx = settings.subscription_usdt_per_unit
    if subscription_fx is None and settings.subscription_currency.upper() == "USDT":
        subscription_fx = ONE
    subscription_usdt = (
        settings.subscription_cost * subscription_fx
        if subscription_fx is not None and settings.subscription_cost > ZERO else None
    )
    required_return = subscription_usdt / initial_capital * 100 if subscription_usdt is not None else None
    monthly = defaultdict(lambda: {"pnl": ZERO, "realized": ZERO, "trades": 0, "observations": []})
    for previous, current in zip(points, points[1:]):
        # The close at 00:00 belongs to the just-finished candle/month.
        end_timestamp = int(current["timestamp"])
        # A zero-duration state transition is a fill/fee at this timestamp,
        # whereas a candle close records the preceding time interval.
        month_timestamp = end_timestamp if end_timestamp == int(previous["timestamp"]) else end_timestamp - 1
        month = _utc(month_timestamp).strftime("%Y-%m")
        monthly[month]["pnl"] += D(current["equity"]) - D(previous["equity"])
        monthly[month]["realized"] += D(current.get("realized_pnl", ZERO)) - D(previous.get("realized_pnl", ZERO))
        monthly[month]["observations"].append((int(previous["timestamp"]), int(current["timestamp"])))
    for trade in trades:
        month = _utc(int(trade["timestamp"])).strftime("%Y-%m")
        monthly[month]["trades"] += 1

    timestamps = [int(point["timestamp"]) for point in points]
    tolerance_ms = (getattr(settings, "poll_seconds", 30) + 60) * 1000
    months = []
    covered_months = []
    server_total = ZERO
    for month, values in sorted(monthly.items()):
        start, end = _month_bounds(month)
        observations = values["observations"]
        start_index = _boundary_index(timestamps, start)
        end_index = _boundary_index(timestamps, end)
        complete = bool(points) and start_index >= 0 and end_index > start_index and timestamps[-1] >= end
        complete = complete and start - timestamps[start_index] <= tolerance_ms and end - timestamps[end_index] <= tolerance_ms
        complete = complete and all(right - left <= HOUR_MS for left, right in observations)
        boundary_estimate = False
        actual_start = max(start, timestamps[0]) if points else start
        actual_end = min(end, timestamps[-1]) if points else end
        if complete:
            first_point, last_point = points[start_index], points[end_index]
            values["pnl"] = D(last_point["equity"]) - D(first_point["equity"])
            values["realized"] = D(last_point.get("realized_pnl", ZERO)) - D(first_point.get("realized_pnl", ZERO))
            actual_start, actual_end = timestamps[start_index], timestamps[end_index]
            boundary_estimate = actual_start != start or actual_end != end
        # Server spending is displayed separately, prorated by observed time.
        observed_ms = sum(max(0, min(right, end) - max(left, start)) for left, right in observations)
        server_expense = settings.server_cost_usdt * D(observed_ms) / D(end - start)
        server_total += server_expense
        covered = (
            complete and values["realized"] >= subscription_usdt
            if subscription_usdt is not None else None
        )
        if covered:
            covered_months.append(month)
        months.append({
            "month": month,
            "complete_month": complete,
            "boundary_estimate": boundary_estimate,
            "observed_start_utc": _utc(actual_start).isoformat(),
            "observed_end_utc": _utc(actual_end).isoformat(),
            "net_profit_usdt": values["pnl"],
            "realized_pnl_usdt": values["realized"],
            "unrealized_pnl_change_usdt": values["pnl"] - values["realized"],
            "trades": values["trades"],
            "subscription_covered_by_realized_profit": covered,
            "server_expense_usdt": server_expense,
            "profit_after_server_usdt": values["pnl"] - server_expense,
        })

    # Remaining BTC is marked to market, without pretending a future sale has
    # already happened. Show its estimated exit costs explicitly as well.
    liquidation_equity = final_equity
    if state.btc > ZERO:
        last_price = (final_equity - state.cash) / state.btc
        exit_price = last_price * (ONE - settings.simulation_spread_bps / D("20000"))
        exit_price *= ONE - settings.max_slippage_bps / D("10000")
        liquidation_equity = state.cash + state.btc * exit_price * (ONE - settings.fee_rate)
    notes = [
        "PnL открытой позиции рассчитан по последней цене; будущая комиссия продажи в него не включена.",
        "Оценка ликвидации учитывает комиссию продажи, модель спреда и проскальзывание; остаток ниже биржевого минимума может быть непродаваемым.",
        "Покрытие подписки засчитывается только по реализованной прибыли за полный календарный месяц UTC, до оплаты сервера и налогов.",
        "Серверные расходы показаны отдельно; налоги не рассчитывались.",
        "Просадка рассчитана по сохранённым наблюдениям equity; между наблюдениями она могла быть больше.",
        "Backtest, paper и demo не гарантируют будущую прибыль и не полностью воспроизводят реальное исполнение.",
    ]
    if settings.subscription_cost <= ZERO:
        notes.append("Положительная стоимость подписки не задана: требуемая доходность и покрытие подписки не рассчитаны.")
    elif subscription_usdt is None:
        notes.append("Курс валюты подписки к USDT не задан: требуемая доходность и покрытие подписки не рассчитаны.")
    if not any(month["complete_month"] for month in months):
        notes.append("Нет полного календарного месяца: данных недостаточно для оценки покрытия подписки.")
    if any(month["boundary_estimate"] for month in months):
        notes.append("Месячные границы runtime оценены по последнему наблюдению перед границей в пределах poll_seconds + 60 секунд; фактические времена указаны в months, покрытие подписки приблизительное.")
    if any(int(current["timestamp"]) - int(previous["timestamp"]) > HOUR_MS for previous, current in zip(points, points[1:])):
        notes.append("В наблюдениях есть перерывы дольше часа: помесячное распределение изменений equity приблизительное; такие месяцы не засчитываются как полные.")
    duration_ms = int(points[-1]["timestamp"]) - int(points[0]["timestamp"]) if points else 0
    if duration_ms < 30 * 24 * HOUR_MS:
        notes.append("История короче 30 дней: данных недостаточно для оценки устойчивости стратегии.")
    if not trades:
        notes.append("Сделок нет: результат не подтверждает работоспособность или доходность стратегии.")
    if net_profit < ZERO:
        conclusion = "На этом периоде стратегия убыточна после учтённых торговых издержек."
    elif net_profit == ZERO:
        conclusion = "Прибыль на этом периоде не получена."
    else:
        conclusion = "На этом периоде получена прибыль; это не доказывает устойчивость стратегии."
    return json_ready({
        "initial_capital_usdt": initial_capital,
        "final_equity_usdt": final_equity,
        "cash_usdt": state.cash,
        "btc": state.btc,
        "net_profit_usdt": net_profit,
        "realized_pnl_usdt": state.realized_pnl,
        "unrealized_pnl_usdt": unrealized,
        "return_pct": net_profit / initial_capital * 100,
        "max_drawdown_pct": max_drawdown * 100,
        "trade_count": len(trades),
        "closed_trade_count": sum(trade.get("side") == "Sell" for trade in trades),
        "estimated_liquidation_equity_usdt": liquidation_equity,
        "estimated_liquidation_profit_usdt": liquidation_equity - initial_capital,
        "subscription": {
            "cost": settings.subscription_cost,
            "currency": settings.subscription_currency,
            "usdt_per_currency_unit": subscription_fx,
            "cost_usdt": subscription_usdt,
            "required_monthly_return_pct": required_return,
            "months_covered_by_realized_profit": covered_months,
        },
        "server_monthly_cost_usdt": settings.server_cost_usdt,
        "server_expense_usdt": server_total,
        "profit_after_server_usdt": net_profit - server_total,
        "months": months,
        "period_start_utc": _utc(int(points[0]["timestamp"])).isoformat() if points else None,
        "period_end_utc": _utc(int(points[-1]["timestamp"])).isoformat() if points else None,
        "conclusion": conclusion,
        "notes": notes,
    })


def _number(value, suffix: str = "") -> str:
    if value is None:
        return "не рассчитано"
    return f"{D(value):.6f}{suffix}"


def format_report(report: dict) -> str:
    if "development" in report and "validation" in report:
        parts = ["BACKTEST: хронологические периоды, параметры стратегии не подбирались автоматически."]
        for name, label in (("development", "Разработка"), ("validation", "Независимая проверка")):
            parts.append(f"\n{label}:\n{format_report(report[name])}")
        parts.extend(report.get("notes", []))
        return "\n".join(parts)
    lines = [
        f"Период UTC: {report.get('period_start_utc')} — {report.get('period_end_utc')}",
        f"Капитал: {_number(report.get('initial_capital_usdt'), ' USDT')}; итог: {_number(report.get('final_equity_usdt'), ' USDT')}",
        f"Чистый PnL по текущей оценке: {_number(report.get('net_profit_usdt'), ' USDT')}",
        f"Реализованный: {_number(report.get('realized_pnl_usdt'), ' USDT')}; нереализованный: {_number(report.get('unrealized_pnl_usdt'), ' USDT')}",
        f"Доходность: {_number(report.get('return_pct'), '%')}; максимальная просадка: {_number(report.get('max_drawdown_pct'), '%')}",
        f"Заявок с исполнением: {report.get('trade_count', 0)}; закрытий: {report.get('closed_trade_count', 0)}; остаток BTC: {report.get('btc', '0')}",
        f"PnL при модельной ликвидации: {_number(report.get('estimated_liquidation_profit_usdt'), ' USDT')}",
    ]
    benchmarks = report.get("benchmarks", {})
    if benchmarks:
        lines.append(f"Buy-and-hold BTC по текущей оценке: {_number(benchmarks.get('buy_and_hold_mark_to_market_profit_usdt'), ' USDT')}")
        lines.append(f"Buy-and-hold BTC после модельной продажи: {_number(benchmarks.get('buy_and_hold_profit_usdt'), ' USDT')}; хранение USDT: 0 USDT")
    subscription = report.get("subscription", {})
    lines.append(f"Подписка требует в месяц: {_number(subscription.get('required_monthly_return_pct'), '% от начального капитала')}")
    for month in report.get("months", []):
        covered = month["subscription_covered_by_realized_profit"]
        status = "да" if covered else "нет" if covered is not None else "нет цены или курса"
        period = "полный" if month["complete_month"] else "неполный"
        lines.append(f"{month['month']} ({period}): PnL {_number(month['net_profit_usdt'])}; реализовано {_number(month['realized_pnl_usdt'])} USDT; подписка: {status}")
    lines.append(f"Сервер отдельно: {_number(report.get('server_expense_usdt'), ' USDT')}")
    lines.append(report.get("conclusion", ""))
    lines.extend(report.get("notes", []))
    return "\n".join(lines)
