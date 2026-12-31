"""Explicit subcommands prevent accidental live activation from environment."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings
from .models import D, HOUR_MS


def parser():
    result = argparse.ArgumentParser(description="BTCUSDT spot: EMA, paper, Demo Trading, backtest. Капитал до 10 USDT.")
    sub = result.add_subparsers(dest="command")
    arena = sub.add_parser("arena", help="Два paper-агента с заглушками")
    arena.add_argument("--public", action="store_true", help="Публичные данные Bybit")
    arena.add_argument("--once", action="store_true")
    arena.add_argument("--report", action="store_true")
    arena.add_argument("--protect-only", action="store_true",
                       help="Только сопровождение прежних Paper-позиций без вызовов моделей")
    demo = sub.add_parser("llm-demo", help="Один агент BTCUSDT в Bybit Demo Trading")
    demo.add_argument("--env-file", default=".env.llm-demo", help="Отдельный файл настроек Demo")
    demo.add_argument("--experiment", required=True)
    demo.add_argument("--confirm-demo", action="store_true")
    actions = demo.add_mutually_exclusive_group()
    actions.add_argument("--report", action="store_true")
    actions.add_argument("--protect-only", action="store_true")
    actions.add_argument("--test-side", choices=("BUY", "SELL"))
    actions.add_argument("--close-position", action="store_true",
                         help="Однократный защитный выход SELL существующей Demo-позиции")
    demo.add_argument("--resume-entries", action="store_true")
    demo.add_argument("--once", action="store_true")
    demo.add_argument("--seconds", type=int, default=3600)
    multi = sub.add_parser("multi-demo", help="Пакетный спотовый Bybit Demo")
    multi.add_argument("--experiment", required=True)
    multi.add_argument("--env-file", default=".env.multi")
    multi.add_argument("--confirm-demo", action="store_true")
    multi.add_argument("--seconds", type=int, default=3600)
    multi.add_argument("--once", action="store_true")
    multi.add_argument("--resume-entries", action="store_true")
    multi.set_defaults(test_side=None, close_position=False)
    group = multi.add_mutually_exclusive_group()
    group.add_argument("--protect-only", action="store_true")
    group.add_argument("--report", action="store_true")
    group.add_argument("--compare", metavar="DEMO_ID")
    group.add_argument("--inspect-market", action="store_true")
    group.add_argument("--inspect-demo", action="store_true")
    for mode in ("paper", "demo", "live"):
        command = sub.add_parser(mode, help=f"Запуск режима {mode}")
        command.add_argument("--budget", type=D, help="Начальный капитал 0..10 USDT (верхняя граница включительно)")
        command.add_argument("--once", action="store_true", help="Одна итерация с восстановлением состояния")
        command.add_argument("--resume-entries", action="store_true",
                             help="Снять аварийный запрет покупок после ручной и автоматической сверки")
        command.add_argument("--iterations", type=int, help="Число итераций")
        if mode == "live":
            command.add_argument("--confirm-live", action="store_true", help="Явное разрешение реальных ордеров")
    download = sub.add_parser("download", help="Скачать закрытые часовые свечи с публичного API")
    download.add_argument("--start", required=True, help="Начало UTC: YYYY-MM-DD")
    download.add_argument("--end", required=True, help="Конец UTC, не включается: YYYY-MM-DD")
    download.add_argument("--output", default="data/btcusdt-1h.csv", type=Path)
    backtest = sub.add_parser("backtest", help="Хронологическая проверка CSV")
    backtest.add_argument("--csv", required=True, type=Path)
    backtest.add_argument("--budget", type=D)
    backtest.add_argument("--split", type=D, default=D("0.7"))
    backtest.add_argument("--output", default="reports/backtest.json", type=Path)
    backtest.add_argument("--instrument-file", type=Path, help="Сохранённые ограничения Bybit для автономного запуска")
    instrument = sub.add_parser("instrument", help="Сохранить актуальные ограничения BTCUSDT")
    instrument.add_argument("--output", type=Path, default=Path("data/instrument.json"))
    report = sub.add_parser("report", help="Показать сохранённый JSON-отчёт")
    report.add_argument("--input", type=Path, default=Path("reports/backtest.json"))
    return result


def _date_ms(value):
    return int(datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def _download(args):
    from .backtest import save_candles
    from .exchange import BybitClient

    start, end = _date_ms(args.start), _date_ms(args.end)
    if start >= end:
        raise ValueError("--start должен быть раньше --end")
    client = BybitClient("paper")
    now = client.server_time()
    end = min(end, now // HOUR_MS * HOUR_MS)
    candles = []
    cursor = start
    while cursor < end:
        chunk_end = min(end, cursor + 1000 * HOUR_MS)
        batch = client.get_candles(limit=1000, start=cursor, end=chunk_end - 1)
        closed = [c for c in batch if cursor <= c.timestamp < chunk_end and c.timestamp + HOUR_MS <= now]
        if not closed:
            raise ValueError("API вернул пустой диапазон; частичный файл не записан")
        if closed[0].timestamp != cursor or closed[-1].timestamp != chunk_end - HOUR_MS:
            raise ValueError("API вернул неполный диапазон; частичный файл не записан")
        candles.extend(closed)
        cursor = closed[-1].timestamp + HOUR_MS
    if not candles:
        raise ValueError("Нет закрытых свечей в заданном диапазоне")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_candles(args.output, candles)
    print(f"Записано закрытых часовых свечей: {len(candles)}; {args.output}")


def main(argv=None):
    args = parser().parse_args(argv)
    command = args.command or "paper"
    try:
        if command in ("llm-demo", "multi-demo"):
            from .llm_demo import run
            return run(args)
        if command == "arena":
            from .arena import run
            return run(args)
        if command in {"paper", "demo", "live"}:
            from .runner import run

            if getattr(args, "iterations", None) is not None and args.iterations < 1:
                raise ValueError("--iterations должен быть положительным")
            settings = Settings.from_env(command, live_confirmed=getattr(args, "confirm_live", False), budget=getattr(args, "budget", None))
            run(settings, once=getattr(args, "once", False), max_iterations=getattr(args, "iterations", None),
                resume_entries=args.resume_entries)
        elif command == "download":
            _download(args)
        elif command == "instrument":
            from dataclasses import asdict
            from .exchange import BybitClient
            from .runner import _write_json

            payload = asdict(BybitClient("paper").get_instrument())
            payload.update({"symbol": "BTCUSDT", "category": "spot", "fetched_at_utc": datetime.now(timezone.utc).isoformat()})
            _write_json(args.output, payload)
            print(args.output)
        elif command == "backtest":
            from .backtest import load_candles, run_backtest
            from .exchange import BybitClient
            from .models import Instrument
            from .reporting import format_report
            from .runner import _write_json

            settings = Settings.from_env("backtest", budget=args.budget)
            if args.instrument_file:
                raw = json.loads(args.instrument_file.read_text(encoding="utf-8"))
                if raw.get("symbol") != "BTCUSDT" or raw.get("category") != "spot":
                    raise ValueError("Файл ограничений должен быть для spot BTCUSDT")
                names = {"min_notional", "qty_step", "price_step", "min_qty", "max_qty", "quote_step"}
                instrument = Instrument(**{k: D(v) for k, v in raw.items() if k in names})
            else:
                instrument = BybitClient("paper").get_instrument()
            report = run_backtest(load_candles(args.csv), settings, instrument, split_ratio=args.split)
            _write_json(args.output, report)
            print(format_report(report))
            print(f"Отчёт: {args.output}")
        elif command == "report":
            from .reporting import format_report

            print(format_report(json.loads(args.input.read_text(encoding="utf-8"))))
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        # Only our validation/halt errors are intended for display. Raw SDK/network
        # exceptions can contain signed request parameters and must stay private.
        from .execution import TradingHalt
        from .storage import LockBusy

        if isinstance(exc, LockBusy):
            agent = "неизвестен"
            provider = model = "неизвестен"
            if command in {"llm-demo", "multi-demo"}:
                from dotenv import dotenv_values
                values = dotenv_values(args.env_file, interpolate=False)
                agent = values.get("LLM_DEMO_AGENT") or "deepseek"
                if agent == "deepseek":
                    provider, model = "deepseek", "deepseek-flash"
                elif agent == "gpt":
                    provider, model = "mozg", "openai/gpt-6-luna"
                else:
                    agent = "неизвестен"
            print(f"Остановлено: агент={agent}; провайдер={provider}; модель={model}; "
                  f"этап=блокировка; класс=LockBusy; код=LOCK_BUSY; причина={exc.scope}", file=sys.stderr)
            return 2

        if isinstance(exc, (ValueError, TradingHalt, FileNotFoundError)):
            print(f"Остановлено: {exc}", file=sys.stderr)
        else:
            print(f"Остановлено: {type(exc).__name__}. Проверьте соединение и состояние; сырые ошибки API скрыты.", file=sys.stderr)
        return 2
