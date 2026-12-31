"""Opt-in batched LLM experiment, exclusively Bybit Demo spot."""
import asyncio
import json
import time
from collections import Counter
from dataclasses import asdict, astuple, dataclass, replace

from . import arena, llm_demo, multi_context
from .exchange import BybitClient, ExchangeError
from .execution import TradingHalt, SubmissionAborted, create_private_executor
from .models import D, ZERO, Portfolio, floor_step
from .multi_ledger import MultiStorage
from .risk import RiskRejected, size_buy, check_buy_exit, update_day
from .storage import Storage


@dataclass(frozen=True)
class Experiment:
    symbols: tuple[str, ...]
    minutes: int
    decision_minutes: int
    entries: int
    orders: int
    turnover: str
    spread: str
    requests: int
    credits: int
    positions: int = 1
    fee_source: str = "demo"

    def __post_init__(self):
        if (not 1 <= len(self.symbols) <= 10 or len(set(self.symbols)) != len(self.symbols)
                or any(not multi_context.PAIR.fullmatch(s) or s == "USDTUSDT" for s in self.symbols)
                or self.minutes not in (5, 15, 30, 60) or self.decision_minutes not in (5, 15, 30, 60)
                or self.decision_minutes % self.minutes or self.positions != 1 or self.fee_source not in ("demo", "profile")
                or not 1 <= self.entries <= self.orders <= 12 or not 1 <= self.requests <= 1000000
                or D(self.turnover) <= 0 or D(self.spread) <= 0 or self.credits < 0):
            raise ValueError("Проверьте пары, интервалы и лимиты multi-demo")


def options(env):
    if not env.get("MULTI_SYMBOLS") or not env.get("MULTI_REQUESTS"):
        raise ValueError("Укажите MULTI_SYMBOLS и MULTI_REQUESTS")
    return Experiment(tuple(s.strip() for s in env["MULTI_SYMBOLS"].split(",")),
                      int(env.get("MULTI_MINUTES", 15)), int(env.get("MULTI_DECISION_MINUTES", 15)),
                      int(env.get("MULTI_ENTRIES", 6)), int(env.get("MULTI_ORDERS", 12)),
                      str(D(env.get("MULTI_MIN_TURNOVER", "1000000"))),
                      str(D(env.get("MULTI_MAX_SPREAD_BPS", "10"))),
                      int(env["MULTI_REQUESTS"]), int(env.get("MULTI_MAX_CREDITS", 0)),
                      int(env.get("MULTI_POSITIONS", 1)), env.get("MULTI_FEE_SOURCE", "demo"))


def configure(env, experiment, protect=False):
    if not protect and env.get("MULTI_PROMPT") != multi_context.VERSION:
        raise ValueError("Требуется новый профиль spot-v2-multi")
    if env.get("ARENA_INTERVAL_SECONDS") and not protect:
        raise ValueError("В multi-demo задайте MULTI_MINUTES и MULTI_DECISION_MINUTES без ARENA_INTERVAL_SECONDS")
    cfg = llm_demo.configure(env, experiment, protect=protect)
    uid = env.get("MULTI_EXPECTED_UID") or ""
    if not uid.isascii() or not uid.isdigit() or not 1 <= len(uid) <= 20 or str(int(uid)) != uid or uid == "0":
        raise ValueError("Задайте UID выделенного Demo-счёта MULTI_EXPECTED_UID")
    cfg.wallet_id = arena.digest("bybit-demo:" + uid)
    cfg.multi = None
    if protect:
        return cfg
    if not env.get("BOT_INITIAL_CAPITAL_USDT"):
        raise ValueError("Укажите BOT_INITIAL_CAPITAL_USDT для нового профиля")
    spec = cfg.multi = options(env)
    name = next(iter(cfg.providers))
    if (not D("9.98") <= cfg.settings.initial_capital <= 10 or not 2 <= cfg.count <= 100
            or spec.requests > cfg.real[name].daily or D(spec.spread) > cfg.settings.max_spread_bps
            or (name == "gpt" and spec.credits <= 0)):
        raise ValueError("Проверьте капитал, окно, спред и явные лимиты запросов/credits")
    cfg.providers[name] = replace(cfg.providers[name], multi_demo=True)
    cfg.settings = replace(cfg.settings, max_trades_per_day=spec.orders)
    return cfg


def turnover(client):
    rows = client._call("get_tickers", category="spot")["result"]["list"]
    result = {}
    for row in rows:
        symbol = row["symbol"]
        if symbol in result:
            raise ExchangeError("Повтор инструмента в тикерах")
        result[symbol] = D(row["turnover24h"])
    return result


def inspect_market(env, experiment=None):
    """Public filters by default. Optional Demo reads use only an in-memory ledger."""
    spec = options(env)
    client = BybitClient()
    if experiment:
        from contextlib import closing
        cfg = configure(env, experiment, protect=True)
        with closing(MultiStorage(":memory:", "demo", cfg.settings.initial_capital, spec.symbols)) as storage:
            client, _, _ = create_private_executor(cfg.settings, storage)
            if arena.digest(f"bybit-demo:{client.demo_uid()}") != cfg.wallet_id:
                raise TradingHalt("Неожиданный UID Demo")
            balances = client.balances()
            if balances["USDT"] < cfg.settings.initial_capital:
                raise TradingHalt("Недостаточно свободного Demo-баланса")
    volumes = turnover(client)
    failures = 0
    for symbol in spec.symbols:
        try:
            if experiment:
                client._demo_symbol = symbol
                inst = client.get_instrument()
                if client.open_orders():
                    raise TradingHalt("Есть открытые заявки")
            else:
                inst = client.get_instrument_for_demo(symbol)
            q = client.get_quote()
            verify_quote(q, client.server_time(), inst)
            liquid = volumes.get(symbol, ZERO) >= D(spec.turnover) and q.spread_bps <= D(spec.spread)
            fee = None
            if experiment:
                risk = cfg.settings
                fee = client.fee_rate() if spec.fee_source == "demo" else risk.fee_rate
                if fee > risk.fee_rate:
                    raise TradingHalt("Комиссия выше лимита")
                state = Portfolio(risk.initial_capital)
                size_buy(state, q.ask, inst, risk, q.spread_bps)
            print(arena.encode(dict(symbol=symbol, status="Trading", turnover_24h=volumes[symbol],
                                    spread_bps=q.spread_bps, **asdict(inst), liquid=liquid,
                                    demo_read=bool(experiment), fee=fee)))
            failures += int(not liquid)
        except (ExchangeError, TradingHalt, KeyError, ValueError, ArithmeticError):
            failures += 1
            print(symbol, "проверка не пройдена")
    return int(bool(failures))


def history(client, close, count, minutes):
    step = minutes * 60000
    bars = client.get_candles(limit=count, end=close - 1)
    if (len(bars) != count or close % step or any(
            b.timestamp != close - (count - i) * step or b.volume < 0
            or not ZERO < b.low <= min(b.open, b.close) <= max(b.open, b.close) <= b.high
            for i, b in enumerate(bars))):
        raise TradingHalt("Требуется непрерывное окно закрытых свечей")
    return [[b.open, b.high, b.low, b.close, b.volume] for b in bars]


def verify_quote(q, now, inst):
    if (abs(now - q.timestamp) > 15000 or q.bid <= 0 or q.ask < q.bid
            or any(floor_step(price, inst.price_step) != price for price in (q.bid, q.ask))):
        raise TradingHalt("Устаревший стакан или неверный шаг цены")


class MultiAgent(llm_demo.DemoAgent):
    version = multi_context.VERSION

    def _profile(self, cfg):
        super()._profile(cfg)
        if cfg.multi:
            self.approved_config.update(wallet_id=cfg.wallet_id, multi=asdict(cfg.multi), interval=cfg.multi.decision_minutes * 60,
                                        version=self.version, prompt_sha256=arena.arena_ai.prompt_sha256(self.version),
                                        schema=self.version, schema_sha256=arena.digest(arena.encode(
                                            [sorted(multi_context.FIELDS), sorted(multi_context.MARKET)])))
            self.proposed = arena.encode(self.approved_config)
            self.profile_id = arena.digest(self.proposed)
            self.approved_config = json.loads(self.proposed)

    def open_storage(self, path, cfg, saved):
        data = saved.get("multi")
        if (not data or saved["version"] != self.version or self.name not in saved["agents"]
                or saved.get("wallet_id") != cfg.wallet_id):
            raise ValueError("Нужен профиль spot-v2-multi того же агента")
        self.spec = Experiment(**{**data, "symbols": tuple(data["symbols"])})
        self.interval_ms = self.spec.decision_minutes * 60000
        if self.protection_only:
            self.s = replace(self.s, max_position_usdt=D(saved["risk"]["max_position_usdt"]))
        return MultiStorage(path, "demo", self.s.initial_capital, self.spec.symbols)

    def __init__(self, stack, cfg, *, client=None):
        super().__init__(stack, cfg, client=client)
        if self.db.get_meta("demo_wallet") != cfg.wallet_id:
            raise TradingHalt("UID Demo не совпадает с заявленным")
        self.client.minutes = self.spec.minutes
        self.executor.instruments = {}
        for symbol in self.spec.symbols:
            self.client._demo_symbol = symbol
            self.executor.instruments[symbol] = self.client.get_instrument()
        self.executor.select(self.spec.symbols[0])
        self.db.instruments = self.executor.instruments
        self.active = None
        self.chosen = None
        self.quotes = {}
        self.last_protection = time.monotonic()

    def compatible(self):
        if (not self.protection_only and (self.cfg.multi != self.spec
                or not self.provider.multi_demo or self.interval_ms != self.spec.decision_minutes * 60000
                or self.client.minutes != self.spec.minutes
                or arena.arena_ai.prompt_sha256(self.version) != self.approved_config["prompt_sha256"])):
            self.profile_error = "multi profile changed"
        return super().compatible()

    def clock(self):
        now = self.client.server_time()
        last = int(self.db.get_meta("last_ms", now))
        if now < last or abs(now - time.time() * 1000) > 5000:
            raise TradingHalt("Требуется сверка часов")
        if self.s.watchdog_seconds and now - last > self.s.watchdog_seconds * 1000:
            (self.root / "BLOCK_ENTRIES").touch()
        self.db.set_meta("last_ms", now)
        return now

    def active_symbol(self):
        selected = self.db.symbol
        active = []
        try:
            for symbol, (qty, _) in self.db.assets().items():
                if qty:
                    self.executor.select(symbol)
                    if not self.db.rounding_remainder(self.executor.instrument.qty_step, self.s.fee_rate):
                        active.append(symbol)
        finally:
            self.executor.select(selected)
        if len(active) > 1:
            raise TradingHalt("Больше одной активной позиции")
        return active[0] if active else None

    def mark(self, q, now):
        p = self.db.portfolio()
        assets = self.db.assets()
        for symbol, (qty, _) in assets.items():
            if qty:
                verify_quote(self.quotes[symbol], now, self.executor.instruments[symbol])
        equity = p.cash + sum((qty * self.quotes[s].bid for s, (qty, _) in assets.items() if qty), ZERO)
        total = replace(p, cash=equity, btc=ZERO)
        update_day(total, now, ZERO)
        p.day, p.day_start_equity = total.day, total.day_start_equity
        p.trades_today, p.peak_equity = total.trades_today, total.peak_equity
        self.db.save_portfolio(p)
        self.db.add_point(dict(timestamp=now, equity=equity, cash=p.cash,
                               bids={s: quote.bid for s, quote in self.quotes.items()}))

    def protect_assets(self, watchdog):
        self.active = self.active_symbol()
        for symbol, (qty, _) in self.db.assets().items():
            if qty:
                self.executor.select(symbol)
                self.quotes[symbol] = self.client.get_quote()
        now = self.clock()
        if self.active:
            self.executor.select(self.active)
            q = self.quotes[self.active]
            verify_quote(q, now, self.executor.instrument)
            self.protect(q, now)
            if not self.db.pending_orders() and not self.db.portfolio().btc:
                self.db.set_meta("dust_warning", "")
            self.active = self.active_symbol()
        else:
            self.db.set_meta("exit_pending", "0")
            self.mark(None, now)
        self.last_protection = time.monotonic()
        if watchdog:
            watchdog.touch()
        return now

    def remaining(self, now):
        midnight = now // 86400000 * 86400000
        rows = self.sql.execute("""SELECT side FROM orders WHERE timestamp>=?
            AND NOT (timestamp=? AND status='Prepared')""", (midnight, self.initial_ms)).fetchall()
        # Leave one ordinary exit per entry. Protective orders always take priority.
        return max(0, min(self.spec.entries - sum(row[0] == "Buy" for row in rows),
                          (self.spec.orders - len(rows)) // 2))

    def buy_size(self, p, ask, spread):
        if self.active_symbol() or not self.remaining(self.initial_ms):
            raise RiskRejected("position or entry limit")
        if spread > D(self.spec.spread):
            raise RiskRejected("spread")
        other = sum((max(cost, qty * self.quotes[s].bid)
                     for s, (qty, cost) in self.db.assets().items() if qty and s != self.db.symbol), ZERO)
        # Exclude all other dust from available position and loss budgets.
        fraction = self.s.stop_pct + 2 * self.s.fee_rate + (2 * self.s.max_slippage_bps + spread) / 10000
        cap = min(self.s.max_position_usdt, self.s.initial_capital, self.s.risk_per_trade_usdt / fraction)
        cap -= other + max(p.cost_basis, p.btc * ask)
        return size_buy(p, ask, self.executor.instrument, self.s, spread,
                        max_notional=cap / (1 + self.s.fee_rate))

    def verify_market(self, side, quote, stop):
        symbol = self.db.symbol
        inst = self.executor.instrument
        if self.client.symbol != symbol or (not stop and self.chosen != symbol):
            raise SubmissionAborted("symbol changed")
        verify_quote(quote, self.client.server_time(), inst)
        if side == "Buy" and self.spec.fee_source == "demo" and self.client.fee_rate() > self.s.fee_rate:
            raise SubmissionAborted("fee changed")
        if side == "Buy" and turnover(self.client).get(symbol, ZERO) < D(self.spec.turnover):
            raise SubmissionAborted("liquidity changed")

    def parse_response(self, content):
        action, self.chosen = multi_context.decision(content, self.spec.symbols, self.active)
        self.db.set_meta("decision:" + str(self.candle), self.chosen or "")
        return action

    def check_signal(self, action, q, now, *, reserved=None):
        if self.db.get_meta("exit_pending") == "1" or self.active_symbol() != self.active:
            raise RiskRejected("stop or position priority")
        if (self.chosen != self.db.symbol or self.client.symbol != self.db.symbol
                or self.db.get_meta("decision:" + str(self.candle)) != self.chosen
                or self.assets_before != self.db.assets()):
            raise RiskRejected("symbol or holdings changed")
        super().check_signal(action, q, now, reserved=reserved)

    def schema_matches(self, expected):
        return (expected["version"] == expected["schema"] == self.version
                and expected["schema_sha256"] == arena.digest(arena.encode(
                    [sorted(multi_context.FIELDS), sorted(multi_context.MARKET)])))

    def limits(self, symbol, q):
        self.executor.select(symbol)
        state = self.db.portfolio()
        try:
            if self.blocked() or self.db.get_meta("stop_hour") == str(self.initial_ms // self.interval_ms):
                raise RiskRejected("entries blocked or stop priority")
            amount = self.buy_size(state, q.ask, q.spread_bps)
            check_buy_exit(amount, q.ask * (1 + self.s.max_slippage_bps / 10000),
                           self.executor.instrument, self.s, q.spread_bps, state)
            return amount, None
        except RiskRejected as exc:
            return ZERO, str(exc)

    def prepare_batch(self, closed, now):
        data = {}
        for symbol in self.spec.symbols:
            self.executor.select(symbol)
            if self.active and time.monotonic() - self.last_protection > 5:
                self.protect_assets(self.watchdog)
                if self.db.get_meta("exit_pending") == "1" or not self.active:
                    return None
                self.executor.select(symbol)
            if self.client.get_instrument() != self.executor.instrument:
                raise TradingHalt("Изменились фильтры пары")
            data[symbol] = history(self.client, closed, self.cfg.count, self.spec.minutes)
            if self.spec.fee_source == "demo" and self.client.fee_rate() > self.s.fee_rate:
                raise TradingHalt("Ставка Demo выше профиля")
        volumes = turnover(self.client)
        for symbol in self.spec.symbols:
            self.executor.select(symbol)
            self.quotes[symbol] = self.client.get_quote()
        now = self.clock()
        if now // self.interval_ms * self.interval_ms != closed:
            raise TradingHalt("Смена окна при сборе данных")
        if self.active:
            self.executor.select(self.active)
            verify_quote(self.quotes[self.active], now, self.executor.instrument)
            self.protect(self.quotes[self.active], now)
            if self.db.get_meta("exit_pending") == "1" or self.active != self.active_symbol():
                return None
        else:
            self.mark(None, now)
        self.initial_ms = now
        self.started_at = time.monotonic()
        self.deadline = self.started_at + min(self.cfg.timeout, self.initial_timeout, 15)
        self.assets_before = self.db.assets()
        self.sizes = {}
        markets = []
        for symbol, bars in data.items():
            inst = self.executor.instruments[symbol]
            q = self.quotes[symbol]
            verify_quote(q, now, inst)
            self.deadline = min(self.deadline, self.started_at + (15000 - abs(now - q.timestamp)) / 1000)
            if volumes.get(symbol, ZERO) < D(self.spec.turnover):
                self.sizes[symbol] = ZERO, "turnover"
            else:
                self.sizes[symbol] = self.limits(symbol, q)
            markets.append(dict(symbol=symbol, bid=q.bid, ask=q.ask, spread_bps=round(q.spread_bps, 4),
                                turnover_24h=volumes[symbol], eligible=bool(self.sizes[symbol][0]),
                                change_pct=round((bars[-1][3] / bars[0][0] - 1) * 100, 5),
                                range_pct=round((max(b[1] for b in bars) / min(b[2] for b in bars) - 1) * 100, 5),
                                min_qty=inst.min_qty, min_usdt=inst.min_notional, ohlcv=bars))
        p = self.db.portfolio()
        self.snapshot = p
        self.position = astuple(p)
        self.buy_limit = max(limit for limit, _ in self.sizes.values())
        self.sell_limit = self.chosen = None
        if self.active:
            self.executor.select(self.active)
            self.sell_limit = self.sell_size(self.db.portfolio(), self.quotes[self.active].bid)
            self.position = astuple(self.db.portfolio())
        equity = p.cash + sum((qty * self.quotes[s].bid for s, (qty, _) in self.assets_before.items() if qty), ZERO)
        self.context = multi_context.Batch(arena.encode(dict(
            schema=self.version, minutes=self.spec.minutes, closed_ms=closed, markets=markets,
            positions={s: pair for s, pair in self.assets_before.items() if pair[0]},
            active=self.active, cash_usdt=p.cash, equity_usdt=equity, entries_left=self.remaining(now),
            fee_rate=self.s.fee_rate, slippage_bps=self.s.max_slippage_bps, stop_pct=self.s.stop_pct)))
        return now

    def credits_used(self):
        return sum((D(row[0]) for row in self.sql.execute(
            "SELECT credits_spent FROM decisions WHERE requested=1 AND credits_spent IS NOT NULL")), ZERO)

    def request_allowed(self):
        count = self.sql.execute("SELECT count(*) FROM decisions WHERE requested=1").fetchone()[0]
        if count >= self.spec.requests:
            return False
        return not self.spec.credits or self.credits_used() < self.spec.credits

    async def batch_cycle(self, stopped, watchdog):
        self.stopped = stopped
        self.watchdog = watchdog
        now = self.protect_assets(watchdog)
        close = now // self.interval_ms * self.interval_ms
        if (stopped.is_set() or self.protection_only or self.db.get_meta("exit_pending") == "1"
                or not self.compatible() or self.disabled() or not self.request_allowed()
                or self.sql.execute("SELECT 1 FROM decisions WHERE candle>=?", (close,)).fetchone()):
            return
        now = self.prepare_batch(close, now)
        if (now is None or stopped.is_set() or not self.compatible() or time.monotonic() >= self.deadline
                or not self._reserve_context(close, now)):
            return
        task = asyncio.create_task(self.ask())
        try:
            while not task.done():
                await asyncio.wait([task], timeout=2)
                if stopped.is_set() or time.monotonic() > self.deadline or self.disabled():
                    self.finish("expired or disabled")
                    return
                if self.active:
                    self.protect_assets(watchdog)
                    if self.db.assets() != self.assets_before or self.db.get_meta("exit_pending") == "1":
                        self.finish("stop priority")
                        return
            action = task.result()
            if action is None or stopped.is_set():
                return
            if self.spec.credits and self.credits_used() > self.spec.credits:
                self.finish("credits limit exceeded")
                return
            if action == "HOLD":
                self.finish("held")
                return
            symbol = self.chosen
            self.executor.select(symbol)
            q = self.quotes[symbol]
            self.ref_ask, self.ref_bid = q.ask, q.bid
            self.initial_quote_ms = q.timestamp
            self.original = self.executor.instrument
            qty, cost = self.assets_before[symbol]
            self.position = astuple(replace(self.snapshot, btc=qty, cost_basis=cost))
            self.buy_limit, self.entry_rejection = self.sizes[symbol]
            if action == "BUY" and not self.buy_limit:
                self.finish(self.entry_rejection)
                return
            fresh = self.client.get_quote()
            end = self.clock()
            verify_quote(fresh, end, self.original)
            self.trade(action, fresh, end)
            if not stopped.is_set() and not self.db.pending_orders():
                self.quotes[symbol] = fresh
                self.mark(fresh, end)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            with self.sql:
                self.sql.execute("""UPDATE decisions SET reason='interrupted'
                    WHERE candle=? AND reason IN ('pending','ready')""", (close,))


def result(experiment):
    path = llm_demo.state_path(experiment)
    db = Storage.open_report(path)
    try:
        raw = (path.parent / "profile.json").read_text()
        cfg = json.loads(raw)
        if (arena.digest(raw) != db.get_meta("profile_sha256") or cfg["experiment"] != experiment
                or cfg["version"] != multi_context.VERSION or db.get_meta("mode") != "demo"):
            raise ValueError("Несовместимый профиль Demo")
        sql = db.conn
        sql.execute("BEGIN")
        p = db.portfolio()
        rows = [dict(r) for r in sql.execute(
            "SELECT candle,action,reason,requested,cost,credits_spent,link FROM decisions ORDER BY candle")]
        for row in rows:
            row["symbol"] = db.get_meta("decision:" + str(row["candle"])) or None
        fills = [dict(r) for r in sql.execute("""SELECT f.*,o.symbol FROM fills f
            JOIN orders o ON o.link=f.order_link_id ORDER BY f.rowid""")]
        fees = Counter()
        for fill in fills:
            fees[fill["fee_coin"]] += D(fill["fee"])
        points = db.equity_points()
        bids = points[-1]["bids"] if points else {}
        assets = {}
        equity = p.cash
        for symbol in cfg["multi"]["symbols"]:
            qty, cost = map(D, json.loads(db.get_meta("asset:" + symbol, "[0,0]")))
            if qty:
                value = qty * D(bids[symbol]) if symbol in bids else None
                assets[symbol] = dict(qty=qty, cost_usdt=cost, pnl=None if value is None else value-cost)
                equity = equity + value if equity is not None and value is not None else None
        peak = D(cfg["risk"]["initial_capital"])
        drawdown = ZERO
        for point in points:
            amount = D(point["equity"])
            peak = max(peak, amount)
            drawdown = max(drawdown, (peak - amount) / peak)
        name = next(iter(cfg["agents"]))
        unit = "credits" if name == "gpt" else "USDT"
        field = "credits_spent" if name == "gpt" else "cost"
        calls = [r for r in rows if r["requested"]]
        summary = dict(experiment=experiment, agent=name, models=cfg["agents"][name]["model"],
                       symbols=cfg["multi"]["symbols"], window_minutes=cfg["multi"]["minutes"],
                       decision_interval=cfg["interval"], decisions=len(calls),
                       as_of_ms=points[-1]["timestamp"] if points else None,
                       decision_windows=len(rows),
                       actions=Counter(r["action"] for r in calls if r["action"]),
                       trades=Counter(r["symbol"] for r in db.orders() if db.fill_ids(r["link"])),
                       rejected=Counter(r["reason"] for r in rows if r["reason"] not in ("Filled", "held")),
                       assets=assets, cash_usdt=p.cash, realized_usdt=p.realized_pnl,
                       unrealized_usdt=None if equity is None else equity-p.cash-sum(a["cost_usdt"] for a in assets.values()),
                       equity_usdt=equity, fees=dict(fees), max_drawdown=drawdown, unit=unit,
                       spent=sum((D(r[field]) for r in calls if r[field] is not None), ZERO),
                       unknown=sum(r[field] is None for r in calls), pending=db.pending_orders(),
                       decisions_log=rows, orders=db.orders(), fills=fills)
        if equity is not None and peak:
            summary["max_drawdown"] = max(drawdown, (peak - equity) / peak)
        return cfg, db.get_meta("demo_wallet"), summary
    finally:
        db.close()


def report(args):
    cfg, uid, main = result(args.experiment)
    if args.compare:
        other, second_uid, second = result(args.compare)
        if (not uid or not second_uid or uid == second_uid or main["agent"] == second["agent"]
                or any(cfg[k] != other[k] for k in ("risk", "candles", "interval", "prompt_sha256", "revision"))
                or any(cfg["multi"][k] != v for k, v in other["multi"].items() if k != "credits")):
            raise ValueError("Несопоставимые профили или общий UID")
        windows = [{r["candle"] for r in item["decisions_log"] if r["requested"]} for item in (main, second)]
        common = windows[0] & windows[1]
        main = dict(common_windows=len(common), only_first=len(windows[0] - common),
                    only_second=len(windows[1] - common), agents=[main, second])
    print(json.dumps(main, default=str, indent=2, ensure_ascii=False))
    return 0
