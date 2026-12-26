"""One shared hourly snapshot, two isolated paper ledgers."""
import asyncio
import json
import os
import re
import signal
import time
from contextlib import ExitStack
from dataclasses import astuple
from datetime import datetime, timezone
from pathlib import Path

from dotenv import dotenv_values

from .arena_ai import PROMPT, VERSION, Stub, validate
from .config import Settings
from .exchange import BybitClient
from .execution import PaperExecutor, _link
from .models import D, ZERO, HOUR_MS, Instrument, Candle, Quote, floor_step
from .reporting import build_report
from .risk import size_buy, update_day, RiskRejected
from .runner import validate_market
from .storage import ProcessLock, Storage


def encode(value):
    return json.dumps(value, default=str, separators=(",", ":"))


class Config:
    def __init__(self, env):
        def get(key, default):
            return env.get("ARENA_" + key, default)

        self.experiment = get("EXPERIMENT_ID", "trial1")
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", self.experiment):
            raise ValueError("Некорректный experiment_id")
        capital = D(get("INITIAL_BALANCE", 10))
        self.settings = Settings(initial_capital=capital, max_position_usdt=min(capital, D("9.50")))
        self.count = int(get("CANDLES", 24))
        self.timeout = float(D(get("TIMEOUT_SECONDS", 12)))
        self.tokens = int(get("MAX_OUTPUT_TOKENS", 64))
        self.daily = int(get("DAILY_REQUESTS", 24))
        self.monthly = D(get("STUB_MONTHLY_USDT", 1))
        self.input = D(get("STUB_INPUT_PER_M", 1))
        self.output = D(get("STUB_OUTPUT_PER_M", 2))
        if (int(get("INTERVAL_SECONDS", 3600)) != 3600 or not 1 <= self.count <= 999
                or not 0 < self.timeout <= 60 or self.tokens < 20 or self.daily < 0
                or self.monthly < 0 or min(self.input, self.output) <= 0):
            raise ValueError("Проверьте параметры Arena")
        self.providers = {name: Stub(get(name.upper() + "_ACTION", action))
                          for name, action in (("gpt", "BUY"), ("deepseek", "HOLD"))}

    def cost(self, inputs, outputs):
        return (inputs * self.input + outputs * self.output) / 1_000_000


class Recording:
    def __init__(self):
        sample = json.loads(Path(__file__).with_name("arena_sample.json").read_text())
        self.instrument = Instrument(**{k: D(sample["instrument"][k])
                                        for k in Instrument.__annotations__})
        self.rows = [Candle(int(t), *map(D, values)) for t, *values in sample["candles"]]

    def get_instrument(self):
        return self.instrument

    def get_candles(self, limit, end=None):
        return [row for row in self.rows if end is None or row.timestamp <= end][-limit:]

    def server_time(self):
        return self.rows[-1].timestamp + HOUR_MS

    def get_quote(self):
        bid = self.rows[-1].close
        return Quote(bid, bid + self.instrument.price_step, self.server_time())


class Agent:
    def __init__(self, stack, cfg, name, public, report=False):
        self.cfg, self.name = cfg, name
        self.s = cfg.settings
        self.provider = cfg.providers[name]
        self.model = "stub-" + self.provider.action
        validate(encode({"action": self.provider.action}))
        source = "public" if public else "recording"
        path = Path("data/arena") / cfg.experiment / source / name / "paper.sqlite3"
        if path.resolve() != path.absolute() or (path.exists() and path.stat().st_nlink != 1):
            raise ValueError("Путь состояния Arena не изолирован")
        if report and not path.exists():
            raise ValueError("Нет данных Arena")
        stack.enter_context(ProcessLock(path.with_suffix(".lock")))
        existing = path.exists()
        self.db = Storage(path, "paper", self.s.initial_capital)
        stack.callback(self.db.close)
        if existing and not self.db.get_meta("identity"):
            raise ValueError("Неизвестная БД")
        self.db.bind_identity(encode([cfg.experiment, source, name, self.model, VERSION, cfg.count]))
        self.sql = self.db.conn
        self.sql.execute("""CREATE TABLE IF NOT EXISTS decisions(
            experiment TEXT, agent TEXT, candle INTEGER, day TEXT, context TEXT,
            version TEXT, tariff TEXT, requested INTEGER, inputs INTEGER, outputs INTEGER,
            cost TEXT, action TEXT, reason TEXT, link TEXT, PRIMARY KEY(experiment,agent,candle))""")
        self.executor = PaperExecutor(self.db, self.s.fee_rate, self.s.max_slippage_bps)
        self.executor.recover()
        with self.sql:
            self.sql.execute("UPDATE decisions SET reason='unknown' WHERE reason='pending'")
            self.sql.execute("""UPDATE decisions SET reason=COALESCE(
                (SELECT status FROM orders WHERE orders.link=decisions.link),'interrupted')
                WHERE reason IN ('ready','submitting')""")

    def mark(self, q, now):
        p = self.db.portfolio()
        update_day(p, now, q.bid)
        self.db.save_portfolio(p)
        self.db.add_point(dict(timestamp=now, cash=p.cash, btc=p.btc, equity=p.equity(q.bid),
                               realized_pnl=p.realized_pnl, bid=q.bid, ask=q.ask))

    def reserve(self, market, now):
        cfg = self.cfg
        candle = market["closed_ms"]
        if self.sql.execute("SELECT 1 FROM decisions WHERE candle=?", (candle,)).fetchone():
            return False
        p = self.db.portfolio()
        last = self.sql.execute("SELECT action FROM decisions WHERE action IS NOT NULL "
                                "ORDER BY candle DESC LIMIT 1").fetchone()
        try:
            limit = size_buy(p, market["ask"], self.executor.instrument, self.s, market["spread_bps"])
        except RiskRejected:
            limit = ZERO
        self.position = p.btc, p.cost_basis, p.cash
        self.context = encode(dict(market=market, cash_usdt=p.cash, btc=p.btc,
                                   equity_usdt=p.equity(market["bid"]),
                                   entry=p.cost_basis / p.btc if p.btc else None,
                                   buy_limit_usdt=limit, last_action=last[0] if last else None,
                                   fee_rate=self.s.fee_rate, slippage_bps=self.s.max_slippage_bps))
        day = datetime.fromtimestamp(now / 1000, timezone.utc).date().isoformat()
        rows = list(self.sql.execute("SELECT day,cost FROM decisions WHERE requested=1 "
                                     "AND day LIKE ?", (day[:7] + "%",)))
        maximum = cfg.cost(len(PROMPT) + len(self.context), cfg.tokens)
        reason = "pending"
        if sum(r["day"] == day for r in rows) >= cfg.daily:
            reason = "daily limit"
        elif any(r["cost"] is None for r in rows):
            reason = "unknown cost"
        elif sum(D(r["cost"]) for r in rows) + maximum > cfg.monthly:
            reason = "monthly limit"
        tariff = encode(dict(source="stub", unit="USDT/1M", input=cfg.input, output=cfg.output))
        with self.sql:
            self.sql.execute("""INSERT INTO decisions
                (experiment,agent,candle,day,context,version,tariff,requested,reason)
                VALUES(?,?,?,?,?,?,?,?,?)""", (cfg.experiment, self.name, candle, day,
                    self.context, VERSION, tariff, int(reason == "pending"), reason))
        self.candle = candle
        return reason == "pending"

    def finish(self, reason, link=None):
        with self.sql:
            self.sql.execute("UPDATE decisions SET reason=?,link=? WHERE candle=?",
                             (reason, link, self.candle))

    async def ask(self):
        try:
            reply = await self.provider(self.context)
        except Exception as exc:
            code = getattr(exc, "status_code", None)
            self.finish("provider:" + ("429" if code == 429 else type(exc).__name__))
            return None
        try:
            action = validate(reply.content)
        except ValueError:
            action = None
        i, o = reply.inputs, reply.outputs
        known = all(type(n) is int and 0 <= n < 2**63 for n in (i, o))
        cost = str(self.cfg.cost(i, o)) if known else None
        with self.sql:
            self.sql.execute("""UPDATE decisions SET action=?,inputs=?,outputs=?,cost=?,reason=?
                WHERE candle=?""", (action, i if known else None, o if known else None, cost,
                                    "ready" if action else "invalid JSON/contract", self.candle))
        return action

    def trade(self, action, q, now, stop=False):
        p = self.db.portfolio()
        inst = self.executor.instrument
        if not stop and self.position != (p.btc, p.cost_basis, p.cash):
            self.finish("position changed")
            return
        if action == "BUY" and self.db.get_meta("stop_hour") == str(now // HOUR_MS):
            self.finish("stop priority")
            return
        if action == "HOLD":
            self.finish("held")
            return
        try:
            if action == "BUY":
                qty = size_buy(p, q.ask, inst, self.s, q.spread_bps)
            else:
                qty = floor_step(min(p.btc, inst.max_qty), inst.qty_step)
                if qty <= 0 or qty < inst.min_qty or qty * q.bid < inst.min_notional:
                    raise RiskRejected("Нет BTC или сумма меньше минимума Bybit")
        except RiskRejected as exc:
            if stop:
                self.db.set_meta("stop_rejection", str(exc))
            else:
                self.finish(str(exc))
            return
        side = action.title()
        if not stop:
            self.finish("submitting", _link(self.db, side, now))
        link = self.executor.submit(side, qty, now, q)
        if not stop:
            self.finish("Filled", link)
        self.mark(q, now)

    def protect(self, q, now):
        self.mark(q, now)
        p = self.db.portfolio()
        if p.btc and q.bid * p.btc <= p.cost_basis * (1 - self.s.stop_pct):
            self.db.set_meta("stop_hour", now // HOUR_MS)
            self.trade("SELL", q, now, stop=True)

    def report(self):
        points = self.db.equity_points()
        p = self.db.portfolio()
        capital = self.s.initial_capital
        if points:
            points[-1]["equity"] = str(p.equity(D(points[-1]["bid"])))
        stats = build_report(points, p, capital, self.s, self.db.executed_orders())
        rows = list(self.sql.execute("SELECT * FROM decisions ORDER BY candle"))
        cost = sum((D(r["cost"]) for r in rows if r["cost"]), ZERO)
        fees = sum((D(r["fee"]) * (D(r["price"]) if r["fee_coin"] == "BTC" else 1)
                    for r in self.sql.execute("SELECT * FROM fills")), ZERO)
        fields = ("initial_capital_usdt", "cash_usdt", "btc", "final_equity_usdt",
                  "realized_pnl_usdt", "unrealized_pnl_usdt", "net_profit_usdt",
                  "return_pct", "max_drawdown_pct", "trade_count")
        result = {k: stats[k] for k in fields}
        result.update(provider="OpenAI" if self.name == "gpt" else "DeepSeek",
                      model=self.model, fees_usdt=fees, stub_api_known_usdt=cost,
                      after_known_usdt=D(stats["net_profit_usdt"]) - cost,
                      unknown_cost_calls=sum(r["requested"] and r["cost"] is None for r in rows),
                      skipped=sum(r["reason"] not in ("Filled", "held") for r in rows),
                      provider_errors=sum(r["reason"].startswith("provider:") for r in rows),
                      last_reason=rows[-1]["reason"] if rows else None,
                      last_stop_rejection=self.db.get_meta("stop_rejection"),
                      usdt_hold_pnl=0)
        for key in ("inputs", "outputs", "requested"):
            result[key] = sum(r[key] or 0 for r in rows)
        for action in ("BUY", "SELL", "HOLD"):
            result[action] = sum(r["action"] == action for r in rows)
        if points:
            price = D(points[0]["ask"]) * (1 + self.s.max_slippage_bps / 10000)
            result["btc_hold_pnl_usdt"] = (capital / price * (1 - self.s.fee_rate)
                                           * D(points[-1]["bid"]) - capital)
        return result


def compare(agents):
    results = {a.name: a.report() for a in agents}
    results.update(total_unknown_calls=sum(r["unknown_cost_calls"] for r in results.values()),
                   total_stub_known_usdt=sum(r["stub_api_known_usdt"] for r in results.values()))
    print(json.dumps(results, default=str, indent=2, ensure_ascii=False))


async def cycle(client, agents, cfg, stopped):
    instrument = client.get_instrument()
    # Select only bars already closed before the request starts.
    boundary = client.server_time() // HOUR_MS * HOUR_MS
    candles = client.get_candles(limit=cfg.count, end=boundary - 1)
    recording = isinstance(client, Recording)

    def fresh():
        q = client.get_quote()
        now = client.server_time()
        clock = (lambda: now / 1000) if recording else time.time
        closed = validate_market(candles, q, now, cfg.count - 1, clock=clock)[-cfg.count:]
        if closed[-1].timestamp + HOUR_MS != boundary:
            raise ValueError("Свеча не соответствует времени запроса")
        if any(c.volume < 0 for c in closed):
            raise ValueError("Отрицательный объём")
        if any(now < int(a.db.get_meta("last_ms", 0)) for a in agents):
            raise ValueError("Время рынка пошло назад")
        for a in agents:
            a.executor.instrument = instrument
            a.db.set_meta("last_ms", now)
            if not stopped.is_set():
                a.protect(q, now)
        return q, now, closed

    q, now, closed = fresh()
    if stopped.is_set():
        return
    market = dict(symbol="BTCUSDT", timestamp_ms=q.timestamp, bid=q.bid, ask=q.ask,
                  price=q.bid, spread_bps=q.spread_bps, closed_ms=closed[-1].timestamp + HOUR_MS,
                  change_1h_pct=(closed[-1].close / closed[-1].open - 1) * 100,
                  hourly_ohlcv=[astuple(c) for c in closed])
    tasks = {}
    try:
        for a in agents:
            if a.reserve(market, now):
                tasks[asyncio.create_task(a.ask())] = a
        if not tasks:
            return
        deadline = time.monotonic() + cfg.timeout
        pending = set(tasks)
        while pending and not stopped.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            _, pending = await asyncio.wait(pending, timeout=min(remaining, 2))
            if pending and time.monotonic() < deadline and not stopped.is_set():
                fresh()
        for task in pending:
            task.cancel()
            tasks[task].finish("stopped" if stopped.is_set() else "provider:Timeout")
        if stopped.is_set() or len(pending) == len(tasks):
            return
        q, end, _ = fresh()
        for task, agent in tasks.items():
            if task in pending:
                continue
            action = task.result()
            if action:
                if (end // HOUR_MS != now // HOUR_MS or end - now > (cfg.timeout + 15) * 1000
                        or (not recording and abs(time.time() * 1000 - q.timestamp) > 15000)):
                    agent.finish("expired")
                elif not stopped.is_set():
                    agent.trade(action, q, end)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for a in tasks.values():
            with a.sql:
                a.sql.execute("UPDATE decisions SET reason=? WHERE reason IN ('ready','pending')",
                              ("stopped" if stopped.is_set() else "market interrupted",))


async def loop(client, agents, cfg, once, stopped):
    while not stopped.is_set():
        await cycle(client, agents, cfg, stopped)
        if once:
            return
        if not stopped.is_set():
            # Poll the flag so SIGTERM also wakes a sandboxed selector promptly.
            for _ in range(cfg.settings.poll_seconds):
                if stopped.is_set():
                    return
                await asyncio.sleep(1)


def run(args):
    env = dotenv_values(".env.arena", interpolate=False)
    env.update({k: v for k, v in os.environ.items() if k.startswith("ARENA_")})
    cfg = Config(env)
    with ExitStack() as stack:
        agents = [Agent(stack, cfg, name, args.public, args.report) for name in cfg.providers]
        if not args.report:
            client = BybitClient("paper") if args.public else Recording()
            stopped = asyncio.Event()
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous = signal.signal(sig, lambda *_: stopped.set())
                stack.callback(signal.signal, sig, previous)
            try:
                asyncio.run(loop(client, agents, cfg, args.once or not args.public, stopped))
            finally:
                for a in agents:
                    print(a.name, "BTC", a.db.portfolio().btc, "pending", len(a.db.pending_orders()))
        compare(agents)
    return 0
