"""Opt-in batched LLM experiment, exclusively Bybit Demo spot."""
import asyncio
import json
import sys
import time
from collections import Counter
from dataclasses import asdict, astuple, dataclass, replace

from . import arena, hybrid, llm_demo, multi_context
from .demo_metrics import DemoMetrics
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


VERSIONS = (multi_context.VERSION, multi_context.HYBRID, multi_context.FLEX, multi_context.EXPERIMENTAL)
BATCHES = {
    multi_context.EXPERIMENTAL: multi_context.ExperimentalBatch,
    multi_context.HYBRID: multi_context.HybridBatch,
    multi_context.FLEX: multi_context.FlexBatch,
    "prompt": multi_context.PromptTrialBatch,
    "selection": multi_context.FlexBatch,
}


def select_batch(doc, rows, mode):
    """Prompt trial keeps v3 JSON. Selection trial keeps v4 fields and prompt."""
    if mode == multi_context.VERSION:
        return rows, doc, multi_context.Batch
    if mode == multi_context.EXPERIMENTAL:
        selected = hybrid.shortlist(rows, doc["active"], limit=5)
        return selected, hybrid.compact(doc, selected, mode), BATCHES[mode]
    selected = hybrid.shortlist(rows, doc["active"])
    schema = multi_context.HYBRID if mode in (multi_context.HYBRID, "prompt") else multi_context.FLEX
    return selected, hybrid.compact(doc, selected, schema), BATCHES[mode]


def schema_hash(version):
    market = {multi_context.VERSION: multi_context.MARKET,
              multi_context.HYBRID: multi_context.HYBRID_MARKET,
              multi_context.FLEX: multi_context.FLEX_MARKET,
              multi_context.EXPERIMENTAL: multi_context.FLEX_MARKET}[version]
    return arena.digest(arena.encode([sorted(multi_context.FIELDS), sorted(market)]))


def configure(env, experiment, protect=False):
    if not protect and env.get("MULTI_PROMPT") not in VERSIONS:
        raise ValueError("Неизвестный MULTI_PROMPT")
    if env.get("ARENA_INTERVAL_SECONDS") and not protect:
        raise ValueError("В multi-demo задайте MULTI_MINUTES и MULTI_DECISION_MINUTES без ARENA_INTERVAL_SECONDS")
    experimental = env.get("MULTI_PROMPT") == multi_context.EXPERIMENTAL
    cfg = llm_demo.configure(env, experiment, protect=protect, experimental=experimental)
    uid = env.get("MULTI_EXPECTED_UID") or ""
    if not uid.isascii() or not uid.isdigit() or not 1 <= len(uid) <= 20 or str(int(uid)) != uid or uid == "0":
        raise ValueError("Задайте UID выделенного Demo-счёта MULTI_EXPECTED_UID")
    cfg.wallet_id = arena.digest("bybit-demo:" + uid)
    cfg.multi = None
    if protect:
        return cfg
    if not env.get("BOT_INITIAL_CAPITAL_USDT"):
        raise ValueError("Укажите BOT_INITIAL_CAPITAL_USDT для нового профиля")
    cfg.multi_version = env["MULTI_PROMPT"]
    trial = env.get("MULTI_AB") or None
    if trial and (cfg.multi_version != multi_context.FLEX or trial not in ("prompt", "selection")):
        raise ValueError("MULTI_AB=prompt или selection доступен только с spot-v4-flex")
    cfg.screen_mode = trial or cfg.multi_version
    if cfg.multi_version != multi_context.VERSION and cfg.count < hybrid.MIN_BARS:
        raise ValueError("Для v3–v5 задайте ARENA_CANDLES=60..100")
    spec = cfg.multi = options(env)
    name = next(iter(cfg.providers))
    if experimental and (spec.minutes != 5 or spec.decision_minutes != 5 or spec.requests > 12
                         or spec.fee_source != "demo"):
        raise ValueError("Experimental требует 5 минут, комиссию Demo и до 12 запросов")
    if (not 2 <= cfg.count <= 100 or (not experimental and not D("9.98") <= cfg.settings.initial_capital <= 10)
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
        with closing(MultiStorage(":memory:", "demo", cfg.settings.initial_capital, spec.symbols,
                                  experimental_demo=cfg.settings.experimental_demo)) as storage:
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
            print(arena.encode(dict(symbol=symbol, status="Trading", turnover_24h=volumes.get(symbol, ZERO),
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
            self.version = cfg.multi_version
            self.approved_config.update(wallet_id=cfg.wallet_id, multi=asdict(cfg.multi), interval=cfg.multi.decision_minutes * 60,
                                        version=self.version, prompt_sha256=arena.arena_ai.prompt_sha256(self.version),
                                        schema=self.version, schema_sha256=schema_hash(self.version))
            if self.version == multi_context.FLEX:
                self.approved_config["screen_mode"] = cfg.screen_mode
                if cfg.screen_mode == "prompt":
                    self.approved_config.update(schema=multi_context.HYBRID, schema_sha256=schema_hash(multi_context.HYBRID))
            self.proposed = arena.encode(self.approved_config)
            self.profile_id = arena.digest(self.proposed)
            self.approved_config = json.loads(self.proposed)

    def open_storage(self, path, cfg, saved):
        if self.protection_only and saved["version"] in VERSIONS:
            self.version = saved["version"]
        data = saved.get("multi")
        if (not data or saved["version"] != self.version or self.name not in saved["agents"]
                or saved.get("wallet_id") != cfg.wallet_id):
            raise ValueError("Нужен профиль multi-demo того же агента")
        self.spec = Experiment(**{**data, "symbols": tuple(data["symbols"])})
        self.interval_ms = self.spec.decision_minutes * 60000
        if self.protection_only:
            self.s = replace(self.s, max_position_usdt=D(saved["risk"]["max_position_usdt"]))
        if (self.version == multi_context.EXPERIMENTAL) != self.s.experimental_demo:
            raise ValueError("Для сопровождения нужен исходный профиль Experimental")
        return MultiStorage(path, "demo", self.s.initial_capital, self.spec.symbols,
                            experimental_demo=self.s.experimental_demo)

    def __init__(self, stack, cfg, *, client=None):
        super().__init__(stack, cfg, client=client)
        if self.db.get_meta("demo_wallet") != cfg.wallet_id:
            raise TradingHalt("UID Demo не совпадает с заявленным")
        if not self.protection_only:
            self.provider = replace(self.provider, on_dispatch=self.dispatched)
        self.entry_deadline = None
        self.session_end_ms = None
        self.metrics = DemoMetrics(self.emit)
        if isinstance(self.client, BybitClient):
            self.client.demo_metrics = self.metrics
            for sdk in (self.client.private, self.client.public):
                # pybit may sleep even on its last attempt and mask the original retCode.
                sdk.retry_codes = set()
                sdk.timeout = min(4, sdk.timeout)
        self.client.minutes = self.spec.minutes
        first = self.spec.symbols[0]
        self.executor.instruments = {first: self.executor.instrument}
        for symbol in self.spec.symbols[1:]:
            self.client._demo_symbol = symbol
            self.executor.instruments[symbol] = self.client.get_instrument()
        self.executor.select(self.spec.symbols[0])
        self.db.instruments = self.executor.instruments
        self.active = None
        self.chosen = None
        self.quotes = {}
        self.last_protection = time.monotonic()
        self.confirmed = False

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
            self.emit(operation="data_gap", age_ms=now - last)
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
        started = time.monotonic()
        previous = self.last_protection
        try:
            return self._protect_assets(watchdog)
        finally:
            end = time.monotonic()
            self.emit(operation="protect_assets", duration_ms=int(1000 * (end - started)),
                      previous_age_ms=int(1000 * (started - previous)),
                      fresh_age_ms=self.protection_age(end),
                      confirmed=self.last_protection != previous)

    def protection_age(self, now):
        if not self.confirmed:
            return None
        return int(1000 * (now - self.last_protection))

    def _protect_assets(self, watchdog):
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
        self.confirmed = True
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
        risk = self.s.risk_per_trade_usdt
        if self.s.experimental_demo:
            remaining_loss = self.s.max_daily_loss_usdt + p.cash - p.day_start_equity
            risk = min(risk, remaining_loss)
        cap = min(self.s.max_position_usdt, self.s.initial_capital, risk / fraction)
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
        action, self.chosen = multi_context.decision(content, self.listed, self.active)
        if self.version != multi_context.VERSION and action == "BUY" and self.active:
            raise ValueError("position priority")
        self.db.set_meta("decision:" + str(self.candle), self.chosen or "")
        return action

    def check_signal(self, action, q, now, *, reserved=None):
        if self.s.experimental_demo and self.session_expired(now):
            raise RiskRejected("experimental session expired")
        if self.db.get_meta("exit_pending") == "1" or self.active_symbol() != self.active:
            raise RiskRejected("stop or position priority")
        if (self.chosen != self.db.symbol or self.client.symbol != self.db.symbol
                or self.db.get_meta("decision:" + str(self.candle)) != self.chosen
                or self.assets_before != self.db.assets()):
            raise RiskRejected("symbol or holdings changed")
        super().check_signal(action, q, now, reserved=reserved)

    def schema_matches(self, expected):
        mode = getattr(self.cfg, "screen_mode", self.version)
        schema = multi_context.HYBRID if mode == "prompt" else self.version
        return (expected["version"] == self.version and expected["schema"] == schema
                and expected.get("screen_mode", self.version) == mode
                and expected["schema_sha256"] == schema_hash(schema))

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
        if (self.version != multi_context.VERSION and not self.active
                and (self.blocked() or self.db.get_meta("stop_hour") == str(closed // self.interval_ms))):
            self.context = None
            self.diagnostic.update(reason="entries blocked", listed=(), skipped=len(self.spec.symbols),
                                   risk_rejection="entries blocked")
            return now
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
        # Keep the active book freshest for the priority stop check.
        ordered = sorted(self.spec.symbols, key=lambda symbol: symbol == self.active)
        for symbol in ordered:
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
        if self.entry_deadline is not None:
            self.deadline = min(self.deadline, self.entry_deadline)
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
                                turnover_24h=volumes.get(symbol, ZERO), eligible=bool(self.sizes[symbol][0]),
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
        doc = dict(
            schema=self.version, minutes=self.spec.minutes, closed_ms=closed, markets=markets,
            positions={s: pair for s, pair in self.assets_before.items() if pair[0]},
            active=self.active, cash_usdt=p.cash, equity_usdt=equity, entries_left=self.remaining(now),
            fee_rate=self.s.fee_rate, slippage_bps=self.s.max_slippage_bps, stop_pct=self.s.stop_pct)
        mode = self.cfg.screen_mode
        rows = [hybrid.screen(m, *self.sizes[m["symbol"]], self.s.fee_rate,
                              self.s.max_slippage_bps, active=m["symbol"] == self.active,
                              holding=self.assets_before[m["symbol"]][0],
                              flexible=mode in (multi_context.FLEX, "selection"),
                              legacy_selection=mode == "selection",
                              experimental=mode == multi_context.EXPERIMENTAL) for m in markets]
        for row in rows:
            rejection = self.sizes[row["symbol"]][1]
            row["risk_rejection"] = rejection
            if mode == multi_context.VERSION:
                row["reason"] = rejection
        selected, doc, batch = select_batch(doc, rows, mode)
        if self.active and not selected:
            raise TradingHalt("Требуется контекст активной позиции")
        self.diagnostic.update(screen_mode=mode,
                               candidates=sum(r["eligible"] and r["reason"] in (None, "rank") for r in rows),
                               regimes=Counter(r["regime"] for r in rows))
        self.listed = tuple(row["symbol"] for row in selected)
        self.diagnostic["sell_limit_base"] = self.sell_limit
        self.diagnostic.update(checked=len(rows), eligible=sum(row["eligible"] for row in rows),
                               excluded=Counter(row["reason"] for row in rows if row["reason"]),
                               active=self.active, listed=self.listed, markets=rows,
                               max_quote_age_ms=max(abs(now - q.timestamp) for q in self.quotes.values()))
        try:
            self.context = batch(arena.encode(doc)) if selected else None
        except ValueError:
            raise TradingHalt("Ошибка проверки контекста multi-demo") from None
        if self.context:
            prompt = arena.arena_ai.system_prompt(self.context)
            self.diagnostic["context_sha256"] = arena.digest(self.context)
            self.diagnostic["input_bytes"] = len((prompt + self.context).encode("utf-8"))
        if time.monotonic() < self.deadline:
            self.last_protection = time.monotonic()
            if self.watchdog:
                self.watchdog.touch()
        return now

    def dispatched(self):
        self.diagnostic["sent"] = True

    def skip(self, close, now, reason):
        # Record the window once, without ever touching the paid-call journal.
        with self.sql:
            self.sql.execute("""INSERT INTO decisions
                (experiment,agent,candle,version,requested,reason,profile_sha256,decision_ms)
                VALUES(?,?,?,?,0,?,?,?)""",
                (self.cfg.experiment, self.name, close, self.version, reason, self.profile_id, now))

    def emit(self, **fields):
        try:
            print(arena.encode(dict(agent=self.name, **fields)), file=sys.stderr, flush=True)
        except (OSError, ValueError):
            # A broken log stream must not interrupt stop checks or order recovery.
            pass

    def credits_used(self):
        return sum((D(row[0]) for row in self.sql.execute(
            "SELECT credits_spent FROM decisions WHERE requested=1 AND credits_spent IS NOT NULL")), ZERO)

    def request_allowed(self):
        count = self.sql.execute("SELECT count(*) FROM decisions WHERE requested=1").fetchone()[0]
        if count >= self.spec.requests:
            return False
        return not self.spec.credits or self.credits_used() < self.spec.credits

    async def monitored_cycle(self, stopped, watchdog):
        self.metrics.reset()
        started = time.monotonic()
        try:
            self.reconcile()
            if not stopped.is_set():
                await self.batch_cycle(stopped, watchdog)
        finally:
            end = time.monotonic()
            self.emit(operation="cycle", calls=sum(self.metrics.operations.values()),
                      operations=self.metrics.operations, retries=self.metrics.retries,
                      duration_ms=int((end - started) * 1000),
                      fresh_age_ms=self.protection_age(end))

    def session_expired(self, now):
        # Persist the exchange-time cutoff across restarts. A local monotonic
        # deadline also covers slow collection, model latency and the POST guard.
        if self.entry_deadline is None:
            end = int(self.db.get_meta("experimental_end_ms", 0))
            if not end:
                end = now + 3_600_000
                self.db.set_meta("experimental_end_ms", end)
            self.session_end_ms = end
            self.entry_deadline = time.monotonic() + (end - now) / 1000
        return now >= self.session_end_ms or time.monotonic() >= self.entry_deadline

    async def batch_cycle(self, stopped, watchdog):
        self.stopped = stopped
        self.watchdog = watchdog
        now = self.protect_assets(watchdog)
        if self.s.experimental_demo and not self.protection_only and self.session_expired(now):
            self.protection_only = True
            self.emit(operation="protection_only", active=self.active)
        if self.protection_only and self.entry_deadline is not None:
            if not self.active and not self.db.pending_orders() and not self.db.get_meta("wallet_warning"):
                stopped.set()
            return
        close = now // self.interval_ms * self.interval_ms
        if (stopped.is_set() or self.protection_only
                or self.sql.execute("SELECT 1 FROM decisions WHERE candle>=?", (close,)).fetchone()):
            return
        self.diagnostic = dict(window=close, active=self.active, sent=False, checked=0, eligible=0,
                               minutes=self.spec.minutes, candles=self.cfg.count, version=self.version,
                               candidates=0, risk_rejection=None, action=None, symbol=None,
                               regimes={}, excluded={}, listed=(), markets=[])
        try:
            if self.db.get_meta("exit_pending") == "1":
                self.diagnostic["reason"] = "stop priority"
            elif not self.compatible() or self.disabled():
                self.diagnostic["reason"] = "disabled or incompatible"
            elif not self.request_allowed():
                self.skip(close, now, "request or credit limit")
            else:
                await self.evaluate_window(close, now)
        except (TradingHalt, ExchangeError, ValueError, ArithmeticError) as exc:
            self.diagnostic["failure"] = type(exc).__name__
            self.diagnostic["reason"] = "market or reconciliation failure"
            if isinstance(exc, (ValueError, ArithmeticError)):
                raise TradingHalt("Ошибка входных данных multi-demo") from None
            raise
        finally:
            row = self.sql.execute("SELECT action,reason FROM decisions WHERE candle=?", (close,)).fetchone()
            self.diagnostic["valid"] = bool(row and row["action"])
            self.diagnostic["confirmed_age_ms"] = self.protection_age(time.monotonic())
            if row:
                self.diagnostic.update(reason=row["reason"], action=row["action"], symbol=self.chosen if row["action"] else None)
            self.emit(**self.diagnostic)

    async def evaluate_window(self, close, now):
        stopped, watchdog = self.stopped, self.watchdog
        now = self.prepare_batch(close, now)
        if now is None:
            self.diagnostic["reason"] = "stop priority"
            return
        if self.context is None:
            self.skip(close, now, self.diagnostic.get("reason", "no candidates"))
            return
        if stopped.is_set() or not self.compatible() or time.monotonic() >= self.deadline:
            self.diagnostic["reason"] = "expired or disabled"
            return
        if not self._reserve_context(close, now):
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
                self.diagnostic["risk_rejection"] = self.entry_rejection
                self.finish(self.entry_rejection)
                return
            fresh = self.client.get_quote()
            end = self.clock()
            verify_quote(fresh, end, self.original)
            self.trade(action, fresh, end)
            outcome = self.sql.execute("SELECT reason,link FROM decisions WHERE candle=?", (close,)).fetchone()
            if outcome["reason"] != "ready" and not outcome["link"]:
                self.diagnostic["risk_rejection"] = outcome["reason"]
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
                or cfg["version"] not in VERSIONS or db.get_meta("mode") != "demo"):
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
                       skipped=Counter(r["reason"] for r in rows if not r["requested"]),
                       rejected=Counter(r["reason"] for r in rows if r["reason"] not in ("Filled", "held", "no candidates")),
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
