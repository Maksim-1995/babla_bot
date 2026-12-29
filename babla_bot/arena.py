"""One shared hourly snapshot, two isolated paper ledgers."""
import asyncio
import hashlib
import json
import os
import sqlite3
import re
import signal
import time
from contextlib import ExitStack, closing
from dataclasses import astuple, dataclass, replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

from .arena_ai import (APPROVED_MODELS, CONTEXT_SCHEMA_VERSION, MOZG_EFFORTS,
                       MOZG_MODEL_PROFILES, PROMPT, PROMPT_SHA256, VERSION,
                       Provider, Stub, code_revision, mozg_request,
                       parse_credits, response_model_approved, safe_id, validate, validate_context,
                       validate_endpoint, validate_model)
from . import arena_budget
from .config import Settings
from .exchange import BybitClient
from .execution import PaperExecutor, _link
from .models import D, ZERO, HOUR_MS, Instrument, Candle, Quote, floor_step
from .reporting import build_report
from .risk import size_buy, update_day, RiskRejected
from .runner import validate_market
from .storage import ProcessLock, Storage

PAID_CONFIRMATION = "I_UNDERSTAND_PAID_LLM_CALLS"
OPENAI_SPEC = ("openai", "OPENAI", {"https://api.openai.com/v1"})
MOZG_SPEC = ("mozg", "MOZG", {"https://api.mozg.world/v1"})
DEEPSEEK_SPEC = ("deepseek", "DEEPSEEK",
                 {"https://api.deepseek.com", "https://api.deepseek.com/v1"})
REASONING_EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}


def encode(value):
    return json.dumps(value, default=str, separators=(",", ":"))


@dataclass(frozen=True)
class RealAgentConfig:
    provider: str
    model: str
    daily: int
    monthly: Decimal
    tokens: int
    input: Decimal
    output: Decimal
    cached: Decimal
    rate: Decimal


class Config:
    def __init__(self, env):
        def get(key, default=None):
            value = env.get("ARENA_" + key)
            return default if value is None else value

        def text(value):
            return "" if value is None else str(value).strip()

        def dec(key, default):
            raw = env.get("ARENA_" + key)
            if raw is None or str(raw).strip() == "":
                value = default if isinstance(default, Decimal) else D(default)
            else:
                try:
                    value = D(str(raw).strip())
                except Exception:
                    raise ValueError("Некорректный параметр ARENA_" + key) from None
            if not value.is_finite():
                raise ValueError("Параметр ARENA_" + key + " должен быть конечным")
            return value

        def integer(key, default):
            raw = env.get("ARENA_" + key)
            if raw is None or str(raw).strip() == "":
                return default
            try:
                return int(str(raw).strip())
            except Exception:
                raise ValueError("Некорректный параметр ARENA_" + key) from None

        self.mode = (text(env.get("ARENA_PROVIDER_MODE")) or "stub").lower()
        if self.mode not in {"stub", "real"}:
            raise ValueError("ARENA_PROVIDER_MODE должен быть stub или real")
        raw_disabled = text(env.get("ARENA_DISABLE_AGENT") or env.get("ARENA_DISABLED_AGENTS"))
        self.disabled_agents = {item.strip().lower() for item in raw_disabled.split(",") if item.strip()}
        self.block_entries = text(env.get("ARENA_BLOCK_ENTRIES")).lower() in {"1", "true", "yes", "on"}
        raw_experiment = text(env.get("ARENA_EXPERIMENT_ID"))
        self.experiment = raw_experiment or "trial1"
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", self.experiment):
            raise ValueError("Некорректный experiment_id")
        capital = dec("INITIAL_BALANCE", 10)
        self.settings = Settings(initial_capital=capital, max_position_usdt=min(capital, D("9.50")))
        self.count = integer("CANDLES", 24)
        self.timeout = float(dec("TIMEOUT_SECONDS", 12))
        self.tokens = integer("MAX_OUTPUT_TOKENS", 64)
        self.daily = integer("DAILY_REQUESTS", 24)
        self.monthly = dec("STUB_MONTHLY_USDT", 1)
        self.input = dec("STUB_INPUT_PER_M", 1)
        self.output = dec("STUB_OUTPUT_PER_M", 2)
        if (integer("INTERVAL_SECONDS", 3600) != 3600 or not 1 <= self.count <= 999
                or not 0 < self.timeout <= 60 or self.tokens < 20 or self.daily < 0
                or self.monthly < 0 or min(self.input, self.output) <= 0):
            raise ValueError("Проверьте параметры Arena")
        self.real = {}
        self.key_ids = {}
        self.providers = {}
        gpt_provider = (text(env.get("ARENA_GPT_PROVIDER")) or "openai").lower()
        if gpt_provider not in {"openai", "mozg"}:
            raise ValueError("ARENA_GPT_PROVIDER должен быть openai или mozg")
        self.gpt_provider = gpt_provider
        if self.mode == "stub":
            self.providers = {name: Stub(get(name.upper() + "_ACTION", action))
                              for name, action in (("gpt", "BUY"), ("deepseek", "HOLD"))}
            return

        if text(env.get("ARENA_CONFIRM_PAID_LLM")) != PAID_CONFIRMATION:
            raise ValueError("Для real требуется ARENA_CONFIRM_PAID_LLM=" + PAID_CONFIRMATION)
        if not raw_experiment or raw_experiment == "trial1":
            raise ValueError("Для настоящих LLM задайте новый ARENA_EXPERIMENT_ID (не trial1)")
        specs = {
            "gpt": MOZG_SPEC if gpt_provider == "mozg" else OPENAI_SPEC,
            "deepseek": DEEPSEEK_SPEC,
        }
        missing = []
        if not text(env.get("ARENA_USD_USDT_RATE")):
            missing.append("ARENA_USD_USDT_RATE")
        for name, (provider, prefix, allowed) in specs.items():
            for key in (prefix + "_API_KEY", prefix + "_MODEL", prefix + "_BASE_URL"):
                if not text(env.get(key)):
                    missing.append(key)
            suffixes = ["DAILY_REQUESTS"]
            if provider != "mozg":
                suffixes += ["INPUT_USD_PER_M", "OUTPUT_USD_PER_M",
                             "CACHED_INPUT_USD_PER_M", "MONTHLY_USDT"]
            for suffix in suffixes:
                if not text(env.get("ARENA_" + name.upper() + "_" + suffix)):
                    missing.append("ARENA_" + name.upper() + "_" + suffix)
        if missing:
            raise ValueError("Для real требуются параметры: " + ", ".join(missing))

        rate = dec("USD_USDT_RATE", None)
        if rate <= ZERO:
            raise ValueError("ARENA_USD_USDT_RATE должен быть положительным")
        for name, (provider, prefix, allowed) in specs.items():
            key = text(env.get(prefix + "_API_KEY"))
            model = text(env.get(prefix + "_MODEL"))
            if model.startswith("stub-"):
                raise ValueError("Модель настоящего провайдера не может начинаться с stub-")
            url = text(env.get(prefix + "_BASE_URL")).rstrip("/")
            validate_endpoint(provider, url)
            validate_model(provider, model)
            upper = name.upper()
            monthly = None
            prices = {"INPUT_USD_PER_M": None, "OUTPUT_USD_PER_M": None,
                      "CACHED_INPUT_USD_PER_M": None}
            if provider != "mozg":
                for suffix, positive in (("INPUT_USD_PER_M", True),
                                         ("OUTPUT_USD_PER_M", True),
                                         ("CACHED_INPUT_USD_PER_M", False)):
                    value = dec(upper + "_" + suffix, None)
                    if value < ZERO or (positive and value <= ZERO):
                        raise ValueError("Некорректный тариф ARENA_" + upper + "_" + suffix)
                    prices[suffix] = value
                monthly = dec(upper + "_MONTHLY_USDT", None)
                if monthly <= ZERO:
                    raise ValueError("Лимит ARENA_" + upper + "_MONTHLY_USDT должен быть положительным")
            daily = integer(upper + "_DAILY_REQUESTS", 0)
            if daily < 1:
                raise ValueError("Лимит ARENA_" + upper + "_DAILY_REQUESTS должен быть положительным")
            tokens = integer(upper + "_MAX_OUTPUT_TOKENS", self.tokens)
            if tokens < 20:
                raise ValueError("ARENA_" + upper + "_MAX_OUTPUT_TOKENS должен быть не меньше 20")
            if provider == "mozg":
                effort = text(env.get("ARENA_" + upper + "_REASONING_EFFORT")).lower() or None
                if effort and effort not in MOZG_EFFORTS:
                    raise ValueError("Некорректный reasoning_effort для " + upper)
                profile = MOZG_MODEL_PROFILES.get(model)
                if effort is None and profile and "none" in profile.get("efforts", set()):
                    effort = "none"
                mozg_request(model, tokens, effort)
                thinking = "disabled"
            else:
                effort = text(env.get("ARENA_" + upper + "_REASONING_EFFORT")).lower() or None
                if effort and effort not in REASONING_EFFORTS:
                    raise ValueError("Некорректный reasoning_effort для " + upper)
                thinking = "disabled"
                if provider == "deepseek":
                    thinking = (text(env.get("ARENA_DEEPSEEK_THINKING")) or "disabled").lower()
                    if thinking not in {"enabled", "disabled"}:
                        raise ValueError("ARENA_DEEPSEEK_THINKING должен быть enabled или disabled")
            self.key_ids[name] = hashlib.sha256(key.encode()).hexdigest()
            self.providers[name] = Provider(
                provider, model, url, key, timeout=self.timeout, tokens=tokens,
                thinking=thinking, reasoning_effort=effort, allow_network=True)
            self.real[name] = RealAgentConfig(
                provider=provider, model=model, daily=daily, monthly=monthly,
                tokens=tokens, input=prices["INPUT_USD_PER_M"],
                output=prices["OUTPUT_USD_PER_M"],
                cached=prices["CACHED_INPUT_USD_PER_M"], rate=rate)

    def cost(self, inputs, outputs):
        return (inputs * self.input + outputs * self.output) / 1_000_000

    def max_cost(self, name, context):
        if self.mode == "stub":
            return self.cost(len(PROMPT) + len(context), self.tokens)
        ac = self.real[name]
        if ac.provider == "mozg":
            # Only a request count can be reserved locally for MOZG.
            return None
        # UTF-8 byte count is a conservative token upper bound for this ASCII JSON.
        max_input = len((PROMPT + context).encode("utf-8")) + 64
        rate = max(ac.input, ac.cached)
        return (max_input * rate + ac.tokens * ac.output) / 1_000_000 * ac.rate

    def cost_for(self, name, inputs, outputs, cached):
        if self.mode == "stub":
            return self.cost(inputs, outputs)
        ac = self.real[name]
        if ac.provider == "mozg":
            return None
        if cached is None:
            cached = inputs if ac.cached > ac.input else 0
        return ((inputs - cached) * ac.input + cached * ac.cached
                + outputs * ac.output) / 1_000_000 * ac.rate

    def tariff(self, name):
        if self.mode == "stub":
            return encode(dict(source="stub", unit="USDT/1M", input=self.input,
                               output=self.output))
        ac = self.real[name]
        if ac.provider == "mozg":
            return encode(dict(source="mozg", currency="credits",
                               credits_field="mozg.credits_spent",
                               credits_reported="rounded_up",
                               usd_equivalent=None, server_key_spend_limit=None))
        return encode(dict(source=ac.provider, unit="USD/1M", currency="USD",
                           input=ac.input, output=ac.output, cached_input=ac.cached,
                           usd_usdt_rate=ac.rate))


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
        self.acfg = cfg.real.get(name) if cfg.mode == "real" else None
        if self.acfg is None:
            self.model = "stub-" + self.provider.action
            validate(encode({"action": self.provider.action}))
        else:
            self.model = self.acfg.model
        self.reservation = None
        self.source = "public" if public else "recording"
        path = Path("data/arena") / cfg.experiment / self.source / name / "paper.sqlite3"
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
        self.db.bind_identity(encode([cfg.experiment, self.source, name, self.model, VERSION, cfg.count]))
        self.sql = self.db.conn
        with self.sql:
            self.sql.execute("""CREATE TABLE IF NOT EXISTS decisions(
                experiment TEXT, agent TEXT, candle INTEGER, day TEXT, context TEXT,
                version TEXT, tariff TEXT, requested INTEGER, inputs INTEGER, outputs INTEGER,
                cached INTEGER, reasoning INTEGER, cost TEXT, action TEXT, reason TEXT,
                link TEXT, PRIMARY KEY(experiment,agent,candle))""")
            columns = {row["name"] for row in self.sql.execute("PRAGMA table_info(decisions)")}
            for column, kind in (("cached", "INTEGER"), ("reasoning", "INTEGER"),
                                 ("reservation", "TEXT"), ("requested_model", "TEXT"), ("provider", "TEXT"),
                                 ("response_model", "TEXT"), ("request_id", "TEXT"),
                                 ("credits_spent", "TEXT"), ("credits_rounded", "INTEGER"),
                                 ("provider_data", "TEXT")):
                if column not in columns:
                    self.sql.execute(f"ALTER TABLE decisions ADD COLUMN {column} {kind}")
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
        self.reservation = None
        maximum = cfg.max_cost(self.name, self.context)
        if self.acfg:
            day = arena_budget.utc_day()
            field = "credits_spent" if self.acfg.provider == "mozg" else "cost"
            try:
                budget = arena_budget.Budget()
                with closing(budget.db):
                    unresolved = self.sql.execute(f"""SELECT reservation FROM decisions
                        WHERE requested=1 AND {field} IS NULL""")
                    if any(not budget.resolved(row[0]) for row in unresolved):
                        reason = "unknown credits" if field == "credits_spent" else "unknown cost"
                    else:
                        self.reservation, reason = budget.reserve(
                            cfg.key_ids[self.name], cfg.experiment, self.name, self.source,
                            candle, self.acfg, maximum)
            except (sqlite3.Error, OSError, ValueError):
                reason = "budget unavailable"
        else:
            day = datetime.fromtimestamp(now / 1000, timezone.utc).date().isoformat()
            rows = list(self.sql.execute("SELECT day,cost FROM decisions WHERE requested=1 "
                                         "AND day LIKE ?", (day[:7] + "%",)))
            reason = "pending"
            if sum(r["day"] == day for r in rows) >= cfg.daily:
                reason = "daily limit"
            elif any(r["cost"] is None for r in rows):
                reason = "unknown cost"
            elif sum(D(r["cost"]) for r in rows) + maximum > cfg.monthly:
                reason = "monthly limit"
        tariff = cfg.tariff(self.name)
        with self.sql:
            self.sql.execute("""INSERT INTO decisions
                (experiment,agent,candle,day,context,version,tariff,requested,reason,requested_model,provider,reservation)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""", (cfg.experiment, self.name, candle, day,
                    self.context, VERSION, tariff, int(reason == "pending"), reason, self.model,
                    self.acfg.provider if self.acfg else "stub", self.reservation))
        self.candle = candle
        return reason == "pending"

    def finish(self, reason, link=None, request_id=None):
        with self.sql:
            self.sql.execute("""UPDATE decisions SET reason=?,link=?,
                request_id=COALESCE(?,request_id) WHERE candle=?""",
                (reason, link, request_id, self.candle))

    async def ask(self):
        if self.acfg:
            if not self.reservation:
                return None
            reservation, self.reservation = self.reservation, None
        secrets = tuple(getattr(p, "key", None) for p in self.cfg.providers.values())
        try:
            provider = self.provider
            if self.acfg and isinstance(provider, Provider) and hasattr(provider, "reservation"):
                if (provider.name != self.acfg.provider or provider.model != self.model
                        or provider.tokens != self.acfg.tokens
                        or hashlib.sha256(provider.key.encode()).hexdigest() != self.cfg.key_ids[self.name]):
                    self.finish("profile changed")
                    return None
                provider = replace(provider, reservation=reservation)
            reply = await provider(self.context)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            code = getattr(exc, "status_code", None)
            label = "error"
            if type(code) is int and 100 <= code <= 599:
                label = str(code)
            elif isinstance(exc, asyncio.TimeoutError) or type(exc).__name__ == "APITimeoutError":
                label = "APITimeoutError"
            request_id = safe_id(getattr(exc, "request_id", None), secrets)
            self.finish("provider:" + label, request_id=request_id)
            if self.acfg:
                self.record_charge(reservation, None, request_id)
            return None
        try:
            action = validate(reply.content)
        except ValueError:
            action = None
        i, o = reply.inputs, reply.outputs
        cached = getattr(reply, "cached", None)
        reasoning = getattr(reply, "reasoning", None)
        known = all(type(n) is int and 0 <= n < 2**63 for n in (i, o))
        if known and cached is not None and (
                type(cached) is not int or not 0 <= cached <= i):
            known = False
        if known and reasoning is not None and (
                type(reasoning) is not int or not 0 <= reasoning <= o):
            known = False
        is_mozg = self.acfg is not None and self.acfg.provider == "mozg"
        cost = credits = credits_rounded = provider_data = None
        if is_mozg:
            credits = parse_credits(reply.credits_spent)
            if credits is not None:
                credits_rounded = 1
                provider_data = encode({"credits_spent": int(credits)})
        elif known:
            cost = str(self.cfg.cost_for(self.name, i, o, cached))
        response_model = safe_id(reply.response_model, secrets)
        request_id = safe_id(reply.request_id, secrets)
        reason = "ready" if action else "invalid JSON/contract"
        if self.acfg:
            if type(reply.http_error) is int and 100 <= reply.http_error <= 599:
                reason = "provider:" + str(reply.http_error)
            elif not response_model_approved(self.acfg.provider, self.model, response_model):
                reason = "unapproved response model"
            elif reply.rejection:
                reason = reply.rejection if reply.rejection == "invalid envelope" else "conflicting metadata"
            elif action == "BUY" and is_mozg and credits is None:
                reason = "unknown credits"
            elif action == "BUY" and not known:
                reason = "unknown cost" if not is_mozg else "invalid usage"
            if reason != "ready":
                action = None
        with self.sql:
            self.sql.execute("""UPDATE decisions SET action=?,inputs=?,outputs=?,cached=?,
                reasoning=?,cost=?,credits_spent=?,credits_rounded=?,response_model=?,
                request_id=?,provider_data=?,reason=? WHERE candle=?""",
                (action, i if known else None, o if known else None,
                 cached if known and type(cached) is int else None,
                 reasoning if known and type(reasoning) is int else None,
                 cost, None if credits is None else str(credits), credits_rounded,
                 response_model, request_id, provider_data,
                 reason, self.candle))
        if self.acfg:
            if not self.record_charge(reservation, credits if is_mozg else cost, request_id):
                self.finish("budget unavailable")
                return None
        return action

    def record_charge(self, reservation, amount, request_id):
        try:
            budget = arena_budget.Budget()
            with closing(budget.db):
                budget.record(reservation, amount, request_id)
        except (sqlite3.Error, OSError, ValueError):
            return False
        return True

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
        is_mozg = self.acfg is not None and self.acfg.provider == "mozg"
        if is_mozg:
            credits = sum((D(r["credits_spent"]) for r in rows
                           if r["credits_spent"] is not None), ZERO)
            unknown_credits = sum(bool(r["requested"]) and r["credits_spent"] is None
                                  for r in rows)
            result.update(provider="MOZG", model=self.model,
                          provider_mode="real", tariff_currency="credits",
                          fees_usdt=fees, stub_api_known_usdt=ZERO,
                          api_known_usdt=None, after_known_usdt=None,
                          unknown_cost_calls=unknown_credits,
                          credits_spent_reported_ceil=(None if unknown_credits else credits),
                          credits_rounded_up=True,
                          unknown_credits_calls=unknown_credits)
        else:
            result.update(provider="OpenAI" if self.name == "gpt" else "DeepSeek",
                          model=self.model,
                          provider_mode="stub" if self.acfg is None else "real",
                          tariff_currency="USDT" if self.acfg is None else "USD",
                          fees_usdt=fees, stub_api_known_usdt=cost, api_known_usdt=cost,
                          after_known_usdt=D(stats["net_profit_usdt"]) - cost,
                          unknown_cost_calls=sum(r["requested"] and r["cost"] is None for r in rows))
        secrets = tuple(getattr(p, "key", None) for p in self.cfg.providers.values())
        response_models = [r["response_model"] for r in rows if safe_id(r["response_model"], secrets)]
        request_ids = [r["request_id"] for r in rows if safe_id(r["request_id"], secrets)]
        result.update(
            skipped=sum(r["reason"] not in ("Filled", "held") for r in rows),
            provider_errors=sum(r["reason"].startswith("provider:") for r in rows),
            last_reason=rows[-1]["reason"] if rows else None,
            last_stop_rejection=self.db.get_meta("stop_rejection"),
            response_model=response_models[-1] if response_models else None,
            last_request_id=request_ids[-1] if request_ids else None,
            usdt_hold_pnl=0)
        for key in ("inputs", "outputs", "requested", "cached", "reasoning"):
            result[key] = sum(r[key] or 0 for r in rows)
        for action in ("BUY", "SELL", "HOLD"):
            result[action] = sum(r["action"] == action for r in rows)
        if points:
            price = D(points[0]["ask"]) * (1 + self.s.max_slippage_bps / 10000)
            result["btc_hold_pnl_usdt"] = (capital / price * (1 - self.s.fee_rate)
                                           * D(points[-1]["bid"]) - capital)
        return result


def compare(agents):
    reports = {a.name: a.report() for a in agents}
    known_usdt = [r["api_known_usdt"] for r in reports.values()]
    results = dict(reports)
    results.update(total_unknown_calls=sum(r["unknown_cost_calls"] for r in reports.values()),
                   total_stub_known_usdt=sum(r["stub_api_known_usdt"] for r in reports.values()),
                   total_api_known_usdt=(None if any(v is None for v in known_usdt)
                                         else sum(known_usdt)))
    mozg_reports = [r for r in reports.values() if "credits_spent_reported_ceil" in r]
    if mozg_reports:
        credit_values = [r["credits_spent_reported_ceil"] for r in mozg_reports]
        results["total_credits_spent_reported_ceil"] = (
            None if any(v is None for v in credit_values) else sum(credit_values, ZERO))
        results["total_unknown_credits_calls"] = sum(
            r["unknown_credits_calls"] for r in mozg_reports)
        results["credits_rounded_up"] = True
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
    prefixes = ("ARENA_", "OPENAI_", "DEEPSEEK_", "MOZG_")
    env.update({k: v for k, v in os.environ.items() if k.startswith(prefixes)})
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
