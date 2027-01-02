"""One shared hourly snapshot, two isolated paper ledgers."""
import asyncio
import hashlib
import json
import os
import sqlite3
import re
import signal
import sys
import time
from contextlib import ExitStack, closing
from dataclasses import asdict, astuple, dataclass, replace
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
from . import arena_ai, arena_budget
from .config import RISK_ENV, Settings
from .exchange import BybitClient
from .execution import PaperExecutor, SubmissionAborted, _link, entries_blocked
from .models import D, ZERO, HOUR_MS, Instrument, Candle, Quote, floor_step
from .reporting import build_report
from .risk import RiskRejected, check_buy_exit, sell_quantity, size_buy, update_day
from .runner import ProtectionWatchdog, validate_market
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
    def __init__(self, env, *, only_agent=None, experimental_demo=False):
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
        raw_disabled = ",".join(text(env.get(k)) for k in (
            "ARENA_DISABLE_AGENT", "ARENA_DISABLED_AGENTS"))
        self.disabled_agents = {item.strip().lower() for item in raw_disabled.split(",") if item.strip()}
        if self.disabled_agents - {"gpt", "deepseek"}:
            raise ValueError("Некорректный ARENA_DISABLED_AGENTS")
        self.block_entries = False
        for key in ("ARENA_BLOCK_ENTRIES", "ARENA_BLOCK_BUYS"):
            flag = text(env.get(key)).lower()
            if flag not in {"", "0", "false", "no", "off", "1", "true", "yes", "on"}:
                raise ValueError("Некорректный " + key)
            self.block_entries |= flag in {"1", "true", "yes", "on"}
        raw_experiment = text(env.get("ARENA_EXPERIMENT_ID"))
        self.experiment = raw_experiment or "trial1"
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", self.experiment):
            raise ValueError("Некорректный experiment_id")
        self.previous = text(env.get("ARENA_PREVIOUS_EXPERIMENT_ID")) or None
        self.change = text(env.get("ARENA_CHANGE_REASON")) or "initial"
        if (self.previous and (not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", self.previous)
                               or self.previous == self.experiment)
                or self.change not in {"initial", "safety", "risk", "provider", "cost", "prompt", "code"}):
            raise ValueError("Некорректная ссылка или причина изменения профиля")
        capital = dec("INITIAL_BALANCE", 10)
        if experimental_demo:
            if only_agent not in ("deepseek", "gpt"):
                raise ValueError("Experimental требует одного Demo-агента")
            # 25 × (2% stop + two fees + two slippages + maximum spread).
            self.settings = Settings(mode="demo", experimental_demo=True, initial_capital=capital,
                                     max_position_usdt=D("25"), risk_per_trade_usdt=D("0.625"),
                                     max_daily_loss_usdt=D("0.625"))
        else:
            self.settings = Settings(initial_capital=capital, max_position_usdt=min(capital, D("9.50")))
        self.count = integer("CANDLES", 24)
        self.timeout = float(dec("TIMEOUT_SECONDS", 12))
        self.max_input = integer("MAX_INPUT_TOKENS", 512_000)
        if not 0 < self.max_input <= 512_000:
            raise ValueError("Проверьте ARENA_MAX_INPUT_TOKENS")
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
        self.options = {}
        gpt_provider = (text(env.get("ARENA_GPT_PROVIDER")) or "openai").lower()
        if gpt_provider not in {"openai", "mozg"}:
            raise ValueError("ARENA_GPT_PROVIDER должен быть openai или mozg")
        self.gpt_provider = gpt_provider
        if self.mode == "stub":
            self.providers = {name: Stub(get(name.upper() + "_ACTION", action))
                              for name, action in (("gpt", "BUY"), ("deepseek", "HOLD"))}
            if only_agent is not None:
                self.providers = {only_agent: self.providers[only_agent]}
            return

        if text(env.get("ARENA_CONFIRM_PAID_LLM")) != PAID_CONFIRMATION:
            raise ValueError("Для real требуется ARENA_CONFIRM_PAID_LLM=" + PAID_CONFIRMATION)
        if not raw_experiment or raw_experiment == "trial1":
            raise ValueError("Для настоящих LLM задайте новый ARENA_EXPERIMENT_ID (не trial1)")
        specs = {
            "gpt": MOZG_SPEC if gpt_provider == "mozg" else OPENAI_SPEC,
            "deepseek": DEEPSEEK_SPEC,
        }
        if only_agent is not None:
            specs = {only_agent: specs[only_agent]}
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
            self.options[name] = dict(endpoint=url, thinking=thinking, reasoning_effort=effort)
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
        max_input = arena_ai.input_bound(context)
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


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def experiment_profile(cfg, source):
    agents = {}
    for name, provider in cfg.providers.items():
        if cfg.mode == "real":
            agents[name] = dict(**asdict(cfg.real[name]), **cfg.options[name])
        else:
            action = "technical" if source == "demo" else provider.action
            agents[name] = dict(provider="stub", model="stub-" + action,
                                daily=cfg.daily, monthly=cfg.monthly, tokens=cfg.tokens)
        agents[name]["tariff"] = json.loads(cfg.tariff(name))
    risk = {key: getattr(cfg.settings, key) for key in RISK_ENV}
    risk["initial_capital"] = cfg.settings.initial_capital
    risk["max_position_usdt"] = cfg.settings.max_position_usdt
    risk["simulation_spread_bps"] = cfg.settings.simulation_spread_bps
    risk["poll_seconds"] = cfg.settings.poll_seconds
    risk["watchdog_seconds"] = cfg.settings.watchdog_seconds
    return encode(dict(experiment=cfg.experiment, previous=cfg.previous, change=cfg.change,
                       default_tokens=cfg.tokens,
                       mode=cfg.mode, agents=agents, source=source, version=VERSION,
                       prompt_sha256=digest(PROMPT), schema=CONTEXT_SCHEMA_VERSION,
                       schema_sha256=arena_ai.schema_digest(), revision=code_revision(),
                       timeout=cfg.timeout, max_input=cfg.max_input, interval=3600,
                       candles=cfg.count, risk=risk))


def approved_prompt():
    try:
        return (bool(PROMPT) and PROMPT == arena_ai.PROMPT and VERSION == arena_ai.VERSION
                and digest(PROMPT) == PROMPT_SHA256 == arena_ai.prompt_sha256(VERSION))
    except (ValueError, OSError):
        return False


def bind_profile(root, expected):
    """Serialize first use across agents and sources. Never adopt an existing ledger."""
    path = root / "profile.json"
    with ProcessLock(root / "profile.lock"):
        if path.is_symlink() or (path.exists() and path.stat().st_nlink != 1):
            raise ValueError("Небезопасный путь профиля")
        if not path.exists():
            if any(root.glob("*/*/paper.sqlite3")) or not approved_prompt():
                return None
            tmp = path.with_suffix(".tmp")
            with tmp.open("x", encoding="utf-8") as file:
                file.write(expected)
                file.flush()
                os.fsync(file.fileno())
            tmp.replace(path)
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return None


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
        self._configure(cfg, name, public)
        path = Path("data/arena") / cfg.experiment / self.source / name / "paper.sqlite3"
        if path.resolve() != path.absolute() or (path.exists() and path.stat().st_nlink != 1):
            raise ValueError("Путь состояния Arena не изолирован")
        if (report or self.protection_only) and not path.exists():
            raise ValueError("Нет данных Arena")
        self.root = path.parents[2]
        self._profile(cfg)
        existing = path.exists()
        if existing:
            # Inspect the original capital and identity before opening a writable connection.
            with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True)) as conn:
                meta = dict(conn.execute("SELECT key,value FROM metadata"))
            if meta.get("mode") != "paper" or not meta.get("identity"):
                raise ValueError("Неизвестная БД")
            identity = json.loads(meta["identity"])
            if identity[:3] != [cfg.experiment, self.source, name]:
                raise ValueError("Состояние привязано к другому API-аккаунту")
            self.model = identity[3]
            self.ledger_window = identity[5]
            if type(self.ledger_window) is not int or not 1 <= self.ledger_window <= 999:
                raise ValueError("Неизвестное окно свечей")
            capital = D(meta["initial_capital"])
            if capital != self.s.initial_capital:
                self.s = replace(self.s, initial_capital=capital,
                                 max_position_usdt=min(capital, Settings.max_position_usdt))
        if report:
            self.db = Storage.open_report(path)
            stack.callback(self.db.close)
            self.sql = self.db.conn
            self.profile_id = self.db.get_meta("profile_sha256")
            if not self.profile_id:
                self.profile_error = "legacy profile"
            elif self.db.get_meta("profile_retired_utc"):
                self.profile_error = "profile retired"
            return
        stack.enter_context(ProcessLock(path.with_suffix(".lock")))
        if self.protection_only:
            try:
                saved = json.loads(self.profile_path.read_text())
            except (ValueError, OSError):
                saved = None
        else:
            saved = bind_profile(self.root, self.proposed)
        if not isinstance(saved, dict) or encode(saved) != self.proposed or not approved_prompt():
            self.profile_error = "profile changed" if saved else "unverified profile"
        if self.protection_only:
            self.profile_error = "protection only"
        self.db = Storage(path, "paper", self.s.initial_capital)
        stack.callback(self.db.close)
        if existing:
            if self.db.get_meta("profile_sha256") != self.profile_id:
                self.profile_error = "profile changed" if self.db.get_meta("profile_sha256") else "legacy profile"
            if (not self.protection_only and self.model.startswith("stub-") and cfg.mode == "real"
                    and not self.db.portfolio().btc):
                raise ValueError("Состояние привязано к другому API-аккаунту")
            self.profile_id = self.db.get_meta("profile_sha256")
            if self.profile_id and self.db.get_meta("profile_retired_utc"):
                self.profile_error = "profile retired"
            elif self.profile_id and self.profile_error and not self.protection_only:
                self.db.set_meta("profile_retired_utc", datetime.now(timezone.utc).isoformat())
            if self.profile_error and isinstance(saved, dict) and digest(encode(saved)) == self.profile_id:
                risk = saved["risk"]
                self.s = replace(self.s, **{k: type(getattr(self.s, k))(risk[k]) for k in RISK_ENV})
        else:
            self.db.bind_identity(encode([cfg.experiment, self.source, name, self.model, VERSION, cfg.count]))
            if not self.profile_error:
                self.db.set_meta("profile_sha256", self.profile_id)
                self.db.set_meta("profile_created_utc", datetime.now(timezone.utc).isoformat())
        self.sql = self.db.conn
        if self.profile_error:
            print(self.name, self.profile_error, "только сопровождение и стопы", file=sys.stderr)
        if cfg.block_entries:
            (self.root / "BLOCK_ENTRIES").touch()
        for disabled in cfg.disabled_agents:
            (self.root / ("DISABLE_" + disabled)).touch()
        self.executor = PaperExecutor(self.db, self.s.fee_rate, self.s.max_slippage_bps,
                                      settings=self.s)
        self.executor.recover()
        # Historical databases without an approved profile need only stop supervision.
        if self.profile_error and existing:
            return
        self._decisions()

    def _decisions(self):
        with self.sql:
            self.sql.execute("""CREATE TABLE IF NOT EXISTS decisions(
                experiment TEXT, agent TEXT, candle INTEGER, day TEXT, context TEXT,
                version TEXT, tariff TEXT, requested INTEGER, inputs INTEGER, outputs INTEGER,
                cached INTEGER, reasoning INTEGER, cost TEXT, action TEXT, reason TEXT,
                link TEXT, PRIMARY KEY(experiment,agent,candle))""")
            columns = {row["name"] for row in self.sql.execute("PRAGMA table_info(decisions)")}
            for column, kind in (("signal_id", "TEXT"), ("decision_ms", "INTEGER"),
                                 ("elapsed_ms", "INTEGER"),
                                 ("profile_sha256", "TEXT"), ("messages_sha256", "TEXT"),
                                 ("cached", "INTEGER"), ("reasoning", "INTEGER"),
                                 ("reservation", "TEXT"), ("requested_model", "TEXT"), ("provider", "TEXT"),
                                 ("response_model", "TEXT"), ("request_id", "TEXT"),
                                 ("credits_spent", "TEXT"), ("credits_rounded", "INTEGER"),
                                 ("provider_data", "TEXT")):
                if column not in columns:
                    self.sql.execute(f"ALTER TABLE decisions ADD COLUMN {column} {kind}")
        with self.sql:
            self.sql.execute("UPDATE decisions SET reason='unknown' WHERE reason='pending'")
            self.sql.execute("""UPDATE decisions SET reason=COALESCE(
                (SELECT status FROM orders WHERE orders.link=decisions.link),'interrupted')
                WHERE reason IN ('ready','submitting')""")

    def _configure(self, cfg, name, public):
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
        self.stopped = asyncio.Event()
        self.protection_only = getattr(cfg, "protection_only", False)
        self.deadline = 0
        self.source = "public" if public else "recording"

    version = VERSION
    interval_ms = HOUR_MS

    def parse_response(self, content):
        return validate(content)

    def _profile(self, cfg):
        self.profile_path = self.root / "profile.json"
        self.profile_error = None
        self.proposed = experiment_profile(cfg, self.source)
        self.profile_id = digest(self.proposed)
        self.initial_timeout = cfg.timeout
        self.ledger_window = cfg.count
        self.approved_config = json.loads(self.proposed)

    def disabled(self):
        return (self.name in self.cfg.disabled_agents
                or (self.root / ("DISABLE_" + self.name)).exists())

    def blocked(self):
        return (self.cfg.block_entries or (self.root / "BLOCK_ENTRIES").exists()
                or entries_blocked(self.s, self.db) or self.db.get_meta("exit_pending") == "1")

    def _provider_matches(self, approved):
        if not self.acfg:
            return True
        provider = self.provider
        if not isinstance(provider, Provider) or provider.name != self.acfg.provider or provider.model != self.model:
            return False
        if not isinstance(provider, arena_ai.Provider):
            return provider is self.cfg.providers[self.name]
        return (provider.url == approved["endpoint"] and provider.thinking == approved["thinking"]
                and provider.reasoning_effort == approved["reasoning_effort"]
                and provider.timeout == self.initial_timeout and provider.tokens == self.acfg.tokens
                and hashlib.sha256(provider.key.encode()).hexdigest() == self.cfg.key_ids[self.name])

    def schema_matches(self, expected):
        return (VERSION == expected["version"] and CONTEXT_SCHEMA_VERSION == expected["schema"]
                and arena_ai.schema_digest() == expected["schema_sha256"])

    def compatible(self):
        if self.profile_error:
            return False
        # A local interruption may shorten a wait. It cannot extend the approved
        # timeout, raise a budget, or change the parameters sent to the SDK.
        try:
            expected = self.approved_config
            profile = expected["agents"][self.name]
            if (not self._provider_matches(profile) or not approved_prompt()
                    or self.cfg.settings != self.s or self.cfg.mode != expected["mode"]
                    or self.cfg.experiment != expected["experiment"]
                    or self.cfg.tokens != expected["default_tokens"]
                    or json.loads(self.cfg.tariff(self.name)) != profile["tariff"]
                    or (not self.acfg and (self.cfg.daily > profile["daily"]
                        or self.cfg.monthly > D(profile["monthly"])))
                    or self.cfg.count != expected["candles"] or self.cfg.max_input != expected["max_input"]
                    or self.cfg.timeout > self.initial_timeout or self.acfg != self.cfg.real.get(self.name)
                    or not self.schema_matches(expected)
                    or code_revision() != expected["revision"] or self.profile_path.read_text() != self.proposed
                    or self.db.get_meta("profile_sha256") != self.profile_id):
                self.profile_error = "profile changed"
        except (OSError, ValueError, KeyError, TypeError):
            self.profile_error = "unverified profile"
        if self.profile_error:
            self.db.set_meta("profile_retired_utc", datetime.now(timezone.utc).isoformat())
            print(self.name, self.profile_error, "сигналы отключены, контроль стопов активен",
                  file=sys.stderr, flush=True)
        return not self.profile_error

    def mark(self, q, now):
        p = self.db.portfolio()
        update_day(p, now, q.bid)
        self.db.save_portfolio(p)
        self.db.add_point(dict(timestamp=now, cash=p.cash, btc=p.btc, equity=p.equity(q.bid),
                               realized_pnl=p.realized_pnl, bid=q.bid, ask=q.ask))

    def reserve(self, market, now):
        if self.protection_only or not self.compatible():
            return False
        candle = market["closed_ms"]
        if self.sql.execute("SELECT 1 FROM decisions WHERE candle=?", (candle,)).fetchone():
            return False
        self.prepare_context(market, now)
        return self._reserve_context(candle, now)

    def prepare_context(self, market, now):
        p = self.db.portfolio()
        last = self.sql.execute("SELECT action FROM decisions WHERE action IS NOT NULL "
                                "ORDER BY candle DESC LIMIT 1").fetchone()
        self.original = self.executor.instrument
        self.position = astuple(p)
        self.entry_rejection = None
        try:
            if self.blocked():
                raise RiskRejected("entries blocked")
            if self.db.get_meta("stop_hour") == str(now // self.interval_ms):
                raise RiskRejected("stop priority")
            limit = self.buy_size(p, market["ask"], market["spread_bps"])
        except RiskRejected as exc:
            self.entry_rejection = str(exc)
            limit = ZERO
        self.buy_limit = limit
        self.ref_ask, self.ref_bid = market["ask"], market["bid"]
        self.initial_ms = now
        self.started_at = time.monotonic()
        self.deadline = self.started_at + min(self.cfg.timeout, self.initial_timeout, 15)
        self.initial_quote_ms = market["timestamp_ms"]
        self.deadline = min(self.deadline, self.started_at + (15_000 - abs(
            now - self.initial_quote_ms)) / 1000)
        self.sell_limit = self.sell_size(p, self.ref_bid) if p.btc else None
        self.context = encode(dict(market=market, cash_usdt=p.cash, btc=p.btc,
                                   equity_usdt=p.equity(market["bid"]),
                                   entry=p.cost_basis / p.btc if p.btc else None,
                                   buy_limit_usdt=limit, last_action=last[0] if last else None,
                                   fee_rate=self.s.fee_rate, slippage_bps=self.s.max_slippage_bps))

    def _reserve_context(self, candle, now):
        cfg = self.cfg
        self.reservation = None
        day = arena_budget.utc_day() if self.acfg else datetime.fromtimestamp(
            now / 1000, timezone.utc).date().isoformat()
        failure = None
        try:
            validate_context(self.context)
        except ValueError:
            failure = "invalid context"
            self.context = None
        if self.disabled():
            failure = "agent disabled"
        elif self.db.pending_orders() or self.db.get_meta("wallet_warning"):
            failure = "reconciliation required"
        elif not failure and arena_ai.input_bound(self.context) > cfg.max_input:
            failure = "input limit"
        maximum = None if failure else cfg.max_cost(self.name, self.context)
        if failure:
            reason = failure
        elif self.acfg:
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
        self.signal_id = digest(encode([self.profile_id, self.name, candle, now, self.context]))
        self.message_hash = digest(encode(arena_ai.messages(self.context))) if self.context else None
        with self.sql:
            self.sql.execute("""INSERT INTO decisions
                (experiment,agent,candle,day,context,version,tariff,requested,reason,requested_model,provider,reservation,
                 profile_sha256,messages_sha256,signal_id,decision_ms)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (cfg.experiment, self.name, candle, day,
                    self.context, self.version, tariff, int(reason == "pending"), reason, self.model,
                    self.acfg.provider if self.acfg else "stub", self.reservation, self.profile_id,
                    self.message_hash, self.signal_id, now))
        self.candle = candle
        return reason == "pending"

    def finish(self, reason, link=None, request_id=None):
        with self.sql:
            self.sql.execute("""UPDATE decisions SET reason=?,link=COALESCE(?,link),
                request_id=COALESCE(?,request_id),elapsed_ms=? WHERE candle=?""",
                (reason, link, request_id, self.elapsed(), self.candle))

    def elapsed(self):
        return max(0, int((time.monotonic() - self.started_at) * 1000))

    async def ask(self):
        reason = None
        if not self.compatible():
            reason = self.profile_error
        elif self.stopped.is_set():
            reason = "stopped"
        elif self.disabled():
            reason = "agent disabled"
        elif self.db.pending_orders() or self.db.get_meta("wallet_warning"):
            reason = "reconciliation required"
        elif self.position != astuple(self.db.portfolio()):
            reason = "position changed"
        elif self.buy_limit and self.blocked():
            reason = "entries blocked"
        elif digest(encode(arena_ai.messages(self.context))) != self.message_hash:
            reason = "context changed"
        elif time.monotonic() >= self.deadline:
            reason = "expired"
        if reason:
            self.finish(reason)
            return None
        if self.acfg:
            if not self.reservation:
                return None
            reservation, self.reservation = self.reservation, None
        secrets = tuple(getattr(p, "key", None) for p in self.cfg.providers.values())
        try:
            provider = self.provider
            if self.acfg and isinstance(provider, arena_ai.Provider):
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
            action = self.parse_response(reply.content)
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
            elif known and (i > self.cfg.max_input or o > self.acfg.tokens):
                reason = "usage exceeds profile"
            elif (action == "BUY" or self.version != VERSION) and is_mozg and credits is None:
                reason = "unknown credits"
            elif (action == "BUY" or self.source == "demo") and not known:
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

    def buy_size(self, p, ask, spread):
        inst = self.executor.instrument
        if p.btc and not self.db.rounding_remainder(inst.qty_step, self.s.fee_rate):
            raise RiskRejected("Остаток BTC требует сверки")
        return size_buy(p, ask, inst, self.s, spread)

    def sell_size(self, p, bid):
        worst = bid * (1 - self.s.max_slippage_bps / 10000)
        return sell_quantity(p.btc, worst, self.executor.instrument, self.s.fee_rate,
                             reserve_base_fee=True)

    def check_signal(self, action, q, now, *, reserved=None):
        if self.stopped.is_set():
            raise RiskRejected("stopped")
        if not self.compatible() or self.disabled():
            raise RiskRejected(self.profile_error or "agent disabled")
        if (any(row["link"] != reserved for row in self.db.pending_orders())
                or self.db.get_meta("wallet_warning")):
            raise RiskRejected("reconciliation required")
        if self.position != astuple(self.db.portfolio()):
            raise RiskRejected("position changed")
        row = self.sql.execute("""SELECT signal_id,context,action,reason,messages_sha256,profile_sha256
                                  FROM decisions
                                  WHERE candle=?""", (self.candle,)).fetchone()
        if (row is None or row["signal_id"] != self.signal_id or row["context"] != self.context
                or row["action"] != action or row["reason"] not in ("ready", "submitting")
                or row["messages_sha256"] != self.message_hash or row["profile_sha256"] != self.profile_id):
            raise RiskRejected("decision changed")
        if (now // self.interval_ms != self.initial_ms // self.interval_ms or now < self.initial_ms
                or now - self.initial_ms > 15_000 or time.monotonic() > self.deadline
                or q.timestamp < self.initial_quote_ms or abs(now - q.timestamp) > 15_000
                or abs(now - self.initial_quote_ms) > 15_000
                or (self.source in ("public", "demo") and (abs(time.time() * 1000 - q.timestamp) > 15_000
                    or int(time.time() * 1000) // self.interval_ms != self.initial_ms // self.interval_ms))):
            raise RiskRejected("expired")
        if self.original != self.executor.instrument:
            raise RiskRejected("instrument changed")
        if action == "BUY":
            if self.blocked():
                raise RiskRejected("entries blocked")
            if self.db.get_meta("stop_hour") == str(now // self.interval_ms):
                raise RiskRejected("stop priority")
            if self.buy_limit <= ZERO:
                raise RiskRejected(self.entry_rejection or "initial buy limit")
        if action in ("BUY", "SELL"):
            reference, price = ((self.ref_ask, q.ask) if action == "BUY" else (self.ref_bid, q.bid))
            if abs(price - reference) * 10000 > reference * self.s.max_slippage_bps:
                raise RiskRejected("price moved")

    def trade(self, action, q, now, stop=False):
        if not stop:
            row = self.sql.execute("SELECT reason FROM decisions WHERE candle=?",
                                   (getattr(self, "candle", None),)).fetchone()
            if row is None or row["reason"] != "ready":
                return
        if stop and action != "SELL":
            raise ValueError("Защитный выход допускает только SELL")
        inst = self.executor.instrument
        try:
            if type(action) is not str or action not in ("BUY", "HOLD", "SELL"):
                raise RiskRejected("invalid action")
            if not stop:
                self.check_signal(action, q, now)
            if action == "HOLD":
                self.finish("held")
                return
            p = self.db.portfolio()
            if action == "BUY":
                current = self.buy_size(p, q.ask, q.spread_bps)
                qty = min(self.buy_limit, current)
                worst = q.ask * (1 + self.s.max_slippage_bps / 10000)
                check_buy_exit(qty, worst, inst, self.s, q.spread_bps, p)
            else:
                qty = self.sell_size(p, q.bid)
                if qty is None or (not stop and self.sell_limit is None):
                    raise RiskRejected("Нет BTC или сумма меньше минимума Bybit")
                if not stop:
                    qty = min(qty, self.sell_limit)
            side = action.title()
            if not stop:
                self.check_signal(action, q, now)
                self.finish("submitting", _link(self.db, side, now))
                if self.stopped.is_set():
                    raise RiskRejected("stopped")

            link, status = self._submit(side, qty, now, q, stop, p, inst)
        except (RiskRejected, SubmissionAborted) as exc:
            if stop:
                self.db.set_meta("stop_rejection", str(exc))
            else:
                self.finish(str(exc))
            return
        if not stop:
            self.finish(status, link)
        self.mark(q, now)

    def _submit(self, side, qty, now, q, stop, p, inst):
        action = side.upper()

        def guard(checked_side, checked_qty):
            if self.stopped.is_set():
                raise SubmissionAborted("stopped")
            if not stop:
                self.check_signal(action, q, now)
            elif (self.db.pending_orders() or self.db.get_meta("wallet_warning")
                  or astuple(p) != astuple(self.db.portfolio())):
                raise SubmissionAborted("reconciliation required")
            if side != checked_side or qty != checked_qty:
                raise SubmissionAborted("order changed")
            return qty, now, inst, q

        self.executor.guard = guard
        try:
            link = self.executor.submit(side, qty, now, q)
        finally:
            self.executor.guard = None
        return link, "Filled"

    def protect(self, q, now):
        self.mark(q, now)
        p = self.db.portfolio()
        if self.db.pending_orders() or self.db.get_meta("wallet_warning"):
            self.db.set_meta("stop_rejection", "reconciliation required")
            return
        if not p.btc or self.db.rounding_remainder(self.executor.instrument.qty_step, self.s.fee_rate):
            self.db.set_meta("exit_pending", "0")
            return
        if (self.db.get_meta("exit_pending") == "1"
                or q.bid * p.btc <= p.cost_basis * (1 - self.s.stop_pct)):
            self.db.set_meta("stop_hour", now // self.interval_ms)
            self.db.set_meta("exit_pending", "1")
            self.trade("SELL", q, now, stop=True)
            after = self.db.portfolio()
            if not after.btc or self.db.rounding_remainder(self.executor.instrument.qty_step, self.s.fee_rate):
                self.db.set_meta("exit_pending", "0")
                self.db.set_meta("stop_rejection", "")

    def report(self):
        points = self.db.equity_points()
        p = self.db.portfolio()
        capital = self.s.initial_capital
        if points:
            points[-1]["equity"] = str(p.equity(D(points[-1]["bid"])))
        stats = build_report(points, p, capital, self.s, self.db.executed_orders())
        rows = [dict.fromkeys(("response_model", "request_id", "cached", "reasoning",
                               "credits_spent")) | dict(row)
                for row in self.sql.execute("SELECT * FROM decisions ORDER BY candle")]
        cost = sum((D(r["cost"]) for r in rows if r["cost"]), ZERO)
        fees = sum((D(r["fee"]) * (D(r["price"]) if r["fee_coin"] == "BTC" else 1)
                    for r in self.sql.execute("SELECT * FROM fills")), ZERO)
        fields = ("initial_capital_usdt", "cash_usdt", "btc", "final_equity_usdt",
                  "realized_pnl_usdt", "unrealized_pnl_usdt", "net_profit_usdt",
                  "return_pct", "max_drawdown_pct", "trade_count")
        result = {k: stats[k] for k in fields}
        result.update(profile_sha256=self.profile_id, profile_error=self.profile_error,
                      profile_created_utc=self.db.get_meta("profile_created_utc"),
                      profile_retired_utc=self.db.get_meta("profile_retired_utc"),
                      disabled=self.disabled(), block_entries=self.blocked())
        is_stub = self.model.startswith("stub-")
        is_mozg = not is_stub and (self.model in MOZG_MODEL_PROFILES or any(
            row["tariff"] and json.loads(row["tariff"]).get("source") == "mozg" for row in rows))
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
                          provider_mode="stub" if is_stub else "real",
                          tariff_currency="USDT" if is_stub else "USD",
                          fees_usdt=fees, stub_api_known_usdt=cost, api_known_usdt=cost,
                          after_known_usdt=D(stats["net_profit_usdt"]) - cost,
                          unknown_cost_calls=sum(r["requested"] and r["cost"] is None for r in rows))
        secrets = tuple(getattr(p, "key", None) for p in self.cfg.providers.values())
        response_models = [r["response_model"] for r in rows if safe_id(r["response_model"], secrets)]
        request_ids = [r["request_id"] for r in rows if safe_id(r["request_id"], secrets)]
        result.update(
            skipped=sum(r["reason"] not in ("Filled", "held") for r in rows),
            provider_errors=sum(r["reason"].startswith("provider:") for r in rows),
            last_reason=self.profile_error or (rows[-1]["reason"] if rows else None),
            last_stop_rejection=self.db.get_meta("stop_rejection"),
            exit_pending=self.db.get_meta("exit_pending") == "1",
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


async def cycle(client, agents, cfg, stopped, watchdog=None):
    recording = isinstance(client, Recording)
    count = (cfg.count if any(a.compatible() for a in agents)
             else min(a.ledger_window for a in agents))

    async def read(fetch):
        # Only the public client crosses this boundary. SQLite stays on the loop thread.
        return fetch() if recording else await asyncio.to_thread(fetch)

    def history():
        boundary = client.server_time() // HOUR_MS * HOUR_MS
        return boundary, client.get_candles(limit=count, end=boundary - 1)

    def snapshot():
        return client.get_instrument(), client.get_quote(), client.server_time()

    boundary, candles = await read(history)

    async def fresh():
        instrument, q, now = await read(snapshot)
        clock = (lambda: now / 1000) if recording else time.time
        current = candles
        if now // HOUR_MS * HOUR_MS != boundary:
            # At rollover the old signal expires, but a fresh stop still takes priority.
            current = await read(lambda: client.get_candles(
                limit=count, end=now // HOUR_MS * HOUR_MS - 1))
            instrument, q, now = await read(snapshot)
        closed = validate_market(current, q, now, count - 1, clock=clock)[-count:]
        if any(c.volume < 0 for c in closed):
            raise ValueError("Отрицательный объём")
        if any(now < int(a.db.get_meta("last_ms", 0)) for a in agents):
            raise ValueError("Время рынка пошло назад")
        for a in agents:
            previous_ms = int(a.db.get_meta("last_ms", now))
            if (not recording and a.s.watchdog_seconds > 0
                    and now - previous_ms > a.s.watchdog_seconds * 1000):
                (a.root / "BLOCK_ENTRIES").touch()
                print(a.name, "Перерыв контроля. BUY заблокирован до сверки.", file=sys.stderr)
            a.stopped = stopped
            a.executor.instrument = instrument
            a.db.set_meta("last_ms", now)
            if not stopped.is_set():
                a.protect(q, now)
        if watchdog:
            watchdog.touch()
        return q, now, closed

    q, now, closed = await fresh()
    if stopped.is_set() or now // HOUR_MS * HOUR_MS != boundary:
        return
    if closed[-1].timestamp + HOUR_MS != boundary:
        raise ValueError("Свеча не соответствует времени запроса")
    market = dict(symbol="BTCUSDT", timestamp_ms=q.timestamp, bid=q.bid, ask=q.ask,
                  price=q.bid, spread_bps=q.spread_bps, closed_ms=closed[-1].timestamp + HOUR_MS,
                  change_1h_pct=(closed[-1].close / closed[-1].open - 1) * 100,
                  hourly_ohlcv=[astuple(c) for c in closed])
    tasks = {}
    try:
        for a in agents:
            if not stopped.is_set() and a.reserve(market, now):
                tasks[asyncio.create_task(a.ask())] = a
        pending = set(tasks)
        while pending and not stopped.is_set():
            remaining = min(tasks[t].deadline for t in pending) - time.monotonic()
            done, pending = await asyncio.wait(
                pending, timeout=max(0, min(remaining, 2)), return_when=asyncio.FIRST_COMPLETED)
            if stopped.is_set():
                break
            for task in tuple(pending):
                if time.monotonic() >= tasks[task].deadline or tasks[task].disabled():
                    task.cancel()
                    pending.remove(task)
                    tasks[task].finish("agent disabled" if tasks[task].disabled() else "provider:Timeout")
            # Stops also run after a timeout, refusal or an actionless response.
            quote, end, _ = await fresh()
            if stopped.is_set():
                break
            for task in done:
                agent = tasks[task]
                if task.cancelled():
                    agent.finish("provider:cancelled")
                    continue
                action = task.result()
                if action is not None:
                    agent.trade(action, quote, end)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for a in tasks.values():
            with a.sql:
                a.sql.execute("""UPDATE decisions SET elapsed_ms=COALESCE(elapsed_ms,?),
                    reason=CASE WHEN reason IN ('ready','pending') THEN ? ELSE reason END
                    WHERE candle=?""", (a.elapsed(),
                        "stopped" if stopped.is_set() else "market interrupted", a.candle))



async def loop(client, agents, cfg, once, stopped, watchdog=None):
    while not stopped.is_set():
        await cycle(client, agents, cfg, stopped, watchdog)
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
    protection_only = getattr(args, "protect_only", False)
    if args.report or protection_only:
        env = {"ARENA_EXPERIMENT_ID": env.get("ARENA_EXPERIMENT_ID")}
    if protection_only and not env["ARENA_EXPERIMENT_ID"]:
        raise ValueError("--protect-only требует явный ARENA_EXPERIMENT_ID")
    cfg = Config(env)
    cfg.protection_only = protection_only
    with ExitStack() as stack:
        agents = [Agent(stack, cfg, name, args.public, args.report) for name in cfg.providers]
        if not args.report:
            client = BybitClient("paper") if args.public else Recording()
            stopped = asyncio.Event()
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous = signal.signal(sig, lambda *_: stopped.set())
                stack.callback(signal.signal, sig, previous)
            try:
                watchdog = ProtectionWatchdog(cfg.settings.watchdog_seconds,
                                              notify=lambda msg: print(msg, file=sys.stderr, flush=True))
                watchdog.start()
                stack.callback(watchdog.stop)
                asyncio.run(loop(client, agents, cfg, args.once or not args.public, stopped, watchdog))
            finally:
                print("Arena завершена. Контроль защитных выходов прекращён.", file=sys.stderr)
                for a in agents:
                    print(a.name, "BTC", a.db.portfolio().btc, "pending", len(a.db.pending_orders()),
                          "exit_pending", a.db.get_meta("exit_pending") == "1")
        compare(agents)
    return 0
