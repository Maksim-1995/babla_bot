"""Local paid-call journal. A NULL amount is a durable interlock."""
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path


def utc_day():
    return datetime.now(timezone.utc).date().isoformat()


def journal_path():
    return Path.home() / ".local/state/babla_bot/arena.sqlite3"


class Budget:
    def __init__(self):
        path = journal_path()
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if path.resolve() != path.absolute() or (path.exists() and path.stat().st_nlink != 1):
            raise ValueError("Небезопасный путь журнала расходов")
        self.db = sqlite3.connect(path, timeout=1)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS profiles(
                experiment TEXT, agent TEXT, fingerprint TEXT, provider TEXT, model TEXT,
                PRIMARY KEY(experiment,agent));
            CREATE TABLE IF NOT EXISTS calls(
                id TEXT PRIMARY KEY, fingerprint TEXT, experiment TEXT, agent TEXT,
                source TEXT, candle INTEGER, day TEXT, unit TEXT, daily INTEGER,
                monthly TEXT, maximum TEXT, reported TEXT, request_id TEXT,
                UNIQUE(experiment,agent,source,candle));
            CREATE INDEX IF NOT EXISTS key_day ON calls(fingerprint,day);
            CREATE TABLE IF NOT EXISTS dispatch(
                id TEXT PRIMARY KEY REFERENCES calls(id), started_at TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE IF NOT EXISTS reconciliation(
                id TEXT PRIMARY KEY REFERENCES calls(id), amount TEXT NOT NULL,
                evidence_sha256 TEXT UNIQUE NOT NULL, verified_at TEXT DEFAULT CURRENT_TIMESTAMP);
        """)

    def reserve(self, fingerprint, experiment, agent, source, candle, profile, maximum):
        unit = "credits" if profile.provider == "mozg" else "USDT"
        with self.db:
            # Commit before the HTTP call. Concurrent writers must observe the reservation.
            self.db.execute("BEGIN IMMEDIATE")
            day = utc_day()
            identity = (experiment, agent, fingerprint, profile.provider, profile.model)
            self.db.execute("INSERT OR IGNORE INTO profiles VALUES(?,?,?,?,?)", identity)
            saved = self.db.execute("SELECT * FROM profiles WHERE experiment=? AND agent=?",
                                    (experiment, agent)).fetchone()
            if tuple(saved) != identity:
                return None, "profile changed"
            rows = self.db.execute("""
                SELECT day,unit,daily,monthly,COALESCE(r.amount,c.reported) AS amount
                FROM calls c LEFT JOIN reconciliation r USING(id)
                WHERE fingerprint=? AND (day LIKE ? OR (reported IS NULL AND r.id IS NULL))
                """, (fingerprint, day[:7] + "%")).fetchall()
            if any(row["unit"] != unit for row in rows):
                return None, "incompatible currency"
            if any(row["amount"] is None for row in rows):
                return None, "unknown credits" if unit == "credits" else "unknown cost"
            today = [row for row in rows if row["day"] == day]
            daily = min([profile.daily] + [row["daily"] for row in today])
            if len(today) >= daily:
                return None, "daily limit"
            monthly = None
            if unit == "USDT":
                monthly = min([profile.monthly] + [Decimal(row["monthly"]) for row in rows])
                if sum(Decimal(row["amount"]) for row in rows) + maximum > monthly:
                    return None, "monthly limit"
            call = uuid.uuid4().hex
            inserted = self.db.execute("""
                INSERT OR IGNORE INTO calls
                (id,fingerprint,experiment,agent,source,candle,day,unit,daily,monthly,maximum)
                VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                (call, fingerprint, experiment, agent, source, candle, day, unit, daily,
                 str(monthly) if monthly is not None else None,
                 str(maximum) if maximum is not None else None))
            if not inserted.rowcount:
                return None, "already reserved"
            return call, "pending"

    def claim(self, call, fingerprint, provider, model):
        with self.db:
            changed = self.db.execute("""
                INSERT OR IGNORE INTO dispatch(id)
                SELECT c.id FROM calls c JOIN profiles p USING(experiment,agent,fingerprint)
                LEFT JOIN reconciliation r ON c.id=r.id
                WHERE c.id=? AND c.fingerprint=? AND p.provider=? AND p.model=?
                AND c.reported IS NULL AND r.id IS NULL AND c.day=?""",
                (call, fingerprint, provider, model, utc_day()))
            if not changed.rowcount:
                raise PermissionError("Требуется новый резерв расходов")

    def resolved(self, call):
        return self.db.execute("SELECT 1 FROM reconciliation WHERE id=?", (call,)).fetchone()

    def record(self, call, amount, request_id):
        with self.db:
            changed = self.db.execute("""
                UPDATE calls SET reported=?,request_id=? WHERE id=? AND reported IS NULL
                AND NOT EXISTS(SELECT 1 FROM reconciliation WHERE id=?)""",
                (str(amount) if amount is not None else None, request_id, call, call))
            if changed.rowcount != 1:
                raise ValueError("Резерв уже закрыт или отсутствует")

    def reconcile(self, call, unit, amount, evidence_sha256):
        """Operator only, after matching the call against a provider statement."""
        amount = Decimal(amount)
        if (not amount.is_finite() or not 0 <= amount < 2**63
                or not re.fullmatch("[0-9a-f]{64}", evidence_sha256)):
            raise ValueError("Требуются сумма и SHA-256 подтверждения")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute("SELECT unit,reported FROM calls WHERE id=?", (call,)).fetchone()
            if not row or row["unit"] != unit or row["reported"] is not None:
                raise ValueError("Проверьте резерв, валюту и статус")
            self.db.execute("""INSERT INTO reconciliation(id,amount,evidence_sha256)
                               VALUES(?,?,?)""", (call, str(amount), evidence_sha256))
