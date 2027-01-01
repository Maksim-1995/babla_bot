"""Read-only replay of *stopped* Demo archives. Print aggregates only."""
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from . import hybrid, multi_context
from .arena import digest, encode
from .arena_ai import messages, system_prompt
from .models import D, ZERO


def snapshots(directory):
    root = Path(directory).resolve()
    db = root / "demo.sqlite3"
    wal = root / "demo.sqlite3-wal"
    if wal.exists() and wal.stat().st_size:
        raise ValueError("Для replay нужна закрытая копия с пустым WAL")
    profile = (root / "profile.json").read_text()
    params = json.loads(profile)
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as sql:
        for candle, raw, message_hash, profile_hash in sql.execute(
            "SELECT candle,context,messages_sha256,profile_sha256 FROM decisions WHERE requested=1 ORDER BY candle"
        ):
            batch = multi_context.Batch(raw)
            doc = json.loads(batch)
            if (digest(encode(messages(batch))) != message_hash or digest(profile) != profile_hash
                    or candle != doc["closed_ms"] or doc["minutes"] != params["multi"]["minutes"]
                    or [row["symbol"] for row in doc["markets"]] != params["multi"]["symbols"]
                    or any(len(m["ohlcv"]) != params["candles"] for m in doc["markets"])):
                raise ValueError("Несовпадение профиля, времени или хеша сообщений")
            yield batch, doc, params


def compare(directory):
    history = defaultdict(dict)
    counts = Counter()
    dimensions = []
    for batch, doc, params in snapshots(directory):
        if doc["positions"]:
            raise ValueError("Сравнение рассчитано на архив без позиций")
        counts["windows"] += 1
        counts["messages_bytes"] += len((system_prompt(batch) + batch).encode())
        counts["eligible"] += sum(row["eligible"] for row in doc["markets"])
        counts["empty"] += int(not any(r["eligible"] for r in doc["markets"]))
        counts.update("spread:" + m["symbol"] for m in doc["markets"]
                      if D(m["spread_bps"]) > D(params["multi"]["spread"]))
        step = doc["minutes"] * 60000
        end = doc["closed_ms"]
        rows = []
        for market in doc["markets"]:
            series = history[market["symbol"]]
            bars = market["ohlcv"]
            for i, bar in enumerate(bars):
                ts = end - step * (len(bars) - i)
                values = list(map(D, bar))
                if series.setdefault(ts, values) != values:
                    raise ValueError("Пересечение окон содержит разные свечи")
            times = range(end - step * hybrid.MIN_BARS, end, step)
            if not all(t in series for t in times):
                continue
            # The stored eligibility is authoritative. Historical lot steps were not recorded.
            amount = (D(params["risk"]["max_position_usdt"]) if market["eligible"] else ZERO)
            rows.append(hybrid.screen(dict(market, ohlcv=[series[t] for t in times]), amount,
                                      None if amount else "excluded", D(doc["fee_rate"]),
                                      D(doc["slippage_bps"])))
        if len(rows) != len(doc["markets"]):
            counts["warmup"] += 1
            continue
        # Fixed width probe independent of whether the strategy would call.
        probe = [row for row in rows if row["eligible"]][:3]
        if len(probe) == 3:
            sample = multi_context.HybridBatch(encode(hybrid.compact(doc, probe)))
            dimensions.append([len((system_prompt(ctx) + ctx).encode()) for ctx in (batch, sample)])
        counts.update("filter:" + str(row["reason"]) for row in rows)
        selected = hybrid.shortlist(rows, None)
        counts["ready"] += 1
        counts["candidates"] += len(selected)
        if selected:
            counts["calls"] += 1
            multi_context.HybridBatch(encode(hybrid.compact(doc, selected)))
    return dict(counts=counts, probe_bytes=dimensions)


if __name__ == "__main__":
    for directory in sys.argv[1:]:
        print(json.dumps(compare(directory)))
