"""Small, spot-only adapter for the official pybit SDK (Bybit API V5).

Public data always comes from mainnet. Demo private requests use the distinct
Demo Trading account, never Testnet. No automatic retry is allowed on writes.
"""

import logging
import time
from decimal import Decimal

from .models import Candle, D, Fill, Instrument, Quote, ZERO, floor_step


class ExchangeError(RuntimeError):
    """Sanitised error: never include SDK exceptions or authenticated headers."""


class BybitClient:
    def __init__(self, mode="paper", api_key="", api_secret="", timeout=10):
        if mode not in {"paper", "demo", "live"}:
            raise ValueError("Неизвестный режим")
        if mode != "paper" and (not api_key or not api_secret):
            raise ValueError("Для demo/live нужны отдельные ключи окружения")
        from pybit.unified_trading import HTTP

        # pybit's own logger can include server messages and request headers.
        logging.getLogger("pybit._http_manager").disabled = True
        common = dict(testnet=False, timeout=timeout, max_retries=1,
                      force_retry=False, log_requests=False,
                      logging_level=logging.CRITICAL)
        self.mode = mode
        self.public = HTTP(**common)
        self.private = None
        if mode != "paper":
            self.private = HTTP(**common, demo=mode == "demo",
                                api_key=api_key, api_secret=api_secret)

    def _call(self, method, *, private=False, write=False, **params):
        session = self.private if private else self.public
        if session is None:
            raise ExchangeError("Приватные запросы в paper запрещены")
        attempts = 1 if write else 3
        for attempt in range(attempts):
            try:
                response = getattr(session, method)(**params)
                if response.get("retCode") != 0:
                    raise ExchangeError("Bybit отклонил запрос")
                return response
            except Exception:
                if attempt + 1 == attempts:
                    raise ExchangeError(
                        f"Запрос {method} не подтверждён; детали SDK скрыты"
                    ) from None
                time.sleep(min(2 ** attempt, 4))

    def server_time(self):
        response = self._call("get_server_time")
        if response.get("time") is not None:
            return int(response["time"])
        return int(response["result"]["timeSecond"]) * 1000

    def get_instrument(self):
        row = self._call("get_instruments_info", category="spot", symbol="BTCUSDT")["result"]["list"][0]
        if row["symbol"] != "BTCUSDT" or row.get("status") != "Trading":
            raise ExchangeError("BTCUSDT недоступен для спотовой торговли")
        lot = row["lotSizeFilter"]
        instrument = Instrument(
            min_notional=D(lot["minOrderAmt"]),
            qty_step=D(lot["basePrecision"]),
            price_step=D(row["priceFilter"]["tickSize"]),
            # minOrderQty is deprecated by Bybit; minOrderAmt is authoritative.
            min_qty=ZERO,
            max_qty=D(lot["maxMarketOrderQty"]),
            quote_step=D(lot["quotePrecision"]),
        )
        if min(instrument.min_notional, instrument.qty_step,
               instrument.price_step, instrument.max_qty) <= ZERO:
            raise ExchangeError("Некорректные ограничения инструмента")
        self._quote_step = D(lot["quotePrecision"])
        if self._quote_step <= ZERO:
            raise ExchangeError("Некорректная точность USDT")
        return instrument

    def get_quote(self):
        response = self._call("get_orderbook", category="spot", symbol="BTCUSDT", limit=1)
        result = response["result"]
        quote = Quote(D(result["b"][0][0]), D(result["a"][0][0]), int(result["ts"]))
        quote.spread_bps
        return quote

    def get_candles(self, limit=200, start=None, end=None):
        if not 1 <= limit <= 1000:
            raise ValueError("Лимит свечей должен быть от 1 до 1000")
        params = dict(category="spot", symbol="BTCUSDT", interval="60", limit=limit)
        if start is not None:
            params["start"] = int(start)
        if end is not None:
            params["end"] = int(end)
        rows = self._call("get_kline", **params)["result"]["list"]
        candles = [Candle(int(r[0]), *(D(v) for v in r[1:6])) for r in rows]
        return sorted(candles, key=lambda candle: candle.timestamp)

    def balances(self):
        response = self._call("get_wallet_balance", private=True,
                              accountType="UNIFIED", coin="BTC,USDT")
        balances = {"BTC": ZERO, "USDT": ZERO}
        for account in response["result"]["list"]:
            for coin in account.get("coin", []):
                name = coin["coin"]
                if name not in balances:
                    continue
                if D(coin.get("borrowAmount") or 0) or D(coin.get("spotBorrow") or 0):
                    raise ExchangeError("На счёте есть заёмные средства; торговля приостановлена")
                # Conservative cash-only availability; never spend collateral or bonuses.
                reserved = sum((D(coin.get(key) or 0) for key in (
                    "locked", "totalPositionIM", "totalOrderIM", "bonus")), ZERO)
                balances[name] = max(ZERO, D(coin["walletBalance"]) - reserved)
        return balances

    def fee_rate(self):
        rows = self._call("get_fee_rates", private=True,
                          category="spot", symbol="BTCUSDT")["result"]["list"]
        rate = D(rows[0]["takerFeeRate"])
        if not ZERO <= rate < Decimal("0.1"):
            raise ExchangeError("Некорректная ставка комиссии")
        return rate

    def _pages(self, method, **params):
        cursor = ""
        seen = set()
        for _ in range(100):
            query = dict(params)
            if cursor:
                query["cursor"] = cursor
            result = self._call(method, private=True, **query)["result"]
            yield from result.get("list", [])
            cursor = result.get("nextPageCursor", "")
            if not cursor:
                return
            if cursor in seen:
                raise ExchangeError("Bybit повторил курсор пагинации")
            seen.add(cursor)
        raise ExchangeError("Превышен лимит страниц Bybit")

    def open_orders(self):
        return list(self._pages("get_open_orders", category="spot",
                                symbol="BTCUSDT", openOnly=0, limit=50))

    def find_order(self, order_link_id):
        params = dict(category="spot", symbol="BTCUSDT", orderLinkId=order_link_id)
        for method in ("get_open_orders", "get_order_history"):
            rows = list(self._pages(method, **params))
            matched = [row for row in rows if row.get("orderLinkId") == order_link_id]
            if matched:
                return matched[0]
        return None

    def fills(self, order_link_id):
        rows = self._pages("get_executions", category="spot", symbol="BTCUSDT",
                           orderLinkId=order_link_id, limit=100)
        fills = []
        for row in rows:
            if row.get("orderLinkId") != order_link_id:
                raise ExchangeError("Исполнение относится к другой заявке")
            fee = D(row["execFee"])
            currency = row.get("feeCurrency", "")
            if fee and currency not in {"BTC", "USDT"}:
                raise ExchangeError("Неизвестная валюта комиссии; требуется ручная сверка")
            if row.get("extraFees") not in (None, "", "{}", "[]"):
                raise ExchangeError("Дополнительные комиссии требуют ручной сверки")
            fills.append(Fill(row["execId"], order_link_id, row["side"],
                              D(row["execQty"]), D(row["execPrice"]), fee,
                              currency or "USDT", int(row["execTime"])))
        return sorted(fills, key=lambda fill: (fill.timestamp, fill.exec_id))

    def place_market(self, side, qty, order_link_id, slippage_bps):
        if side not in {"Buy", "Sell"} or qty <= ZERO:
            raise ValueError("Некорректная сторона или количество")
        percent = D(slippage_bps) / 100
        if not Decimal("0.01") <= percent <= 10 or percent != percent.quantize(Decimal("0.01")):
            raise ValueError("Проскальзывание Bybit: 1–1000 bps с шагом 1 bps")
        instrument = self.get_instrument()
        step = self._quote_step if side == "Buy" else instrument.qty_step
        qty = floor_step(D(qty), step)
        if qty <= ZERO:
            raise ValueError("Количество после округления равно нулю")
        return self._call(
            "place_order", private=True, write=True, category="spot", symbol="BTCUSDT",
            side=side, orderType="Market", qty=format(qty, "f"), isLeverage=0,
            marketUnit="quoteCoin" if side == "Buy" else "baseCoin",
            orderLinkId=order_link_id, slippageToleranceType="Percent",
            slippageTolerance=format(percent, "f"),
        )["result"]
