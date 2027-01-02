"""Small, spot-only adapter for the official pybit SDK (Bybit API V5).

Public data always comes from mainnet. Demo private requests use the distinct
Demo Trading account, never Testnet. No automatic retry is allowed on writes.
"""

import logging
import time
from decimal import Decimal

from .models import EXEC_VALUE_TOLERANCE, Candle, D, Fill, Instrument, Quote, ZERO, floor_step
from .storage import TERMINAL_STATUSES


class ExchangeError(RuntimeError):
    """Sanitised error: never include SDK exceptions or authenticated headers."""


# Internal factory capability, never supplied by CLI or a strategy.
_PRIVATE_FACTORY = object()


class BybitClient:
    def __init__(self, mode="paper", api_key="", api_secret="", timeout=10, *, live_confirmed=False, _factory=None):
        if mode not in {"paper", "demo", "live"}:
            raise ValueError("Неизвестный режим")
        if mode != "paper" and (not api_key or not api_secret):
            raise ValueError("Для demo/live нужны отдельные ключи окружения")
        if mode == "live" and live_confirmed is not True:
            raise PermissionError("Live-сессия не создаётся без явного подтверждения")
        if mode != "paper" and _factory is not _PRIVATE_FACTORY:
            raise PermissionError("Приватный клиент создаётся только через create_private_executor")
        from pybit.unified_trading import HTTP

        # pybit's own logger can include server messages and request headers.
        logging.getLogger("pybit._http_manager").disabled = True
        common = dict(testnet=False, timeout=timeout, max_retries=1,
                      force_retry=False, log_requests=False,
                      logging_level=logging.CRITICAL)
        self.mode = mode
        self._instrument = None
        self.wallet_usdt = None
        self.public = HTTP(**common)
        self.private = None
        if mode != "paper":
            self.private = HTTP(**common, demo=mode == "demo",
                                api_key=api_key, api_secret=api_secret)

    def _call(self, method, *, private=False, write=False, before_post=None, **params):
        session = self.private if private else self.public
        if session is None:
            raise ExchangeError("Приватные запросы в paper запрещены")
        if self.mode == "demo" and hasattr(self, "demo_metrics"):
            return self.demo_metrics.request(method, getattr(session, method), params,
                                             write=write, before_post=before_post)
        attempts = 1 if write else 3
        for attempt in range(attempts):
            request = getattr(session, method)
            if before_post is not None:
                before_post()
            try:
                response = request(**params)
                if response.get("retCode") != 0:
                    raise ExchangeError("Bybit отклонил запрос")
                return response
            except Exception:
                if attempt + 1 == attempts:
                    raise ExchangeError(
                        f"Запрос {method} не подтверждён; детали SDK скрыты"
                    ) from None
                time.sleep(min(2 ** attempt, 4))

    def demo_uid(self):
        if self.mode != "demo":
            raise ExchangeError("Требуется Bybit Demo")
        response = self._call("get_api_key_information", private=True)
        result = response.get("result")
        uid = result.get("userID") if isinstance(result, dict) else None
        if type(uid) is not int or uid <= 0:
            raise ExchangeError("Bybit не подтвердил UID Demo")
        return uid

    def server_time(self):
        response = self._call("get_server_time")
        if response.get("time") is not None:
            return int(response["time"])
        return int(response["result"]["timeSecond"]) * 1000

    @property
    def symbol(self):
        if getattr(self, "_demo_symbol", None):
            if self.mode != "demo":
                raise PermissionError("Выбор пары доступен только в Demo")
            return self._demo_symbol
        if hasattr(self, "_inspection_pair") and self.mode == "paper":
            return self._inspection_pair
        return "BTCUSDT"

    def get_instrument_for_demo(self, symbol):
        from .multi_context import PAIR
        if self.mode != "paper" or not PAIR.fullmatch(symbol):
            raise ValueError("Только публичная проверка spot")
        self._inspection_pair = symbol
        return self.get_instrument()

    def get_instrument(self):
        rows = self._call("get_instruments_info", category="spot", symbol=self.symbol)["result"]["list"]
        if not isinstance(rows, list) or len(rows) != 1:
            raise ExchangeError(f"Bybit не вернул однозначные ограничения {self.symbol}")
        row = rows[0]
        if row.get("symbol") != self.symbol or row.get("status") != "Trading":
            raise ExchangeError(f"{self.symbol} недоступен для спотовой торговли")
        if (getattr(self, "_demo_symbol", None) or hasattr(self, "_inspection_pair")) and (
                row.get("baseCoin") != self.symbol[:-4] or row.get("quoteCoin") != "USDT"):
            raise ExchangeError("Несовпадение базовой или котируемой валюты")
        lot = row["lotSizeFilter"]
        multi = getattr(self, "_demo_symbol", None) or hasattr(self, "_inspection_pair")
        instrument = Instrument(
            min_notional=D(lot["minOrderAmt"]),
            qty_step=D(lot["basePrecision"]),
            price_step=D(row["priceFilter"]["tickSize"]),
            # minOrderQty is deprecated by Bybit; minOrderAmt is authoritative.
            min_qty=D(lot.get("minOrderQty") or 0) if multi else ZERO,
            max_qty=D(lot["maxMarketOrderQty"]),
            quote_step=D(lot["quotePrecision"]),
        )
        if min(instrument.min_notional, instrument.qty_step,
               instrument.price_step, instrument.max_qty) <= ZERO:
            raise ExchangeError("Некорректные ограничения инструмента")
        if multi and not ZERO <= instrument.min_qty <= instrument.max_qty:
            raise ExchangeError("Некорректный диапазон количества")
        self._quote_step = D(lot["quotePrecision"])
        if self._quote_step <= ZERO:
            raise ExchangeError("Некорректная точность USDT")
        self._instrument = instrument
        return instrument

    def get_quote(self):
        response = self._call("get_orderbook", category="spot", symbol=self.symbol, limit=1)
        result = response["result"]
        valid_symbols = (self.symbol,) if getattr(self, "_demo_symbol", None) else (None, self.symbol)
        if not isinstance(result, dict) or result.get("s") not in valid_symbols:
            raise ExchangeError("Bybit вернул стакан другой пары; требуется сверка")
        if not result.get("b") or not result.get("a"):
            raise ExchangeError("Bybit вернул пустой стакан; требуется сверка")
        try:
            quote = Quote(D(result["b"][0][0]), D(result["a"][0][0]), int(result["ts"]))
        except Exception:
            raise ExchangeError("Некорректный ответ стакана Bybit") from None
        quote.spread_bps
        return quote

    def get_candles(self, limit=200, start=None, end=None):
        if not 1 <= limit <= 1000:
            raise ValueError("Лимит свечей должен быть от 1 до 1000")
        params = dict(category="spot", symbol=self.symbol, interval=str(getattr(self, "minutes", 60)), limit=limit)
        if start is not None:
            params["start"] = int(start)
        if end is not None:
            params["end"] = int(end)
        result = self._call("get_kline", **params)["result"]
        if not isinstance(result, dict) or not isinstance(result.get("list"), list):
            raise ExchangeError("Bybit не вернул список свечей; требуется сверка")
        if getattr(self, "_demo_symbol", None) and result.get("symbol") != self.symbol:
            raise ExchangeError("Чужая пара в истории свечей")
        rows = result["list"]
        try:
            candles = [Candle(int(r[0]), *(D(v) for v in r[1:6])) for r in rows]
        except Exception:
            raise ExchangeError("Некорректная свеча в ответе Bybit") from None
        return sorted(candles, key=lambda candle: candle.timestamp)

    @property
    def wallet_coins(self):
        if hasattr(self, "demo_coins") and self.mode == "demo":
            return self.demo_coins
        return ("BTC", "USDT")

    def balances(self):
        self.wallet_btc = None
        self.wallet_usdt = None
        response = self._call("get_wallet_balance", private=True,
                              accountType="UNIFIED", coin=",".join(self.wallet_coins))
        balances = dict.fromkeys(self.wallet_coins, ZERO)
        result = response.get("result")
        accounts = result.get("list") if isinstance(result, dict) else None
        if (not isinstance(accounts, list) or len(accounts) != 1 or not isinstance(accounts[0], dict)
                or accounts[0].get("accountType", "UNIFIED") != "UNIFIED"
                or not isinstance(accounts[0].get("coin"), list)):
            raise ExchangeError("Неоднозначный ответ кошелька; требуется сверка")
        seen = set()
        for coin in accounts[0]["coin"]:
            name = coin.get("coin") if isinstance(coin, dict) else None
            if name not in balances or name in seen:
                raise ExchangeError("Неоднозначная валюта кошелька; требуется сверка")
            seen.add(name)
            fields = ("walletBalance", "locked", "borrowAmount", "spotBorrow",
                      "accruedInterest", "totalOrderIM", "totalPositionIM", "bonus")
            # Demo returns requested zero-asset coins as an all-empty row. A
            # partial row cannot establish either spendable cash or liabilities.
            empty = (all(coin.get(key) == "" for key in fields if key != "spotBorrow")
                     and coin.get("spotBorrow") in ("", "0")
                     and coin.get("equity") == "" and coin.get("usdValue") == "")
            if empty:
                continue
            try:
                def amount(key):
                    value = coin.get(key)
                    if value is None or value == "":
                        raise ExchangeError(f"balances: поле={key}; монета={name}; категория=missing")
                    try:
                        number = D(value)
                    except (ValueError, ArithmeticError, TypeError):
                        raise ExchangeError(f"balances: поле={key}; монета={name}; категория=invalid") from None
                    if not number.is_finite() or number < ZERO:
                        raise ExchangeError(f"balances: поле={key}; монета={name}; категория=nonfinite_or_negative")
                    return number

                if amount("borrowAmount") or amount("spotBorrow") or amount("accruedInterest"):
                    raise ExchangeError("На счёте есть заёмные средства; торговля приостановлена")
                wallet = amount("walletBalance")
                reserved = [amount(key) for key in ("locked", "totalPositionIM", "totalOrderIM", "bonus")]
            except ExchangeError:
                raise
            available = wallet - sum(reserved, ZERO)
            if min(available, *reserved) < ZERO:
                raise ExchangeError("Отрицательный остаток или резерв кошелька; требуется сверка")
            balances[name] = available
            if name == "BTC":
                self.wallet_btc = wallet
            if name == "USDT":
                self.wallet_usdt = wallet
        if not seen:
            raise ExchangeError("Нет данных кошелька; требуется сверка")
        if getattr(self, "_demo_symbol", None) and seen != set(self.wallet_coins):
            raise ExchangeError("Отсутствуют строки валют профиля Demo")
        return balances

    def fee_rate(self):
        rows = self._call("get_fee_rates", private=True,
                          category="spot", symbol=self.symbol)["result"]["list"]
        if getattr(self, "_demo_symbol", None) and (len(rows) != 1 or rows[0].get("symbol") != self.symbol):
            raise ExchangeError("Не подтверждена комиссия Demo")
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
            result = self._call(method, private=True, **query).get("result")
            if not isinstance(result, dict) or not isinstance(result.get("list"), list):
                raise ExchangeError("Bybit не вернул список данных; требуется сверка")
            yield from result["list"]
            cursor = result.get("nextPageCursor", "")
            if cursor in (None, ""):
                return
            if not isinstance(cursor, str):
                raise ExchangeError("Некорректный курсор пагинации Bybit")
            if cursor in seen:
                raise ExchangeError("Bybit повторил курсор пагинации")
            seen.add(cursor)
        raise ExchangeError("Превышен лимит страниц Bybit")

    def open_orders(self):
        return list(self._pages("get_open_orders", category="spot",
                                symbol=self.symbol, openOnly=0, limit=50))

    @staticmethod
    def _checked_order(row, order_link_id, symbol="BTCUSDT"):
        if not isinstance(row, dict):
            raise ExchangeError("Некорректная запись заявки Bybit")
        required = ("orderLinkId", "orderId", "symbol", "side", "orderStatus",
                    "qty", "cumExecQty", "cumExecValue", "marketUnit")
        if any(name not in row or row[name] in (None, "") for name in required):
            raise ExchangeError("Неполные данные заявки Bybit; требуется сверка")
        if row["orderLinkId"] != order_link_id or row["symbol"] != symbol:
            raise ExchangeError("Идентичность заявки Bybit не совпадает; требуется сверка")
        if not isinstance(row["orderId"], str) or not row["orderId"].strip() or row["orderId"].strip() != row["orderId"]:
            raise ExchangeError("Некорректный orderId заявки Bybit")
        if row["side"] not in ("Buy", "Sell"):
            raise ExchangeError("Неизвестная сторона заявки Bybit")
        expected_unit = "quoteCoin" if row["side"] == "Buy" else "baseCoin"
        if row["marketUnit"] != expected_unit:
            raise ExchangeError("Единица заявки Bybit не совпадает со стороной")
        status = row["orderStatus"]
        if not isinstance(status, str) or status not in TERMINAL_STATUSES | {"New", "PartiallyFilled", "Untriggered"}:
            raise ExchangeError("Неизвестный статус заявки Bybit; требуется сверка")
        try:
            qty, cumulative = D(row["qty"]), D(row["cumExecQty"])
            value = D(row["cumExecValue"])
        except Exception:
            raise ExchangeError("Некорректное количество в заявке Bybit") from None
        if not qty.is_finite() or qty <= ZERO or not cumulative.is_finite() or cumulative < ZERO:
            raise ExchangeError("Некорректное количество в заявке Bybit")
        if value < ZERO or (value == ZERO) != (cumulative == ZERO):
            raise ExchangeError("Противоречивые cumExecValue и cumExecQty заявки")
        if (value if row["side"] == "Buy" else cumulative) > qty:
            raise ExchangeError("Исполненный объём превышает заявку")
        if status in {"New", "Untriggered", "Rejected", "Deactivated"} and cumulative != ZERO:
            raise ExchangeError("Противоречивый статус и cumExecQty заявки Bybit")
        if status in {"PartiallyFilled", "PartiallyFilledCanceled", "Filled"} and cumulative <= ZERO:
            raise ExchangeError("Статус исполнения без исполненного объёма")
        if row["side"] == "Sell" and status == "Filled" and cumulative != qty:
            raise ExchangeError("Неполный объём исполненной продажи")
        return row

    def find_order(self, order_link_id):
        if not isinstance(order_link_id, str) or not order_link_id:
            raise ExchangeError("Некорректный orderLinkId")
        params = dict(category="spot", symbol=self.symbol, orderLinkId=order_link_id)
        matches = []
        for method in ("get_open_orders", "get_order_history"):
            rows = list(self._pages(method, **params))
            for row in rows:
                matches.append(self._checked_order(row, order_link_id, self.symbol))
        if not matches:
            return None
        first = matches[0]
        for other in matches[1:]:
            if (other["orderId"] != first["orderId"] or other["side"] != first["side"]
                    or other["symbol"] != first["symbol"]
                    or other["marketUnit"] != first["marketUnit"]
                    or D(other["qty"]) != D(first["qty"])):
                raise ExchangeError("Противоречивые записи заявки Bybit; требуется сверка")
        if len(matches) > 1 and any(
                (row["orderStatus"], D(row["cumExecQty"]), D(row["cumExecValue"])) !=
                (first["orderStatus"], D(first["cumExecQty"]), D(first["cumExecValue"]))
                for row in matches[1:]):
            raise ExchangeError("Противоречивый статус заявки Bybit; требуется сверка")
        return first

    def fills(self, order_link_id):
        if not isinstance(order_link_id, str) or not order_link_id:
            raise ExchangeError("Некорректный orderLinkId")
        rows = self._pages("get_executions", category="spot", symbol=self.symbol,
                           orderLinkId=order_link_id, limit=100)
        fills = []
        for row in rows:
            if not isinstance(row, dict):
                raise ExchangeError("Некорректная запись исполнения Bybit")
            if row.get("orderLinkId") != order_link_id:
                raise ExchangeError("Исполнение относится к другой заявке")
            fee_raw = row.get("execFee")
            if fee_raw in (None, ""):
                raise ExchangeError("Не указана комиссия исполнения; требуется сверка")
            try:
                fee = D(fee_raw)
            except Exception:
                raise ExchangeError("Нечисловая комиссия требует ручной сверки") from None
            if not fee.is_finite() or fee < ZERO:
                raise ExchangeError("Отрицательная или нечисловая комиссия требует ручной сверки")
            currency = row.get("feeCurrency", "")
            if fee > ZERO and currency not in {self.symbol[:-4], "USDT"}:
                raise ExchangeError("Неизвестная валюта комиссии; требуется ручная сверка")
            if fee == ZERO and currency not in ("", self.symbol[:-4], "USDT"):
                raise ExchangeError("Неизвестная валюта комиссии; требуется ручная сверка")
            if row.get("extraFees") not in (None, "", "{}", "[]"):
                raise ExchangeError("Дополнительные комиссии требуют ручной сверки")
            if row.get("symbol") != self.symbol:
                raise ExchangeError(f"Пара исполнения не совпадает с {self.symbol}")
            for name in ("execId", "orderId"):
                identity = row.get(name)
                if not isinstance(identity, str) or not identity.strip() or identity != identity.strip():
                    raise ExchangeError("Некорректный идентификатор исполнения или заявки")
            for name in ("side", "execQty", "execPrice", "execTime"):
                if row.get(name) in (None, ""):
                    raise ExchangeError("Неполные данные исполнения Bybit; требуется сверка")
            if row["side"] not in ("Buy", "Sell"):
                raise ExchangeError("Неизвестная сторона исполнения Bybit")
            try:
                qty, price = D(row["execQty"]), D(row["execPrice"])
            except Exception:
                raise ExchangeError("Некорректное количество или цена исполнения Bybit") from None
            if not qty.is_finite() or qty <= ZERO or not price.is_finite() or price <= ZERO:
                raise ExchangeError("Некорректное количество или цена исполнения Bybit")
            try:
                timestamp = int(row["execTime"])
            except (TypeError, ValueError):
                raise ExchangeError("Некорректное время исполнения Bybit") from None
            if not 0 <= timestamp < 253402300800000:
                raise ExchangeError("Некорректное время исполнения Bybit")
            if row.get("execValue") in (None, ""):
                raise ExchangeError("Не указана стоимость исполнения execValue; требуется сверка")
            try:
                exec_value = D(row["execValue"])
            except Exception:
                raise ExchangeError("Некорректная стоимость исполнения execValue") from None
            if exec_value <= ZERO or abs(exec_value - qty * price) > EXEC_VALUE_TOLERANCE:
                raise ExchangeError("execValue не совпадает с qty*price; требуется сверка")
            if fee >= (qty if currency == self.symbol[:-4] else exec_value):
                raise ExchangeError("Комиссия не может поглощать всё исполнение")
            fills.append(Fill(str(row["execId"]), order_link_id, row["side"],
                              qty, price, fee, currency or "USDT", timestamp,
                              exec_value=exec_value, order_id=row["orderId"], symbol=row["symbol"]))
        return sorted(fills, key=lambda fill: (fill.timestamp, fill.exec_id))

    def place_market(self, side, qty, order_link_id, slippage_bps, instrument=None, *, before_post=None,
                     _factory=None):
        if _factory is not _PRIVATE_FACTORY or not callable(before_post):
            raise PermissionError("Приватная отправка разрешена только через проверенный Executor")
        if side not in {"Buy", "Sell"} or qty <= ZERO:
            raise ValueError("Некорректная сторона или количество")
        percent = D(slippage_bps) / 100
        if not Decimal("0.01") <= percent <= 10 or percent != percent.quantize(Decimal("0.01")):
            raise ValueError("Проскальзывание Bybit: 1–1000 bps с шагом 1 bps")
        instrument = instrument or self._instrument
        if instrument is None:
            raise ExchangeError("Нет подтверждённых ограничений инструмента перед отправкой")
        step = instrument.quote_step if side == "Buy" else instrument.qty_step
        if floor_step(D(qty), step) != qty:
            raise ValueError("Размер заявки не соответствует шагу инструмента")
        if side == "Sell" and not instrument.min_qty <= qty <= instrument.max_qty:
            raise ValueError("Количество вне допустимых границ Bybit")
        if side == "Buy" and qty < instrument.min_notional:
            raise ValueError("Стоимость заявки меньше минимума Bybit")
        return self._call(
            "place_order", private=True, write=True, before_post=before_post,
            category="spot", symbol=self.symbol,
            side=side, orderType="Market", qty=format(qty, "f"), isLeverage=0,
            marketUnit="quoteCoin" if side == "Buy" else "baseCoin",
            orderLinkId=order_link_id, slippageToleranceType="Percent",
            slippageTolerance=format(percent, "f"),
        )["result"]
