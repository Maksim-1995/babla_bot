# Мультивалютный Demo-режим babla_bot: отчёт о реализации

## Проверка 01.01.2027

**Причина `InvalidOperation`:** Bybit Demo возвращает для запрошенных валют без
активов строку монеты с `walletBalance=""`, `locked=""`, `borrowAmount=""`,
`accruedInterest=""`, `totalOrderIM=""`, `totalPositionIM=""`, `bonus=""`,
`equity=""`, `usdValue=""` и `spotBorrow="0"`. Первое падение было на
`Decimal(coin["walletBalance"])`. Случай воспроизведён для обоих UID.
Теперь только полностью пустая строка без актива считается нулевой; неполные,
нечисловые, отрицательные, `NaN` и бесконечные суммы блокируются с указанием
операции, поля, монеты и категории. `availableToWithdraw` и
`availableToBorrow` в расчёте не участвуют: официальная документация помечает
их устаревшими для UNIFIED. См. [Bybit Wallet Balance](https://bybit-exchange.github.io/docs/v5/account/wallet-balance).

Полный изолированный `pytest -q` прошёл, включая регрессию пустой Demo строки
и проверки частично пустых, `null`, некорректных и неконечных значений.
`git diff --check` чист. Оба приватных `--inspect-demo` завершились с кодом 0:
все 10 пар доступны, комиссия taker `0.001`, минимальная стоимость ордера
`5 USDT`, фильтры и спред прошли проверку. Demo UID соответствуют своим
файлам и различаются; свободный спотовый USDT покрывает выделенные `10 USDT`
каждого агента. Открытых заявок проверка не обнаружила. Сверка была только
на чтение, рабочие БД и `wallet_baseline` не менялись.
Публичный `--inspect-market` отдельно прошёл 10/10 пар у каждого агента.
Read-only проверка локального журнала расходов на 01.01.2027 UTC показала
0 вызовов сегодня и 0 неразрешённых расходов для обоих ключей; настроенный
дневной предел составляет 40 запросов на ключ. Фактический тариф и месячный
лимит нового real-профиля не подтверждены из текущих stub-конфигураций.

**Двухчасовой запуск пока заблокирован конфигурацией.** Оба файла сейчас
содержат `ARENA_PROVIDER_MODE=stub`, без `MULTI_PROMPT=spot-v2-multi`,
подтверждения платных вызовов и обязательных тарифов/курса для real.
У GPT дополнительно `MULTI_MAX_CREDITS=0`, тогда как новый профиль требует
положительный лимит. При прямой проверке нового профиля оба агента получают
`Требуется новый профиль spot-v2-multi`. `--inspect-demo` проверяет защитный
режим и потому этот блокер не выявляет. Значения расходов, тарифов и
подтверждения не назначались автоматически. Для завершения подготовки
оператору нужно заполнить эти параметры и повторить офлайн проверку профиля;
после этого использовать команды ниже. Состояние конфигураций описано в
[configuration.md](configuration.md).

```bash
./.venv/bin/python -m babla_bot multi-demo --experiment demo-multi-ds-20261231 --env-file .env.multi.ds --inspect-market
./.venv/bin/python -m babla_bot multi-demo --experiment demo-multi-gpt-20261231 --env-file .env.multi.gpt --inspect-market
./.venv/bin/python -m babla_bot multi-demo --experiment demo-multi-ds-20261231 --env-file .env.multi.ds --inspect-demo
./.venv/bin/python -m babla_bot multi-demo --experiment demo-multi-gpt-20261231 --env-file .env.multi.gpt --inspect-demo
./.venv/bin/python -m babla_bot multi-demo --experiment demo-multi-ds-20261231 --env-file .env.multi.ds --seconds 7200 --confirm-demo
./.venv/bin/python -m babla_bot multi-demo --experiment demo-multi-gpt-20261231 --env-file .env.multi.gpt --seconds 7200 --confirm-demo
```

## Проверка параллельного запуска 31.12.2026

**Причина скрытого `RuntimeError`:** в коде единственное место создания этого
исключения — `ProcessLock.__enter__`, где `flock(LOCK_NB)` получает занятую
блокировку. Теперь CLI сообщает `LOCK_BUSY`, этап, агент/провайдер/модель и
область блокировки без путей и секретов. Если область — `Demo UID`, оба процесса
используют один Demo-кошелёк: нужен отдельный UID, защиту не отключать.
Если область — профиль, проверить разные `--experiment`. Разные UID локальных
ключей не подтверждены: файлы `.env.multi.ds` и `.env.multi.gpt` пока отсутствуют.
Регрессионный тест запускает два отдельных процесса с подменённой блокировкой:
общий UID отклоняется, разные UID работают. Это подтверждает локальную причину
`RuntimeError`, но конкретная область исходного сбоя без прежнего диагностического
лога остаётся неизвестной.

**Daily limit:** read-only проверка общего журнала `~/.local/state/babla_bot/arena.sqlite3`
показала сегодня по одному подтверждённому резерву DeepSeek в `demo-ds-001` и
`demo-ds-002`; у обоих дневной лимит 2, общий ключ имеет одинаковый fingerprint.
Поэтому следующий вызов отклоняется независимо от нового `experiment_id`.
GPT имеет два подтверждённых вызова в `demo-gpt-001`, лимит тоже 2.
Резервы и журнал не менялись. В новой сессии лимит на ключ должен быть задан
явно и с учётом уже выполненных вызовов.

**Активный профиль:** 5 минут и 40 пакетных запросов/сутки совместимы с
форматом контекста (24 цикла за два часа); `--once` завершает сессию после
первого цикла, поэтому для 7200 секунд его убирать обязательно. Запрошенные
100 USDT, 3 позиции, 25 USDT на позицию и 30 ордеров/сутки несовместимы с
действующими защитами: капитал не более 10 USDT, ровно одна позиция,
`MULTI_ORDERS <= 12`. Без изменения утверждённых границ такой профиль не запускается.
Безопасный вариант: капитал 10, одна позиция до 9.50, до 12 ордеров,
5 минут, до 40 запросов. Промпт `spot-v2-multi` допускает HOLD, учитывает
комиссию, спред и волатильность; явных противоречий нет, менять его ради
числа сделок не требуется. При 10 USDT минимумы и риск могут исключать пары.

Файлы `.env.multi.ds`/`.env.multi.gpt` надо создать локально из
`.env.multi.example`, задать **разные** Demo UID и новые ID вида
`demo-multi-ds-20261231` / `demo-multi-gpt-20261231`. `.gitignore` исключает
`.env.*`, кроме примеров. Перед запуском проверить каждый список пар через
`--inspect-market`, затем Demo UID, баланс и открытые заявки через
`--inspect-demo`; без этих read-only проверок готовность рынка не подтверждена.
Команды непрерывной сессии после проверки и отдельного разрешения платных
вызовов/ордеров:

```bash
./.venv/bin/python -m babla_bot multi-demo --experiment demo-multi-ds-20261231 --env-file .env.multi.ds --seconds 7200 --confirm-demo
./.venv/bin/python -m babla_bot multi-demo --experiment demo-multi-gpt-20261231 --env-file .env.multi.gpt --seconds 7200 --confirm-demo
```

Расходы: до 24 запросов на агента при 5 минутах, всего до 48;
точная стоимость зависит от фактических токенов и тарифов провайдеров,
которые здесь не подтверждены. Остановка — Ctrl+C в обоих терминалах;
далее выполнить `--report` для каждого ID, `--compare` с первым ID и
сверить позиции/заявки перед новым запуском. Старые команды ниже с `--once`
описывают однократную проверку, не двухчасовую сессию.

Статус: завершён функциональный объём, все изолированные тесты пройдены
(`604 passed`), `git diff --check` чист. Коммитов не создавалось.

## 1. Цль

Ускорить практическое исследование поведения двух LLM-агентов
(DeepSeek Flash и GPT-6 Luna) в Bybit Demo Trading: мультивалютная спотовая
торговля вместо только BTCUSDT, решения чаще одного в час, один пакетный
запрос на цикл по всем инструментам. Где указано "реальный запуск",
требуется отдельное письменное согласие оператора (см. раздел ограничений).

## 2. Реализованные изменения

Все изменения локальные, существующий проект не переписан, новых фреймворков не
подключалось, Live Trading и spot-v1 не затронуты.

### Новые файлы
- `babla_bot/multi_context.py` — закрытый контракт пакетного запроса и
  валидации ответа: `VERSION = "spot-v2-multi"`, schema контекста
  (`FIELDS`, `MARKET`), строгая валидация решения `decision()`.
- `babla_bot/multi_demo.py` — конфигурация эксперимента `Experiment`, пакетный
  агент `MultiAgent(llm_demo.DemoAgent)`, сбор рынка `prepare_batch()`,
  защитный контроль `protect_assets()`, ciclo `batch_cycle()`, отчёт
  `result()` / `report()` со сравнением двух агентов.
- `babla_bot/multi_ledger.py` — `MultiStorage` (учёт каждой валюты, баланс
  по инструментам, комиссии в базовой и котируемой валюте, остаточная пыль,
  восстановление) и `MultiExecutor` (выбор инструмента, сверка всего кошелька
  Demo, защита от чужого кошелька).
- `babla_bot/prompts/spot-v2-multi.txt` — новый торговый промпт (см. раздел 4).
- `tests/test_multi_demo.py` — 37 регрессионных тестов мульти demo.
- `.env.multi.example` — пример файла настроек multi-demo.
- `docs/multi_asset_demo_report.md` — этот отчёт.

### Изменения в существующих файлах (Agent Harness)
- `babla_bot/cli.py` — подкомоманда `multi-demo` (`--env-file .env.multi`,
  `--report`, `--compare`, `--protect-only`, `--inspect-market`,
  `--inspect-demo`); маршрут `llm_demo.run` ветвится на `multi_demo` при
  `command == "multi-demo"`.
- `babla_bot/llm_demo.py` — `run()`: для `multi-demo` максимальное время
  сессии 86400 с (вместо 3600), файлы `MULTI_*` допускаются только в
  `multi-demo`, агент создаётся через `multi_demo.MultiAgent`.
- `babla_bot/exchange.py`, `execution.py`, `storage.py`, `arena.py`,
  `arena_ai.py`, `prompts.py` — уточнения защиты (per-instrument filtry,
  порядок маркета по символу, межвалютная сверка, соответствие версий профиля)
  без изменения spot-v1 и без nuovi публичных обязательств.

## 3. Новый торговый промпт: spot-v2-multi

Файл `babla_bot/prompts/spot-v2-multi.txt`. `spot-v1.txt` не изменён.

Текст промпта:

```
Compare the listed Bybit USDT spot markets, long only, one active position.
Use closed OHLCV rows (oldest first), trend, volatility, volume and current
bid/ask. Consider spread, round-trip fees, slippage, minimums and downside.
Choose at most one eligible BUY or SELL the active position. Prefer HOLD
when evidence is weak or costs outweigh opportunity. Trading is optional.
Never specify size or change risk. Return exactly one JSON object with only
action and symbol. BUY or SELL requires an exact listed symbol string.
HOLD requires null. Example: {"action":"HOLD","symbol":null}
```

Контракт (`multi_context.decision`):
- ровно поля `{"action", "symbol"}` и ничего больше;
- `action` in {`BUY`, `SELL`, `HOLD`}, символ — строка из списка инструментов;
- `HOLD` требует `symbol: null`;
- `SELL` допускается только по активной позиции агента (защита от чужой позиции);
- один цикл -> не более одного нового сигнала (один вызов `ask()` на `batch_cycle`);
- JSON валидируется доdispatch; некорректный ответ -> отказ, сделки нет, доступ
  к API биржи, секретам, размеру заявки и настройкам риска модели не передаётся.

## 4. Конфигурация торговых инструментов (раздел 1 спеки)

- До 10 уникальных спотовых пар с котировкой USDT, только в Demo (`mode="demo"`).
- Предварительный список кандидатов (не подтверждённый рейтинг ликвидности):
  `BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT, XRPUSDT, ADAUSDT, DOGEUSDT, LINKUSDT, AVAXUSDT, LTCUSDT`.
- Проверка через Bybit API (путь `inspect_market`, публичные данные; при
  `--inspect-demo` — приватные Demo-чтения через выделенный ключ):
  - доступность и статус торговли (`get_instrumentInfo`, `status == "Trading"`);
  - суточный оборот (`get_tickers`, `turnover24h`);
  - спред (`get_orderbook`, первая пара bid/ask);
  - минимальный размер и стоимость заявки (`lotSizeFilter.minOrderQty` /
    `minOrderAmt`, `quotePrecision`);
  - точность цены и количества (`tickSize`, `basePrecision`, `quotePrecision`);
  - допустимость исполнения в Demo (создание приватного Demo-исполнителя через
    `create_private_executor`, категория `spot`, `isLeverage=0`, `marketUnit`).
- Настраиваемые критерии ликвидности: `MULTI_MIN_TURNOVER`, `MULTI_MAX_SPREAD_BPS`.
- Выбранный список фиксируется в профиле эксперимента (`profile.json`, ключ
  `multi`); при перезапуске проверяется идентичность списка (`MultiStorage`:
  "Изменён список пар"), незаметное изменение во время тестирования невозможно
  (`MultiAgent.compatible` сверяет `cfg.multi` с `self.spec`).

## 5. Частота торговых решений (раздел 2 спеки)

- Настраиваемые интервалы: 5, 15, 30, 60 минут (`MULTI_MINUTES` — таймфрейм
  свечей, `MULTI_DECISION_MINUTES` — интервал решений; решение кратно таймфрейму).
- Рекомендуемый старт: 15 минут.
- Только закрытые свечи соответствующего таймфрейма (`history()`: непрерывное
  окно `closed - count*step … closed`, `close` по границе интервала).
- Контроль защитных выходов (`protect_assets`) независим от интервала LLM-решений
  и выполняется каждый цикл.
- Повторное решение по одной свече невозможно (регистрация `candle` в `decisions`,
  проверка в `batch_cycle`).
- Частые решения не являются обязательными сделками: `HOLD` — явно Preferred,
  модель не вынуждается покупать или продавать.

## 6. Мультивалютный рыночный контекст (раздел 3 спеки)

Один пакетный запрос на цикл для всех инструментов (`MultiAgent.batch_cycle`
→ `ask()` один раз), контекст `multi_context.Batch`:

| Поле | Содержание |
|------|------------|
| schema / minutes / closed_ms | версия промпта, таймфрейм, время закрытой свечи |
| markets[] | по инструменту: symbol, bid, ask, spread_bps, turnover_24h, change_pct, range_pct (волатильность диапазона), min_qty, min_usdt, ohlcv (закрытые свечи), eligible (ликвидность + риск-размер) |
| positions | qty и cost_basis по каждой позиции |
| active | символ активной позиции |
| cash_usdt / equity_usdt | доступный капитал и общая стоимость портфеля |
| entries_left | оставшиеся входы и ордеры в сутки |
| fee_rate / slippage_bps / stop_pct | комиссия, проскальзывание, стоп |

Look-ahead bias исключён: в контекст попадают только закрытые свечи старше
границы текущего интервала. Размер и риск не передаются модели.
Индикаторы EMA/RSI/ATR не встраиваются в schéma пакета: строки OHLCV передаются
в распоряжении агента, что сохраняет детерминированную schéma и токен-эффективность;
рассчёт индикаторов может быть добавлен позже как отдельное решение без изменения
контракта échanges.

## 7. Управление портфелем (раздел 5 спеки)

- Архитектурная привязка к BTCUSDT убрана только для `multi-demo` (хранилище
  `MultiStorage`, исполнитель `MultiExecutor`, все настройки — Demo-only).
- Отдельный учёт каждой валюты (`asset:<symbol>`: qty + cost_basis), общий капитал
  одного агента = cash + сумма позиций x bid.
- Расчёт доступных средств, себестоимость позиции, реализованный и нереализованный
  PnL, комиссии в валюте комиссии (BTC/ETH/USDT и т.д. через `fee_coin`).
- Обработка остаточной пыли (`refresh_dust`, `rounding_remainder`); при неходом остатке
  входы блокируются, выход остаётся возможным.
- Восстановление после перезапуска: `recover()` сверяет pending-ордера и исполнения
  Bybit, `wallet_baseline` фиксирует собственные средства владельца Demo-кошелька —
  бот не тратит и не скрывает чужие средства.
- Начальный бюджет 9.98–10 виртуальных USDT (хранилище ограничивает `0 < capital <= 10`).
- Одна активная позиция на агента с возможностью выбирать разные инструменты
  (`active_symbol` запрещает более одной).
- Капитал не увеличивается автоматически; лимиты убытка, риска и просадки сохранены;
  защитные выходы не блокируются исчерпанием лимита входов или LLM-запросов.

## 8. Гибкие настройки Demo (раздел 6 спеки)

Все настройки только в Demo (`MULTI_*`):

| Переменная | Значение по умолчанию | Назначение |
|------------|----------------------|------------|
| `MULTI_SYMBOLS` | — (обязательно) | до 10 пар USDT, через запятую |
| `MULTI_MINUTES` | 15 | таймфрейм свечей: 5/15/30/60 |
| `MULTI_DECISION_MINUTES` | 15 | интервал LLM-решений, кратен `MULTI_MINUTES` |
| `MULTI_ENTRIES` | 6 | входов BUY в сутки |
| `MULTI_ORDERS` | 12 | всех ордеров в сутки (включая выходы) |
| `MULTI_MIN_TURNOVER` | 1000000 | фильтр суточного оборота, USDT |
| `MULTI_MAX_SPREAD_BPS` | 10 | фильтр спреда, bps |
| `MULTI_FEE_SOURCE` | demo | источник комиссии: demo | profile |
| `MULTI_REQUESTS` | 8 | LLM-запросов в сутки (не увеличить автоматически) |
| `MULTI_MAX_CREDITS` | 0 | лимит credits MOZG (0 = не лимитировано отдельно) |
| `MULTI_POSITIONS` | 1 | активных позиций |
| `MULTI_EXPECTED_UID` | — (обязательно) | UID выделенного Demo-счёта |
| `BOT_INITIAL_CAPITAL_USDT` | 10 | 0 < капитал <= 10 USDT |

Первый эксперимент: до 10 инструментов, интервал 15 мин, до 12 ордеров в сутки,
одна позиция, до 8 LLM-запросов на двухчасовую проверку (15 мин x 8 = 2 ч).
Продолжающий эксперимент: при 15-минутном интервале до 96 запросов в сутки
(`MULTI_REQUESTS=96`) задаётся оператором явно, API-расходы не растут сами.

## 9. Сравнение двух агентов (разделы 8, 9 спеки)

DeepSeek Flash и GPT-6 Luna получают одинаковый список инструментов, одно рыночное
окно, одинаковые торговые ограничения, одинаковый стартовый капитал и
сопоставимый контекст. Раздельные Demo UID, независимые базы
(`data/llm-demo/<experiment>/`) и профили экспериментов. Раздельный учёт расходов:
DeepSeek — USDT (`cost`), GPT через MOZG — credits (`credits_spent`).

Отчёт эксперимента (`multi-demo --report` / `--compare`) содержит:
число решений, BUY/SELL/HOLD, сделки по инструментам, реализованный PnL,
нереализованный PnL, общий капитал, комиссии, максимальную просадку, расходы LLM,
отклонённые сигналы и причины, остаточные активы. `--compare` требует различных
UID, разных агентов и совпадения профилей риска/окна/интервала/промпта.

## 10. Количество тестов

- Всего в проекте: **604 passed** (полный изолированный `pytest tests/`).
- Новых тестов multi-demo: **37** в `tests/test_multi_demo.py`.
- Покрытие раздела 10 спеки: выбор инструмента, запрещённый инструмент,
  закрытые свечи таймфреймов 5/15/30/60, один пакетный запрос за цикл,
  общий бюджет, покупка и продажа разных монет, комиссии в разных валютах,
  некорректное округление, защитный выход, восстановление после таймаута,
  несовместимость профилей, невозможность торговли на чужом Demo-кошельке.
- Существующие тесты не изменены.

## 11. Ограничения (раздел 11 спеки)

- Нет Live Trading, нет реальных торговых средств.
- Demo-ордера не отправляются без согласования; по умолчанию `stub` (заглушки),
  платные LLM-запросы в тестах не выполняются.
- Рабочие БД и профили не изменяются (тесты изолированы во временных каталогах).
- `spot-v1` не изменён; защитные механизмы не ослаблены.
- Все расширенные настройки действуют только в Demo.
- Работающие в сети проверки по Bybit API (`--inspect-market`) требуют отдельного
  запуска оператором с публичными данными; в регрессионных тестах сеть запрещена.

## 12. Примеры конфигураций

Основано на `.env.multi.example`. Ключи Bybit Demo и LLM — локальные, не хранятся
в репозитории (`.env.multi.example` без секретов).

### DeepSeek Flash (USDT), эксперимент multi-ds-001, UID 101

```
MULTI_EXPECTED_UID=101
MULTI_SYMBOLS=BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT,XRPUSDT,ADAUSDT,DOGEUSDT,LINKUSDT,AVAXUSDT,LTCUSDT
MULTI_MINUTES=15
MULTI_DECISION_MINUTES=15
MULTI_ENTRIES=6
MULTI_ORDERS=12
MULTI_MIN_TURNOVER=1000000
MULTI_MAX_SPREAD_BPS=10
MULTI_FEE_SOURCE=demo
MULTI_REQUESTS=8
MULTI_MAX_CREDITS=0
MULTI_POSITIONS=1
BOT_INITIAL_CAPITAL_USDT=10
LLM_DEMO_AGENT=deepseek
ARENA_PROVIDER_MODE=stub
ARENA_EXPERIMENT_ID=multi-ds-001
```

При платном запуске: `ARENA_PROVIDER_MODE=real`, `ARENA_CONFIRM_PAID_LLM=I_UNDERSTAND_PAID_LLM_CALLS`,
собственные `DEEPSEEK_API_KEY`, лимиты `ARENA_DEEPSEEK_DAILY_REQUESTS` /
`ARENA_DEEPSEEK_MONTHLY_USDT`.

### GPT-6 Luna через MOZG (credits), эксперимент multi-gpt-001, UID 102

```
MULTI_EXPECTED_UID=102
MULTI_SYMBOLS=BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT,XRPUSDT,ADAUSDT,DOGEUSDT,LINKUSDT,AVAXUSDT,LTCUSDT
MULTI_MINUTES=15
MULTI_DECISION_MINUTES=15
MULTI_ENTRIES=6
MULTI_ORDERS=12
MULTI_MIN_TURNOVER=1000000
MULTI_MAX_SPREAD_BPS=10
MULTI_FEE_SOURCE=demo
MULTI_REQUESTS=8
MULTI_MAX_CREDITS=0
MULTI_POSITIONS=1
BOT_INITIAL_CAPITAL_USDT=10
LLM_DEMO_AGENT=gpt
ARENA_PROVIDER_MODE=stub
ARENA_EXPERIMENT_ID=multi-gpt-001
ARENA_GPT_PROVIDER=mozg
MOZG_BASE_URL=https://api.mozg.world/v1
MOZG_MODEL=openai/gpt-6-luna
ARENA_GPT_REASONING_EFFORT=none
```

При платном запуске добавить `MOZG_API_KEY` и серверный лимит кредитов на стороне MOZG.

## 13. Точные команды параллельного запуска

Все команды из корня репозитория. Оба агента используют разные `.env.multi.*`,
разные `ARENA_EXPERIMENT_ID`, разные `MULTI_EXPECTED_UID` (раздельные Demo-кошельки).
Технические запуски ниже — в `stub` (без сети и платных вызовов).

### Подготовка проверки рынка (публичные данные Bybit, без ключей торговли)

```
babla-bot multi-demo --experiment multi-check --env-file .env.multi.example --inspect-market
```
с заполненными `MULTI_SYMBOLS` и `MULTI_EXPECTED_UID`. При `--inspect-demo`
добавляются приватные Demo-чтения (баланс, комиссия) через выделенный ключ.

### Терминал 1 — DeepSeek (8 запросов, 2 часа, 15 минут)

```
babla-bot multi-demo --experiment multi-ds-001 --env-file .env.multi.ds --seconds 7200 --once --confirm-demo
```

### Терминал 2 — GPT-6 Luna (8 запросов, 2 часа, 15 минут, параллельно)

```
babla-bot multi-demo --experiment multi-gpt-001 --env-file .env.multi.gpt --seconds 7200 --once --confirm-demo
```

### Продолжающий эксперимент (96 запросов в сутки при 15-минутном интервале)

В env-файле задать `MULTI_REQUESTS=96` и `--seconds 86400` (максимум для multi-demo):

```
babla-bot multi-demo --experiment multi-ds-001 --env-file .env.multi.ds --seconds 86400 --once --confirm-demo
babla-bot multi-demo --experiment multi-gpt-001 --env-file .env.multi.gpt --seconds 86400 --once --confirm-demo
```

### Отчёты и сравнение

```
babla-bot multi-demo --experiment multi-ds-001 --env-file .env.multi.ds --report
babla-bot multi-demo --experiment multi-gpt-001 --env-file .env.multi.gpt --report
babla-bot multi-demo --experiment multi-ds-001 --env-file .env.multi.ds --compare multi-gpt-001
```

`--compare` отклоняет несовместимые профили и общий UID. Защитный выход существующей
позиции (только Demo, только по `--confirm-demo`):

```
babla-bot llm-demo --experiment multi-ds-001 --env-file .env.multi.ds --close-position --confirm-demo
```

### Сборка окружения

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock.txt
pytest tests/ -q        # ожидается: 604 passed
git diff --check        # ожидается: чисто (exit 0)
```

## 14. Безопасность (K1–K6, L1–L4)

- Принадлежность ордера инструменту проверяется на reserva и fill (`symbol` в заказе и исполнении).
- Защита от повторного исполнения: id `link`, статус заявки, повторная отправка неизвестного ордера запрещена.
- Идентичность заявок и fills: `orderLinkId`, `symbol`, сторона, qty, цена, `execValue`.
- Сверка всех валют кошелька Demo: `demo_coins` всех пар + USDT, `wallet_baseline` отделяет средства владельца.
- Комиссии и точность: `fee_coin`, `price_step`/`qty_step`/`quote_step` каждого инструмента, правила округления не переносятся с BTC/USDT на другие валюты автоматически.
- Фильтры каждого инструмента: `min_notional`, `min_qty`, шаги цены/количества.
- Возможность последующей продажи позиции: `sell_limit` считается перед BUY; неисполнимая пыль блокирует новые входы, не выход.
- Независимые стопы: `protect()` на закрытой свече, остановка по стопу/просадке/дневному убытку.
- Неизвестные расходы LLM: `unknown cost` / `unknown credits`, сделка не совершается.
- Блокировки по Demo UID: `MULTI_EXPECTED_UID` -> `wallet_id = digest("bybit-demo:" + UID)`, блокировка кошелька процессами.
