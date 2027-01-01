# spot-v4-flex: гибкий торговый промпт для LLM-агентов

Статус: завершено. Только Bybit Demo и offline replay. Реальных средств и платных LLM-вызовов нет.

## 1. Старая и новые версии промпта

Сохранены без изменений: `spot-v1.txt`, `spot-v2-multi.txt`, `spot-v3-hybrid.txt`.
Добавлен: `babla_bot/prompts/spot-v4-flex.txt` (sha256 `091131ea…`, зарегистрирован в `babla_bot/prompts.py`).

### spot-v3-hybrid (ранее)

```
Assess ranked Bybit USDT spot candidates using closed-bar features.
Only BUY a listed eligible symbol when evidence justifies costs and risk.
If active, only SELL that symbol or HOLD. One long position. HOLD is always
valid. EMA, ATR and MACD are prices, volatility_bps is return dispersion,
relative_volume compares the last bar to 20 prior bars. Costs are estimated
in USDT including half spread, fee and slippage per side. Never size orders.
Return only {"action":"HOLD","symbol":null} or the same JSON structure
with BUY or SELL and the exact listed symbol string.
```

### spot-v4-flex (новая)

```
You are a spot trading decision agent in a controlled Bybit Demo environment.
Identify credible, cost-aware trading opportunities while preserving capital and respecting uncertainty.
Use only the supplied market data. Never invent prices, indicators, news, balances, probabilities or returns.
Evaluate each candidate independently.

Scenarios:
1. Trend continuation: established positive momentum with credible supporting evidence.
2. Pullback: a temporary correction within a broader constructive trend.
3. Breakout: movement beyond an established range, supported by price and volume evidence.
4. Range recovery: evidence of recovery near the lower part of an established trading range.
5. Position management: reassess the existing position using momentum, trend deterioration, volatility and trading costs.

Do not require every technical indicator to agree simultaneously.
Interpret indicators in context. A single disagreeing indicator does not automatically invalidate a credible setup.
However, a single indicator, oversold conditions or a recent price decline is not sufficient evidence for entry.
Compare candidate quality, downside risk, spread, fees, slippage and market conditions.
Prefer opportunities whose plausible favorable movement justifies the associated costs and risk.
Do not invent numerical probability estimates or expected returns unsupported by the input.

BUY: choose an eligible candidate when the supplied evidence supports a credible entry.
SELL: exit the existing position when its trading rationale is invalidated or available evidence supports reducing exposure.
HOLD: choose HOLD when opportunities are weak, ambiguous, stale, unavailable or unjustified after considering costs and uncertainty.
HOLD is valid but must not be treated as an automatic default whenever indicators disagree.
Trading frequency is not a performance objective.

Never use leverage, short selling, or unauthorized instruments.
Do not specify order size, API calls, limits, risk parameters or protective stops.
Return exactly one JSON object with the required action and symbol fields.
{"action":"BUY","symbol":"ETHUSDT"}
{"action":"SELL","symbol":"ETHUSDT"}
{"action":"HOLD","symbol":null}
```

Контракт ответа не изменился: ровно один JSON-объект с полями `action` и `symbol`; `symbol` — точный список из контекста для BUY/SELL, `null` для HOLD. Произвольных полей нет. Модель не получает управления размером позиции, API-вызовами, лимитами или защитными стопами — это остаётся в торговом ядре (K1–K6, L1–L4 без изменений).

## 2. Обоснование изменений

В первом эксперименте все 70 ответов моделей были HOLD, а мотивы HOLD по сохранённым данным установить нельзя (журнал не содержит текста рассуждений). spot-v3-hybrid допускал покупку только при одновременном `EMA9 > EMA21 > EMA50`, `MACD > signal`, `relative_volume >= 1` и отсутствии шока — это отсекало целые классы разумных настроек (откат, пробой, восстановление в диапазоне) до того, как модель их видела.

spot-v4-flex:
- не заставляет модель торговать: HOLD остаётся валидным и не является автоматическим по умолчанию при расхождении индикаторов;
- не считает обязательный BUY критерием успеха: торговая частота не является целью;
- не ослабляет защиту ядра: обязательные технические и риск-фильтры остаются строгими, гибкость только в стратегических признаках setup;
- компактный, однозначный английский текст; примеры контракта включены в промпт.

## 3. Поддерживаемые рыночные сценарии

Признаки вычисляются только из закрытых свечей и фактического рыночного контекста. Если данных для сценария недостаточно, он не объявляется подтверждённым.

1. **Trend continuation** — закрытие выше EMA9, EMA9 > EMA21 > EMA50, MACD выше сигнала.
2. **Pullback** — коррекция внутри конструктивного тренда: EMA21 > EMA50, цена возвращается к области скользящих средних и Renewed strength (ростclose выше предыдущего и открытия текущего бара, цена выше EMA21).
3. **Breakout** — закрытие выше максимума предыдущего диапазона с относительным объёмом выше единицы.
4. **Range recovery** — осциллирующий диапазон с посещениями обеих внешних третины, цена в нижней половине диапазона, повторное касание нижней зоны и восстановление.
5. **Position management** — при активной позиции пересмотр по моменту, ухудшению тренда, волатильности и издержкам; SELL только еслиrationale позиции аннулирован или данные支持 снижения экспозиции.

Каждый сценарий оценивается независимо; достаточно одного подтверждённого setup для кандидатуры. Один противоречивый индикатор не отменяет достоверную установку, но одного индикатора, перепроданности или недавнего падения цены недостаточно для входа.

## 4. Изменения отбора кандидатов

### 4.1 Обязательные технические и риск-фильтры (строгие, без изменений логики v3)

- минимум 60 закрытых свечей (прогрев), иначе окно пропускается без резерва платного вызова;
- валидные OHLCV, иначе остановка решения;
- фильтры исполнения риск-ядра: оборот, спред, размер, комиссия, проскальзывание, стоп, дневной убыток, просадка, лимит сделок, блокировка входов `BLOCK_ENTRIES`;
- при отсутствии позиции и активной блокировке входов запрос не отправляется (`requested=0`);
- рыночный шок (TR > 3×ATR) отменяет setup;
- отсутствие данных по участию (объём) отменяет setup.

### 4.2 Стратегические признаки setup (гибкие)

Вместо требуемого одновременно всего набора индикаторов — четыре независимых типа Möglichkeiten: `continuation`, `pullback`, `breakout`, `range_recovery`. Достаточным является один подтверждённый тип. Оценка — только ключ сортировки, never прогноз, never размер ордера, never переопределение риска.

- До трёх лучших кандидатов на запрос по убыванию оценки.
- При активной позиции в контексте остаётся только её пара для SELL/HOLD (приоритет позиции).
- Если кандидатов нет и позиции нет — окно записывается один раз без резерва бюджета, платный запрос не отправляется.
- Старые параметры spot-v3-hybrid не изменены; контрольная ветка `legacy_selection` в `hybrid.screen` оставляет v3-eligibility для сравнения.

## 5. Результаты offline replay

Источник: `data/btcusdt-1h.csv` (24 096 часовых свечей, 01.01.2024–30.09.2026), разбиение 70/30, проверка с 03.12.2025 19:00 UTC. Каждый участок со 100 USDT… нет, с **10 USDT**. Прогрев 60 свечей, сигнал до открытия следующего бара. Комиссия 0,1% за сторону, модельный спред 2 б.п., проскальзывание 10 б.п. за сторону, стоп 2%, до 12 сделок/день, фильтры из `data/instrument.json` (минимум 5 USDT), округление, комиссии покупки в BTC и продажи в USDT, гэп стопа. Look-ahead bias исключён: свеча сигнала неparticipates в своём же исполнении. Используется сценарная заглушка — не решения реальной LLM.

### Валидация (7 229 окон, капитал 10 USDT)

| Профиль | PnL USDT | Доходность | Макс. просадка | Потенц. LLM-запросов | Входов / выходов / стопов | Комиссии USDT | Исключено окон |
|---|---:|---:|---:|---:|---:|---:|---:|
| spot-v2-multi | −0,97107 | −9,71% | 10,80% | 7 229 | 6 / 6 / 5 | 0,10857 | 7 016 |
| spot-v3-hybrid | −1,02343 | −10,23% | 11,83% | 201 | 8 / 8 / 4 | 0,14468 | 7 028 |
| spot-v4-flex | −1,04584 | −10,46% | 11,18% | 116 | 6 / 6 / 5 | 0,10823 | 7 113 |

### Разработка (16 807 окон)

| Профиль | PnL USDT | Потенц. LLM-запросов |
|---|---:|---:|
| spot-v2-multi | −0,94006 | 16 807 |
| spot-v3-hybrid | −0,97577 | 110 |
| spot-v4-flex | −0,94006 | 165 |

### Распределение сценариев spot-v4-flex (валидация)

- вызовы решения ( stub ): BUY 6, HOLD 109, SELL 1;
- setup кандидатов: continuation 5, breakout 6, pullback 3, range_recovery 0;
- при постоянном HOLD (верхняя оценка окон с кандидатами): 1 703 vs 750 у v3 — v4 находит больше стратегически допустимых setup, но отправляет меньше реальных запросов, так как решение требует подтверждённого входа.

Все три профиля убыточны на проверке; основания для платной сессии отсутствуют, что совпадает с выводом предыдущего отчёта. Профит не оптимизировался под проверочный период.

## 6. Сравнение трёх профилей

| Критерий | spot-v2-multi | spot-v3-hybrid | spot-v4-flex |
|---|---|---|---|
| Рыночные сценарии | весь пакет пар, без меток setup | только восходящий тренд (EMA9>EMA21>EMA50, MACD>сигнал, объём≥1) | trend continuation, pullback, breakout, range_recovery, позиция |
| Гибкость индикаторов | все рынки в сообщении | все индикаторы одновременно | независимые setup, один достаточно |
| Кандидатов на запрос | до 10 (весь пакет) | до 3 | до 3 |
| Пропуск без кандидатов | нет (отправляет весь пакет) | да | да |
| Диагностика | базовая | расширенная | расширенная + режим, setup, причина исключения, ранг, оценка |
| Соответствие контракту JSON | да | да | да |
| Управление размером/риском моделью | нет | нет | нет |
| Look-ahead bias | исключён | исключён | исключён |

spot-v4-flex уменьшает потенциальное число платных запросов на проверке с 201 (v3) до 116 (−42%) и с 7 229 (v2) до 116 (−98%), при этом поддерживает больше сценариев. PnL и просадка всех профилей отрицательные; разница между профилями не указывает на преимущество любого из них для реальной торговли.

## 7. Потенциальное изменение расходов LLM

Расходы LLM в offline replay равны нулю (столовые заглушки). Потенциальная экономия платных вызовов vs v3: примерно 42% на проверке (201 → 116 возможных запросов), vs v2:約 98% (7 229 → 116). Контекст v4 больше, чем у v3 (включены setup, prior_high/low, previous_close, last_open), но число запросов ниже, поэтому суммарный расход не растёт. Размеры в байтах не переводятся напрямую в токены или кредиты; окончательный расход зависит от тарифа провайдера и ответа. Для короткой демо-сессии подготовлен лимит до трёх запросов на агента за 30 минут.

## 8. Результаты тестов

Полный изолированный pytest: **651 тестов прошли** (633 существующих сохранены, добавлены регрессионные: `test_replay_trace_fields`, `test_flex_prompt_contract`, расширение `test_closed_bar_hypotheses` уже存在的). `git diff --check` пройден без замечаний (нет trailing whitespace / конфликтных маркеров). Сеть в тестах запрещена фикстурами `offline`; бюджет arena изолирован во временном файле. Коммит не создан.

Новые тесты:
- `tests/test_hybrid.py::test_replay_trace_fields` — поля диагностики трассировки replay: режим, setup, причина исключения, оценка, ранг, факт отправки, решение заглушки, отклонение риска;
- `tests/test_flex.py::test_flex_prompt_contract` — контракт промпта: примеры JSON, валидность HOLD, сценарии, запрет на размер/стопы.

## 9. Оставшиеся ограничения

- Только Bybit Demo и offline replay; реальные средства запрещены.
- Капитал не более 10 USDT (BOT_INITIAL_CAPITAL_USDT); live требует отдельной команды, явного подтверждения и бюджета.
- Пятьминутные архивы слишком коротки для независимой проверки десяти пар; часовая выборка даёт только BTCUSDT и статические фильтры.
- Нет исторических стаканов на каждый час, частичных исполнений и фактического проскальзывания.
- Offline и Demo не гарантируют реальных результатов; прибыль не обещана, убыток и недостаточность данных указаны прямо.
- Старые профили spot-v1/v2/v3 и рабочие БД не изменены; журнал расходов не сброшен; ключи не менялись.
- Новые тяжёлые фреймворки не подключены; ордера не отправляются; платные LLM-вызовы не выполняются.

## 10. Команды короткой Demo-сессии (30 минут, до 3 запросов на агента)

Подготовка (требуются отдельные Demo-ключи и подтверждение расходов; в тестах и по умолчанию — stub):

```bash
# 1. Проверка рынков без сделок (публичные данные)
.babla_bot/.venv/bin/python -m babla_bot.llm_demo multi-demo --env-file .env.multi.example --experiment demo-batch --inspect-market

# 2. Короткий сеанс в заглушке (без сети и расходов)
.babla_bot/.venv/bin/python -m babla_bot.llm_demo multi-demo --env-file .env.multi.example \
  --experiment demo-batch-flex --seconds 1800 --once \
  MULTI_PROMPT=spot-v4-flex MULTI_REQUESTS=3 MULTI_SYMBOLS="BTCUSDT,ETHUSDT" \
  MULTI_MINUTES=5 MULTI_DECISION_MINUTES=5 MULTI_REQUESTS=3 \
  ARENA_CANDLES=60 BOT_INITIAL_CAPITAL_USDT=10 MULTI_EXPECTED_UID=<UID>

# 3. A/B одной и той же контекстной парой: смена только промпта (prompt) vs отбор (selection)
MULTI_AB=prompt   # spot-v4-flex промпт, v3 контекст/отбор
MULTI_AB=selection  # v4 отбор, v3 контекст

# 4. Отчёт по сессии
.babla_bot/.venv/bin/python -m babla_bot.llm_demo multi-demo --env-file .env.multi.example --experiment demo-batch-flex --report

# 5. Офлайн-сравнение тех же данных
.babla_bot/.venv/bin/python -m babla_bot.hybrid_replay
.babla_bot/.venv/bin/python -m babla_bot.flex_trials --history
```

Платные вызовы (`ARENA_PROVIDER_MODE=real`) требуют отдельного подтверждения, новых `ARENA_EXPERIMENT_ID`, официальных endpoint'ов, ключей, моделей, тарифов и лимитов расходов; самостоятельно не выполнялись.
