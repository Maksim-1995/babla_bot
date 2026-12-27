# Интеграция реальных LLM в AI Trading Arena

Дата проверки официальных материалов и тарифов: **26.12.2026**.
Документ описывает подготовленную интеграцию OpenAI и DeepSeek в
`AI Trading Arena`. Реальные ключи, платные запросы и реальные сделки при
разработке и тестировании **не использовались**.

## 1. Цель, границы и итог

Подключены два независимых LLM-советника для Paper Trading BTCUSDT Spot:

* `gpt` — провайдер OpenAI;
* `deepseek` — провайдер DeepSeek.

Границы сохранены:

* Arena остаётся Paper Trading: используется только `PaperExecutor`, оба
  агента торгуют виртуальными портфелями BTCUSDT Spot;
* приватные Bybit-запросы, торговые ключи Bybit, Demo/Live-режимы, реальные
  ордера, плечо, шорты, фьючерсы и заимствования из Arena недоступны;
* по умолчанию работает `ARENA_PROVIDER_MODE=stub`: заглушки не ходят в сеть,
  даже если ключи провайдеров присутствуют в окружении;
* реальный режим требует явного подтверждения расходов, нового
  `experiment_id`, ключей, моделей, официальных endpoint'ов, тарифов, курса
  USD/USDT и отдельных лимитов для каждого агента;
* торговое ядро, риск-лимиты, бумажный исполнитель, SQLite-схема и
  EMA-стратегия не менялись; менялись только `arena.py`, `arena_ai.py`,
  тесты Arena, пример конфигурации и документация.

Итог проверки: **220 passed** (`pytest`, в том числе 46 новых тестов Arena с
локальным `MockTransport`). Базовый прогон до изменений: **174 passed**.

## 2. Подтверждённые API, модели и endpoint'ы

Официальные источники (проверено 26.12.2026):

* OpenAI Models: <https://platform.openai.com/docs/models>
* OpenAI Pricing: <https://platform.openai.com/docs/pricing>
* OpenAI Reasoning: <https://platform.openai.com/docs/guides/reasoning>
* OpenAI Structured Outputs: <https://platform.openai.com/docs/guides/structured-outputs>
* OpenAI Rate limits: <https://platform.openai.com/docs/guides/rate-limits>
* OpenAI Error codes: <https://platform.openai.com/docs/guides/error-codes>
* DeepSeek First API Call: <https://api-docs.deepseek.com/>
* DeepSeek Models & Pricing: <https://api-docs.deepseek.com/quick_start/pricing>
* DeepSeek Chat Completions API: <https://api-docs.deepseek.com/api/create-chat-completion>
* DeepSeek Thinking Mode: <https://api-docs.deepseek.com/guides/thinking_mode>
* DeepSeek JSON Output: <https://api-docs.deepseek.com/guides/json_mode>
* DeepSeek Token Usage: <https://api-docs.deepseek.com/quick_start/token_usage>
* DeepSeek Rate Limit: <https://api-docs.deepseek.com/quick_start/rate_limit>
* DeepSeek Error Codes: <https://api-docs.deepseek.com/quick_start/error_codes>

Разрешённые endpoint'ы (только HTTPS, без произвольных URL, логина/пароля,
query и fragment):

| Агент | Провайдер | API | Разрешённый base URL | Модели из официальной документации на 26.12.2026 |
|---|---|---|---|---|
| `gpt` | OpenAI | Chat Completions | `https://api.openai.com/v1` | например `gpt-6-luna`, `gpt-5.6-luna`, `gpt-5.4-nano`, `gpt-6.1-terra`, `gpt-5.4-mini`, `gpt-4o-mini`, `gpt-4.1-mini`, `gpt-6-sol` |
| `deepseek` | DeepSeek | OpenAI-совместимый Chat Completions | `https://api.deepseek.com` или `https://api.deepseek.com/v1` | `deepseek-flash` (обслуживается DeepSeek-V4.1-Flash-1214), `deepseek-v4-pro` |

Особенности адаптера:

* OpenAI: `max_completion_tokens`, строгий JSON Schema
  `{"action": "BUY"|"SELL"|"HOLD"}`; `reasoning_effort` передаётся только если
  задан; reasoning-токены входят в `completion_tokens` и ограничиваются
  `max_completion_tokens`.
* DeepSeek: `max_tokens`, `response_format={"type":"json_object"}`, thinking
  явно управляется через `extra_body={"thinking":{"type":"enabled|disabled"}}`.
  По умолчанию в коде принудительно `disabled`, потому что без параметра
  DeepSeek включает thinking на высоком усилии. В промпт добавлены слово JSON и
  пример `{"action":"HOLD"}` — требование DeepSeek JSON Output. Если thinking
  включён, `reasoning_effort` передаётся только вместе с ним.
* Ответ принимается только при `finish_reason == "stop"` и строгом JSON
  ровно с одним полем `action`. Лишние поля, обрезанный ответ, пустой content,
  неверный JSON или ошибка провайдера не приводят к сделке. Размер, риск и
  исполнение по-прежнему определяет Python.

## 3. Тарифы и валюта

Тарифы официальных страниц на 26.12.2026, **USD за 1M токенов** (Standard /
short context):

| Модель / режим | Вход | Выход | Cached input |
|---|---:|---:|---:|
| OpenAI `gpt-6-luna` | 0.10 | 0.50 | 0.01 |
| OpenAI `gpt-5.6-luna` | 0.20 | 1.20 | 0.02 |
| OpenAI `gpt-5.4-nano` | 0.20 | 1.25 | 0.02 |
| OpenAI `gpt-5.4-mini` | 0.75 | 4.50 | 0.075 |
| OpenAI `gpt-6.1-terra` | 1.00 | 5.00 | 0.05 |
| OpenAI `gpt-6-sol` | 2.00 | 10.00 | 0.20 |
| OpenAI `gpt-4o-mini` | 0.15 | 0.60 | 0.075 |
| OpenAI `gpt-4.1-mini` | 0.40 | 1.60 | 0.10 |
| DeepSeek `deepseek-flash`, off-peak | 0.15 | 0.60 | 0.003 |
| DeepSeek `deepseek-flash`, peak | 0.30 | 1.20 | 0.006 |
| DeepSeek `deepseek-v4-pro`, off-peak | 0.66 | 1.98 | 0.022 |
| DeepSeek `deepseek-v4-pro`, peak | 1.32 | 3.96 | 0.044 |

Примечания:

* У OpenAI контекст длиннее 272K токенов имеет другие ставки; Arena передаёт
  около 2.4 тыс. символов промпта и снимка, поэтому этот случай не возникает.
  Для GPT-5.6 и новее минимальная кэшируемая длина префикса — 1024 токена;
  наш промпт (~590–700 токенов) ниже порога, поэтому cache-write токены не
  ожидаются. Формула учитывает обычный вход, cached input и выход; отдельная
  наценка cache-write не применяется, так как при таком коротком префиксе
  запись в кэш не происходит. При увеличении промпта выше порога это правило
  нужно пересмотреть.
* У DeepSeek peak-окна — 01:00–04:00 и 06:00–10:00 UTC по будням без
  китайских праздников, остальное время off-peak. В коде используется единый
  явно заданный тариф агента; для DeepSeek рекомендуется задавать
  консервативный peak-тариф, а при необходимости точного off-peak учёта
  обновлять параметры вручную. Стоимость в таком случае является верхней
  оценкой для off-peak и фиксируется в снимке тарифа каждого решения.
* Тарифы не зашиты в код как «истина»: они обязательные параметры
  `ARENA_<AGENT>_*_USD_PER_M`. Перед реальным запуском их нужно сверить с
  официальной страницей провайдера.
* Валюта провайдеров — USD. Для перевода в USDT обязателен явный
  положительный `ARENA_USD_USDT_RATE`; смешивание USD и USDT без курса
  запрещено. Курс и ставки сохраняются в поле `tariff` каждого решения.

## 4. Режимы работы и конфигурация

`ARENA_PROVIDER_MODE`:

* `stub` (по умолчанию) — `Stub`-заглушки, сеть не используется, ключи
  игнорируются;
* `real` — `Provider` для OpenAI/DeepSeek. Без одновременного выполнения всех
  условий `Config` выбрасывает `ValueError` до создания агентов/БД:
  1. `ARENA_CONFIRM_PAID_LLM=I_UNDERSTAND_PAID_LLM_CALLS`;
  2. задан `ARENA_EXPERIMENT_ID`, и он не равен `trial1`;
  3. задан положительный `ARENA_USD_USDT_RATE`;
  4. заданы `OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_BASE_URL`,
     `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL`, `DEEPSEEK_BASE_URL`;
  5. для каждого агента заданы `DAILY_REQUESTS`, `MONTHLY_USDT`,
     `INPUT_USD_PER_M`, `OUTPUT_USD_PER_M`, `CACHED_INPUT_USD_PER_M`;
  6. endpoint входит в официальный allowlist, модель не начинается с `stub-`,
     лимиты и тарифы положительны/конечны.

Дополнительные параметры каждого агента: `MAX_OUTPUT_TOKENS` (по умолчанию
глобальный `ARENA_MAX_OUTPUT_TOKENS=64`), `REASONING_EFFORT`, а у DeepSeek —
`ARENA_DEEPSEEK_THINKING=enabled|disabled`. Общие параметры: интервал строго
3600 секунд, `ARENA_CANDLES` 1–999, `ARENA_TIMEOUT_SECONDS` (0, 60],
начальный капитал (0, 10] USDT, paper-лимиты `Settings`.

Ключи и параметры провайдеров читаются из `.env.arena` и переменных окружения
процесса `ARENA_*`, `OPENAI_*`, `DEEPSEEK_*` (окружение имеет приоритет).
Общий `.env` EMA-бота не читается; `Settings.from_env()` в Arena не вызывается.
`.env`, `.env.*`, `*.key`, `*.pem`, `*.sqlite*`, `*.log`, `data/`, `reports/`,
`tmp/` исключены из Git; `.env.arena.example` содержит только пустые ключи.

## 5. Учёт токенов, стоимости и тарифов

Адаптер извлекает из ответа:

* `prompt_tokens` (`inputs`);
* `completion_tokens` (`outputs`);
* `cached_tokens` из `prompt_tokens_details.cached_tokens`, а для DeepSeek —
  fallback на `prompt_cache_hit_tokens`;
* `reasoning_tokens` из `completion_tokens_details.reasoning_tokens`.

Правила расчёта:

* стоимость вызова = `((inputs - cached) * input + cached * cached_input +
  outputs * output) / 1_000_000 * usd_usdt_rate` — в USDT для лимитов и
  отчёта; исходные ставки в USD и курс сохраняются в `tariff`;
* если `cached_tokens` отсутствует, весь вход считается по полному тарифу
  (консервативно, без скидки);
* reasoning-токены уже входят в `completion_tokens` и оплачиваются по ставке
  выхода ровно один раз; отдельно сохраняются в колонке `reasoning`;
* если usage отсутствует, токены не целые/отрицательные, cached > inputs или
  reasoning > outputs — стоимость считается **неизвестной** (`cost IS NULL`),
  а не нулевой; запись остаётся с `requested=1` и попадает в
  `unknown_cost_calls`;
* валидный ответ с невалидным JSON всё равно сохраняет известную стоимость
  вызова, но не исполняется (`invalid JSON/contract`);
* заглушки используют искусственные `ARENA_STUB_INPUT_PER_M/OUTPUT_PER_M` в
  USDT и символьный подсчёт токенов; их данные не смешиваются с real:
  разные модели (`stub-*` запрещены в real), разный `provider_mode` и
  `tariff_currency`, а повторное использование SQLite-эксперимента заглушек
  для real отклоняется проверкой identity.

## 6. Лимиты расходов, повторы и восстановление

До отправки каждого запроса `reserve()` проверяет:

1. дневной лимит запросов агента (`ARENA_<AGENT>_DAILY_REQUESTS`);
2. отсутствие неизвестной стоимости в текущем месяце UTC (`unknown cost`);
3. месячный лимит `ARENA_<AGENT>_MONTHLY_USDT` с резервом на верхнюю оценку
   входа и максимального выхода (`max_cost` по фактическому контексту,
   UTF-8 байтам + 64 служебных токена, и `MAX_OUTPUT_TOKENS` агента).

Запрос резервируется в SQLite (`requested=1`, `reason= 'pending'`) до вызова.
`AsyncOpenAI` создаётся с `max_retries=0`, таймаутом агента и
`httpx2.AsyncClient(..., trust_env=False)`; скрытых повторов SDK нет.
После таймаута, HTTP 4xx/5xx, обрыва или перезапуска процесса запись остаётся
с неизвестной стоимостью; повторно по той же свече или автоматически после
рестарта запрос не отправляется. Неизвестная стоимость блокирует новые вызовы
этого агента до конца месяца UTC (ручная сверка — ограничение, описанное
ниже). Сбой/лимит одного агента не мешает второму агенту в том же цикле.

## 7. Безопасность и изоляция

* В `arena.py` импортируется только `PaperExecutor`; реальные ордера и
  приватные Bybit-методы не вызываются. `run --public` создаёт только
  `BybitClient("paper")`. Риск-лимиты и `Settings` (paper) сохранены.
* Общий `.env` EMA-бота не загружается; проверено тестом с `BOT_*` в `.env`.
* Ключи не попадают в `repr` (`field(repr=False)`), отчёты, БД и логи:
  исключения провайдера сворачиваются до `provider:<HTTP-код>` или имени типа
  исключения; сообщения сервера и секреты не сохраняются и не печатаются.
  Тест с `caplog` на DEBUG подтверждает отсутствие ключа и текста ошибки.
* `Provider` без явного разрешения и без `MockTransport` выбрасывает
  `PermissionError`. Реальный сетевой транспорт возможен только после
  успешной проверки `Config` с подтверждением и ключами. Произвольные URL,
  HTTP, userinfo, query и редиректы не допускаются (allowlist + HTTPS,
  `follow_redirects=False` по умолчанию у клиента).
* Таймаут цикла отменяет задачу; запись получает `provider:Timeout` и
  неизвестную стоимость. Стопы проверяются во время ожидания модели
  (`fresh()`/`protect()` в цикле ожидания); после ответа позиция сверяется,
  устаревший/изменившийся ответ не исполняется.
* `Stub`-режим не импортирует и не создаёт сетевых клиентов; глобальный
  `conftest.py` дополнительно блокирует сокеты во всех тестах.

## 8. Тестирование

Добавлен `tests/test_arena_llm.py` (46 тестов), все запросы идут через
`httpx2.MockTransport`, реальная сеть заблокирована. Покрыто:

* stub по умолчанию даже при наличии ключей;
* отказ real без подтверждения, ключей, моделей, endpoint, курса, тарифов,
  лимитов; запрет `trial1`, `stub-*`, неофициальных endpoint'ов;
* независимые конфигурации, ключи, модели, лимиты и статистика агентов;
* одинаковый рыночный снимок для обоих агентов, независимость при сбое;
* usage, cached-токены (включая DeepSeek `prompt_cache_hit_tokens`),
  reasoning-токены DeepSeek с thinking, консервативный тариф без cached;
* отсутствующий и противоречивый usage → неизвестная стоимость;
* HTTP 401/429/500/503 без повторов, второй агент продолжает работу;
* таймаут без повтора и блокировка следующего запроса из-за unknown cost;
* невалидный JSON, лишние поля, `finish_reason=length`, пустой ответ — без
  сделки, но с учётом стоимости;
* дневной и месячный лимиты до запроса, перезапуск без дубля, прерванный
  pending-вызов после рестарта;
* запрет смешивания real с существующей БД заглушек;
* реальный запуск использует только `paper`-клиент и `PaperExecutor`,
  переменные окружения провайдеров подхватываются, `.env` бота не читается;
* стоп срабатывает во время ожидания ответа модели, устаревший ответ не
  исполняется; ключи и сообщения сервера отсутствуют в отчёте и логах.

## 9. Прогноз расходов

Расчёт **прогнозный, не фактические расходы**. Фактический размер промпта и
снимка из записанного сценария: `PROMPT` 325 символов + контекст 2033
символа = **2358 байт/символов** (ASCII/UTF-8). При ориентире ~4 символа на
токен это около 590 токенов; для консервативного прогноза ниже взято
**700 входных токенов** на вызов. Резерв `max_cost` в коде на этом снимке:
2422 входных токена (2358 + 64) + 64 выходных.

Допущения: один цикл в час; **24 запроса/сутки на агента**, **720 запросов за
30 дней на агента**; два агента — 48 запросов/сутки и 1440 за 30 дней;
кэш-хиты не учитываются (промпт ниже минимального кэшируемого размера
OpenAI GPT-5.6+ 1024 токена, а при часовых вызовах DeepSeek кэш может не
сработать); курс USD→USDT = 1; тарифы из раздела 3 на
26.12.2026; `max_output_tokens=64`.

### 9.1 Обычный режим без reasoning (вход 700, выход 64)

| Модель | USD/вызов | USD/сутки за агента | USD/30 дней за агента | USD/30 дней за двух агентов* |
|---|---:|---:|---:|---:|
| OpenAI `gpt-6-luna` | 0.00010200 | 0.002448 | 0.07344 | 0.14688 |
| OpenAI `gpt-5.6-luna` | 0.00021680 | 0.005203 | 0.15610 | 0.31219 |
| OpenAI `gpt-5.4-nano` | 0.00022000 | 0.005280 | 0.15840 | 0.31680 |
| OpenAI `gpt-5.4-mini` | 0.00081300 | 0.019512 | 0.58536 | 1.17072 |
| OpenAI `gpt-6.1-terra` | 0.00102000 | 0.024480 | 0.73440 | 1.46880 |
| OpenAI `gpt-6-sol` | 0.00204000 | 0.048960 | 1.46880 | 2.93760 |
| OpenAI `gpt-4o-mini` | 0.00014340 | 0.003442 | 0.10325 | 0.20650 |
| OpenAI `gpt-4.1-mini` | 0.00038240 | 0.009178 | 0.27533 | 0.55066 |
| DeepSeek `deepseek-flash`, off-peak | 0.00014340 | 0.003442 | 0.10325 | 0.20650 |
| DeepSeek `deepseek-flash`, peak | 0.00028680 | 0.006883 | 0.20650 | 0.41299 |
| DeepSeek `deepseek-v4-pro`, off-peak | 0.00058872 | 0.014129 | 0.42388 | 0.84776 |
| DeepSeek `deepseek-v4-pro`, peak | 0.00117744 | 0.028259 | 0.84776 | 1.69551 |

\* Колонка «двух агентов» показывает верхнюю оценку, если оба агента
используют одну и ту же модель/тариф. Для пары `gpt-6-luna` +
`deepseek-flash` (рекомендуемый MVP): off-peak `0.07344 + 0.10325 = 0.17669`
USD/30 дней, консервативно по peak `0.07344 + 0.20650 = 0.27994` USD/30 дней.

Верхняя оценка резерва на один вызов из `max_cost`: `gpt-6-luna` —
0.0002742 USD (`2422 * 0.10 + 64 * 0.50`), `deepseek-flash` peak —
0.0008034 USD (`2422 * 0.30 + 64 * 1.20`). За 720 вызовов это 0.19743 USD и
0.57845 USD соответственно, то есть лимит 1 USDT на агента в месяц покрывает
даже консервативный резерв по этому снимку.

### 9.2 Reasoning-режим (отдельно)

Для reasoning-моделей 64 выходных токена обычно недостаточно: reasoning и
финальный JSON делят один лимит вывода, и обрезанный ответ (`finish_reason =
length`) не торгуется, хотя оплачивается. Для оценки ниже взят
`max_output_tokens=512` (например, 400 reasoning + 112 ответа; верхняя
граница выхода). Вход 700 токенов:

| Модель / режим | USD/вызов | USD/30 дней за агента | USD/30 дней за двух агентов* |
|---|---:|---:|---:|
| OpenAI `gpt-6-luna` | 0.00032600 | 0.23472 | 0.46944 |
| OpenAI `gpt-5.6-luna` | 0.00075440 | 0.54317 | 1.08634 |
| OpenAI `gpt-5.4-mini` | 0.00282900 | 2.03688 | 4.07376 |
| OpenAI `gpt-6.1-terra` | 0.00326000 | 2.34720 | 4.69440 |
| OpenAI `gpt-6-sol` | 0.00652000 | 4.69440 | 9.38880 |
| DeepSeek `deepseek-flash`, off-peak | 0.00041220 | 0.29678 | 0.59357 |
| DeepSeek `deepseek-flash`, peak | 0.00082440 | 0.59357 | 1.18714 |
| DeepSeek `deepseek-v4-pro`, off-peak | 0.00147576 | 1.06255 | 2.12509 |
| DeepSeek `deepseek-v4-pro`, peak | 0.00295152 | 2.12509 | 4.25019 |

\* Если оба агента на одной модели. Для пары `gpt-6-luna` с reasoning +
`deepseek-flash` с thinking: off-peak `0.23472 + 0.29678 = 0.53150` USD/30
дней, peak `0.23472 + 0.59357 = 0.82829` USD/30 дней.

Практические выводы:

* самый дешёвый консервативный MVP без reasoning: `gpt-6-luna` +
  `deepseek-flash` с `thinking=disabled`/`reasoning_effort=none` — прогноз
  около **0.15–0.28 USD за 30 дней на пару** (при 720 вызовах на агента);
* даже reasoning-режим на дешёвых моделях укладывается в ~0.5–0.8 USD/30 дней,
  но расходы на выход растут в 2.9–3.2 раза, а риск обрезанного ответа выше;
* `gpt-6-sol`, `gpt-6.1-terra`, `deepseek-v4-pro` и reasoning с `output=512`
  могут выйти за 1 USD на агента за 30 дней, поэтому их месячный лимит нужно
  задавать явно и выше, либо не использовать в MVP;
* экономия: оставить `max_output_tokens=64` для обычного режима; отключить
  reasoning/thinking; использовать `gpt-6-luna` + `deepseek-flash`; не
  увеличивать `ARENA_CANDLES` без необходимости (входные токены — основная
  часть счёта); не делать лишних циклов/повторов; для DeepSeek учитывать
  off-peak-окна и не рассчитывать на кэш-хиты при часовом интервале.

## 10. Рекомендуемая MVP-конфигурация

Консервативный старт (после получения собственных ключей и проверки тарифов):

```dotenv
ARENA_PROVIDER_MODE=real
ARENA_CONFIRM_PAID_LLM=I_UNDERSTAND_PAID_LLM_CALLS
ARENA_EXPERIMENT_ID=llm-mvp-2026-12
ARENA_USD_USDT_RATE=1
ARENA_INITIAL_BALANCE=10
ARENA_INTERVAL_SECONDS=3600
ARENA_CANDLES=24
ARENA_TIMEOUT_SECONDS=12
ARENA_MAX_OUTPUT_TOKENS=64

OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-6-luna
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-flash

ARENA_GPT_DAILY_REQUESTS=24
ARENA_GPT_MONTHLY_USDT=1
ARENA_GPT_INPUT_USD_PER_M=0.10
ARENA_GPT_OUTPUT_USD_PER_M=0.50
ARENA_GPT_CACHED_INPUT_USD_PER_M=0.01
ARENA_GPT_REASONING_EFFORT=none

ARENA_DEEPSEEK_DAILY_REQUESTS=24
ARENA_DEEPSEEK_MONTHLY_USDT=1
ARENA_DEEPSEEK_INPUT_USD_PER_M=0.30
ARENA_DEEPSEEK_OUTPUT_USD_PER_M=1.20
ARENA_DEEPSEEK_CACHED_INPUT_USD_PER_M=0.006
ARENA_DEEPSEEK_THINKING=disabled
```

Ставки DeepSeek выше — консервативный peak-тариф `deepseek-flash` на
26.12.2026; для off-peak можно указать 0.15/0.60/0.003, но тогда фактическая
стоимость peak-вызовов будет недооценена лимитом. Ключи вписываются только
локально в `.env.arena` или окружение; пример в репозитории остаётся с пустыми
ключами и `ARENA_PROVIDER_MODE=stub`.

Команды:

```bash
# 1. Проверка режима заглушек без сети (по умолчанию)
.venv/bin/python -m babla_bot arena
.venv/bin/python -m babla_bot arena --report

# 2. Реальный режим: только PaperExecutor, публичные котировки Bybit
.venv/bin/python -m babla_bot arena --public --once
# 3. Длительный часовой цикл; остановить Ctrl+C/SIGTERM перед отчётом
.venv/bin/python -m babla_bot arena --public
# 4. Отчёт без сети (нужна та же конфигурация, цикл остановлен)
.venv/bin/python -m babla_bot arena --public --report
```

## 11. Действия пользователя перед реальным запуском

1. Создать отдельные API-ключи OpenAI и DeepSeek с минимальными правами
   (только оплата API-запросов; без платёжных/выводных операций), задать
   лимиты/бюджеты в личных кабинетах провайдеров. Не пополнять счета и не
   оплачивать подписки автоматически Arena не умеет и не должен.
2. Скопировать `.env.arena.example` в `.env.arena` (файл игнорируется Git),
   заполнить ключи, модели, новый `ARENA_EXPERIMENT_ID`, актуальные тарифы,
   `ARENA_USD_USDT_RATE` и отдельные дневные/месячные лимиты.
3. Убедиться, что `ARENA_PROVIDER_MODE=real` и подтверждение заданы явно;
   проверить, что endpoint'ы официальные, а модель не `stub-*`.
4. Сначала выполнить один цикл `--public --once` и сверить отчёт:
   `provider_mode=real`, `model`, `inputs/outputs/cached/reasoning`,
   `api_known_usdt`, `unknown_cost_calls=0`, `provider_errors=0`, лимиты не
   превышены. Сверить фактическое списание в кабинете провайдера с расчётом.
5. Только после успешной проверки запускать длительный цикл. При появлении
   `unknown_cost_calls > 0` остановиться, сверить фактический вызов у
   провайдера и не ожидать автоматического повтора: неизвестная стоимость
   блокирует новые вызовы агента до ручной сверки/нового месяца.
6. Для смены модели, провайдера, тарифа или размера окна создавать новый
   `ARENA_EXPERIMENT_ID`, не смешивая с данными заглушек и прошлых моделей.

## 12. Ограничения и риски

* Paper Trading не гарантирует реальных результатов; это исследовательский
  эксперимент, а не инвестиционная рекомендация.
* Тарифы, модели, лимиты и правила провайдеров могут измениться; код
  использует явно заданные пользователем значения, а не автоматическое
  обновление цен. Для DeepSeek используется консервативный единый тариф:
  off-peak может стоить дешевле расчётного, а peak-вызовы при заниженном
  тарифе будут учтены неточно, хотя месячный лимит всё равно остановит
  запросы по расчётной оценке.
* Кэш-хиты не гарантируются; при отсутствии `cached_tokens` вход считается по
  полному тарифу. Длинный контекст OpenAI >272K и дорогие reasoning-уровни
  не используются в рекомендуемом MVP, но при их включении нужны отдельные
  проверка и лимит.
* Таймаут/сбой может привести к фактическому списанию у провайдера при
  неизвестном usage; система не повторяет вызов и блокирует агента до
  сверки. Автоматической сверки/ручного инструмента корректировки стоимости
  нет — это осознанно консервативное ограничение.
* Серверные расходы и налоги Arena не считает; отчёт содержит только
  известные API-расходы и торговый PnL/paper-издержки. Реальные ключи и
  платные вызовы в рамках этой работы не использовались; коммиты не
  создавались.
