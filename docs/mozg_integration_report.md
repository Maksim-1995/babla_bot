# Интеграция MOZG API в AI Trading Arena

Дата проверки официальной документации: **27.12.2026**.
Реальные ключи MOZG/Bybit, платные запросы и реальные сделки при разработке и
тестировании **не использовались**. Все проверки HTTP выполнены через
локальный `httpx2.MockTransport`, сеть в тестах запрещена.

## 1. Итог и границы изменений

Добавлен третий совместимый провайдер адаптера `arena_ai.Provider` — `mozg`.
В новом эксперименте используются два агента:

* `gpt` — GPT-6 Luna через MOZG (`openai/gpt-6-luna`);
* `deepseek` — DeepSeek Flash через официальный DeepSeek API (`deepseek-flash`),
  интеграция DeepSeek и её контракт не менялись.

Соблюдены ограничения:

* Arena остаётся **Paper Trading**: исполняет только `PaperExecutor`,
  приватные Bybit-запросы, Live Trading и реальные ордера недоступны;
* по умолчанию остаётся `ARENA_PROVIDER_MODE=stub`, сеть и платные вызовы
  выключены даже при наличии ключей;
* `ARENA_PROVIDER_MODE=real` по-прежнему требует явного подтверждения
  `ARENA_CONFIRM_PAID_LLM=I_UNDERSTAND_PAID_LLM_CALLS` и нового
  `ARENA_EXPERIMENT_ID` (не `trial1`);
* торговое ядро, стратегия EMA, риск-лимиты, размер капитала, стопы,
  `PaperExecutor`, схема заявок и существующие лимиты числа запросов не
  менялись;
* новый торговый агент не добавлялся;
* тарифы и лимиты прямого OpenAI API для MOZG не используются; кредиты MOZG
  не переводятся в USD/USDT;
* старый эксперимент `data/arena/llm-mvp-2026-12` не удалялся и не
  перезаписывался: в нём сохранены запуск GPT с `provider:401` и успешный
  `HOLD` DeepSeek. Для смены провайдера подготовлен новый идентификатор
  эксперимента `mozg-mvp-2026-12` в `.env.arena.example`.

## 2. Официальные материалы MOZG

Источники:

* <https://mozg.world/docs/>
* <https://mozg.world/docs/api/> (OpenAPI-схема страницы)

Подтверждено по документации:

* базовый URL для OpenAI SDK — `https://api.mozg.world/v1`;
* `POST /v1/chat/completions` совместим с OpenAI Chat Completions, работает
  официальный OpenAI SDK при замене `base_url`;
* поддерживаются `max_tokens`, `response_format` (`json_object` и
  `json_schema`) и `reasoning_effort` (`none`, `low`, `medium`, `high`, `max`);
* `reasoning_effort` действует у моделей с непустым списком `efforts` в
  `GET /v1/models`;
* ответ несёт заголовок `X-Request-Id`;
* ошибки: `401 invalid_api_key`, `402 subscription_required /
  insufficient_package / key_spend_limit`, `403 model_not_in_plan /
  insufficient_scope / service_blocked`, `429 rate_limited /
  concurrency_limited / daily_cap / upstream_rate_limited`, `502/503/504` и
  прочие 5xx;
* кредиты списываются из пакета подписки; перед вызовом резерв считается по
  `max_tokens`, при нехватке кредитов возвращается `402` без списания;
* лимит трат ключа в кредитах задаётся в кабинете MOZG на стороне ключа;
* `GET /v1/models` возвращает `supported_endpoints`, `max_output_tokens`,
  `efforts` и `default_effort` конкретной модели.

Endpoint MOZG добавлен в строгий allowlist: разрешён только
`https://api.mozg.world/v1` (HTTPS, без логина/пароля, query, fragment,
редиректов и поддоменов).

## 3. Конфигурация

Новые параметры:

```dotenv
ARENA_GPT_PROVIDER=mozg
MOZG_API_KEY=
MOZG_BASE_URL=https://api.mozg.world/v1
MOZG_MODEL=openai/gpt-6-luna
ARENA_GPT_DAILY_REQUESTS=24
ARENA_GPT_MAX_OUTPUT_TOKENS=64
ARENA_GPT_REASONING_EFFORT=none
```

Для `ARENA_GPT_PROVIDER=mozg` не требуются и не используются
`OPENAI_API_KEY/MODEL/BASE_URL` и тарифы `ARENA_GPT_*_USD_PER_M`,
`ARENA_GPT_MONTHLY_USDT`. Если эти старые параметры остались в локальном
`.env.arena`, они игнорируются для MOZG. DeepSeek по-прежнему требует свои
`DEEPSEEK_*`, `ARENA_DEEPSEEK_*` и `ARENA_USD_USDT_RATE` для пересчёта USD в
USDT. `ARENA_GPT_PROVIDER=openai` сохранён для совместимости со старым
экспериментом.

`run()` подхватывает из `.env.arena` и окружения процесса префиксы `ARENA_`,
`OPENAI_`, `DEEPSEEK_` и `MOZG_`; общий `.env` торгового бота не читается.
Секреты не выводятся в `repr`, отчёты, БД и логи: `Provider.key` имеет
`repr=False`, исключения сворачиваются до `provider:<HTTP-код>` или имени типа.

## 4. Адаптер MOZG и контракт решения

Для `mozg` используется официальный OpenAI SDK (`AsyncOpenAI`) с
`max_retries=0`, заданным таймаутом и `httpx2.AsyncClient(trust_env=False)`.
Запрос идёт на `/v1/chat/completions`:

* `model` — из `MOZG_MODEL` (по умолчанию `openai/gpt-6-luna`);
* `max_tokens=64` (или `ARENA_GPT_MAX_OUTPUT_TOKENS`);
* `response_format={"type":"json_object"}`;
* `reasoning_effort=none` для первого эксперимента (если задан и совместим);
* без `stream`, `tools` и `thinking` (это параметр DeepSeek).

Совместимость параметров проверяется до отправки: допустимые значения
`reasoning_effort` ограничены списком MOZG (`none/low/medium/high/max`), для
`openai/gpt-6-luna` закреплён профиль Chat Completions с `max_tokens=64`,
`json_object` и `none`; для другой модели оператор должен сверить `efforts`,
`max_output_tokens` и `supported_endpoints` через `GET /v1/models` (если
параметр не поддержан, API вернёт 400 и повторного запроса не будет).
Контракт ответа не изменился: принимается только `finish_reason=stop` и
строгий JSON ровно с одним полем `action` = `BUY`, `SELL` или `HOLD`.
Невалидный ответ, лишние поля, `finish_reason=length`, таймаут или ошибка
провайдера не приводят к сделке.

Ошибки `401/402/403/429/5xx` обрабатываются как `provider:<status>` без
повторов; сбой MOZG не блокирует DeepSeek в том же цикле. Таймаут цикла
отменяет ожидание, но запись остаётся с неизвестной стоимостью. Защитные стопы,
проверка позиции после ответа и запрет повторного вызова по той же свече
сохранены.

## 5. Учёт usage, модели, X-Request-Id и кредитов MOZG

В таблицу `decisions` добавлены nullable-поля (с автоматической миграцией
старых БД без изменения существующих строк):

* `response_model` — модель из ответа;
* `request_id` — `X-Request-Id` (в том числе у HTTP-ошибок, если SDK его
  сохранил);
* `provider_data` — JSON дополнительных полей объекта `mozg`;
* `credits_spent` — значение `mozg.credits_spent` как строка Decimal;
* `credits_rounded` — `1`, если значение взято из `mozg.credits_spent`
  (округление вверх), иначе `NULL`.

Правила:

* usage по-прежнему сохраняет `prompt_tokens`/`completion_tokens`,
  `cached_tokens`, `reasoning_tokens`; противоречивый usage не считается
  нулевым;
* `mozg.credits_spent` извлекается из дополнительных полей ответа SDK
  (`model_extra`/атрибут `mozg`), проверяется на конечное неотрицательное
  число; отсутствие, `null`, отрицательное или нечисловое значение дают
  `credits_spent IS NULL`;
* по информации поддержки MOZG поле `mozg.credits_spent` округляется вверх,
  поэтому оно **не** трактуется как точное списание: в БД ставится
  `credits_rounded=1`, в тарифе-снимке — `credits_reported="rounded_up"`, в
  отчёте — `credits_rounded_up=true` и имя
  `credits_spent_reported_ceil`;
* отдельный учёт кредитов не использует USD-тарифы OpenAI и не выполняет
  перевод в USD/USDT: `tariff_currency="credits"`, `api_known_usdt=null`,
  `after_known_usdt=null`, в `tariff` нет курса и цены за токены;
* при отсутствии или ошибке кредитов `unknown_credits_calls` > 0,
  `unknown_cost_calls` > 0, сумма кредитов в отчёте равна `null` (не нулю), а
  новые запросы этого агента блокируются до конца месяца UTC с причиной
  `unknown credits`;
* локальная оценка резерва кредитов не выдумывается: резерв выполняет MOZG
  на сервере по `max_tokens`; для контроля расходов используется отдельный
  MOZG-ключ с серверным лимитом кредитов/суток/месяца и существующий
  `ARENA_GPT_DAILY_REQUESTS`.

## 6. Тесты и проверки

Добавлен `tests/test_arena_mozg.py` (34 теста) с `httpx2.MockTransport`.
Покрыто:

* корректный `base_url` и путь `/v1/chat/completions`, заголовок
  `Authorization`, allowlist официального endpoint и отказ произвольным URL;
* выбор модели (`openai/gpt-6-luna`, переопределение `MOZG_MODEL`),
  `max_tokens=64`, `response_format=json_object`, `reasoning_effort=none`,
  отказ недопустимого `reasoning_effort`;
* сохранение usage, модели ответа, `X-Request-Id`, `mozg`-дополнительных
  данных и `mozg.credits_spent` с признаком округления вверх;
* отсутствие/некорректность кредитов: `unknown_credits_calls`, `credits=null`,
  блокировка следующего запроса без повтора;
* HTTP `401`, `402`, `403`, `429`, `500`, `502`, `503`: ровно один запрос,
  `provider_errors`, второй агент продолжает работу;
* отсутствие повторных запросов после ошибки/таймаута, дневной лимит до
  запроса, отсутствие утечки ключей и тела ошибки в отчёте/логах;
* сохранение DeepSeek-контракта (`max_tokens`, `json_object`, `thinking`);
* изоляция Paper Trading (`BybitClient("paper")`, только `PaperExecutor`),
  подхват `MOZG_*` из окружения и запрет смешивания с БД заглушек.

Результаты проверок:

* `.venv/bin/python -m pytest` — **254 passed** (было 220, добавлено 34);
* `git diff --check` — замечаний нет;
* реальные запросы к MOZG/DeepSeek/OpenAI и ключи Bybit не использовались.

## 7. Ограничения

* В опубликованной статической OpenAPI-схеме `/docs/api/` объект `mozg`
  (`mozg.credits_spent`) не описан; поле обрабатывается как дополнительное
  поле ответа OpenAI SDK по информации поддержки. Если MOZG изменит формат
  поля, стоимость станет `unknown`, а не нулевой.
* `mozg.credits_spent` по информации поддержки округлено вверх; точное
  дробное списание через API не подтверждено и не восстанавливается.
* Кредиты MOZG нельзя сравнивать с USD/USDT или тарифами прямого OpenAI;
  месячный денежный лимит для MOZG локально не применяется, ограничение
  расходов — на стороне отдельного ключа MOZG.
* Фактическая поддержка `reasoning_effort`/`max_output_tokens` конкретной
  модели проверяется через `GET /v1/models`; при несовместимости MOZG вернёт
  400, повторного запроса не будет.
* Paper Trading, stub и локальный MockTransport не гарантируют реальные
  результаты и не заменяют проверку фактического списания в кабинете MOZG.
* Live Trading в Arena не добавлен; реальные ордера запрещены.

## 8. Команды запуска

Проверка заглушек без сети:

```bash
.venv/bin/python -m babla_bot arena
.venv/bin/python -m babla_bot arena --report
```

Подготовка нового эксперимента (старый `.env.arena` и БД
`data/arena/llm-mvp-2026-12` сохраняются; новый `ARENA_EXPERIMENT_ID` обязателен):

```bash
cp -n .env.arena.example .env.arena.mozg
# Заполните локально MOZG_API_KEY (отдельный ключ с серверным лимитом
# кредитов), DEEPSEEK_API_KEY и параметры DeepSeek. Не коммитьте ключи.
# Для запуска Arena параметры должны быть в .env.arena или окружении процесса:
# ARENA_PROVIDER_MODE=real
# ARENA_CONFIRM_PAID_LLM=I_UNDERSTAND_PAID_LLM_CALLS
# ARENA_EXPERIMENT_ID=mozg-mvp-2026-12
# ARENA_GPT_PROVIDER=mozg
# MOZG_BASE_URL=https://api.mozg.world/v1
# MOZG_MODEL=openai/gpt-6-luna
# ARENA_GPT_DAILY_REQUESTS=24
# ARENA_GPT_MAX_OUTPUT_TOKENS=64
# ARENA_GPT_REASONING_EFFORT=none
```

Перед платным запуском пользователь отдельно проверяет доступные модели и
`efforts` своим ключом:

```bash
curl -s https://api.mozg.world/v1/models -H "Authorization: Bearer $MOZG_API_KEY"
```

Один цикл Paper Trading с публичными котировками Bybit и PaperExecutor:

```bash
.venv/bin/python -m babla_bot arena --public --once
```

Длительный цикл и отчёт без сети (остановить Ctrl+C/SIGTERM перед отчётом):

```bash
.venv/bin/python -m babla_bot arena --public
.venv/bin/python -m babla_bot arena --public --report
```

После первого платного цикла проверить в отчёте `provider="MOZG"`,
`model="openai/gpt-6-luna"`, `response_model`, `last_request_id`,
`inputs/outputs`, `credits_spent_reported_ceil`, `credits_rounded_up=true`,
`unknown_credits_calls=0`, `provider_errors=0`, а фактическое списание сверить
в кабинете MOZG (с учётом округления вверх).
