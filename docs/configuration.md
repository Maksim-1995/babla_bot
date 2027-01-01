# Конфигурации

| Файл | Назначение и команда | Статус |
| --- | --- | --- |
| `.env` | `paper`, `demo`, `live`, `backtest` через `Settings.from_env`; переменные процесса имеют приоритет | Действующий базовый файл |
| `.env.example` | Образец `.env` | Действующий шаблон |
| `.env.arena` | `arena` без `--env-file`; значения `ARENA_*` берутся из файла, затем перекрываются окружением | Старый эксперимент |
| `.env.arena.example` | Образец Arena | Старый шаблон |
| `.env.llm-demo` | `llm-demo --env-file .env.llm-demo` по умолчанию | Старый одиночный эксперимент |
| `.env.llm-demo.ds`, `.env.llm-demo.gpt` | `llm-demo --env-file ФАЙЛ` | Старые раздельные эксперименты |
| `.env.multi.ds`, `.env.multi.gpt` | `multi-demo --env-file ФАЙЛ` | Основные конфигурации нового эксперимента |
| `.env.multi.example`, `.env.multi.ds.example`, `.env.multi.gpt.example` | Первые два для DeepSeek, третий для GPT через MOZG | По умолчанию stub |
| `docs/llm_demo.env.example`, `docs/llm_demo_gpt.env.example` | Образцы одиночного `llm-demo` для DeepSeek и GPT | Старые шаблоны, частично дублируют multi-demo по ключам |

`llm-demo` и `multi-demo` читают только выбранный файл через `dotenv_values(..., interpolate=False)`; значения процесса не подставляются в этот файл. Исключение: защита Demo дополнительно сравнивает ключи с Live ключами окружения. `arena` использует отдельный `.env.arena` и окружение. Базовые команды вызывают `load_dotenv('.env', override=False)`: приоритет у окружения процесса, затем `.env`, затем значения кода.

Git исключает рабочие `.env` и `.env.*`. Исключения для шаблонов перечислены в `.gitignore`. Docker исключает все эти файлы через `.dockerignore`. Права локальных профилей multi-demo должны быть `600`.

Demo использует отдельные ключи и endpoint `api-demo.bybit.com` с `testnet=False`. Для Live предусмотрена отдельная команда с явным подтверждением.

## Bybit Demo Spot с платными LLM

Скопируйте шаблон своего провайдера в локальный файл с правами `600`. В шаблонах выбран `stub`, подтверждение оплаты пустое. Для обычного цикла multi-demo валидатор требует `real`. Этот режим разрешает платные запросы LLM, биржевой клиент работает в Demo. Для двух агентов нужны разные выделенные Demo-счета, независимые ключи и разные ID экспериментов.

### Общие обязательные параметры real

- `BYBIT_DEMO_API_KEY`, `BYBIT_DEMO_API_SECRET` и `MULTI_EXPECTED_UID`. Укажите положительный десятичный UID без ведущих нулей. При запуске бот сверяет его с ответом Bybit. Ключи Demo должны отличаться от ключей Live и LLM.
- `ARENA_EXPERIMENT_ID` совпадает с `--experiment`, начинается с `demo-` и содержит до 48 символов. Для нового профиля нужен свободный ID. Бот привязывает профиль к коду, настройкам, провайдеру и кошельку.
- `ARENA_PROVIDER_MODE=real`, `ARENA_CONFIRM_PAID_LLM=I_UNDERSTAND_PAID_LLM_CALLS`, `ARENA_USD_USDT_RATE=1`. Курс задаёт количество USDT за один USD для расчёта стоимости. Валидатор требует положительный курс и для MOZG.
- `MULTI_PROMPT=spot-v2-multi`, `BOT_INITIAL_CAPITAL_USDT=10` (допустимо 9.98–10), `MULTI_SYMBOLS` (1–10 уникальных пар с котировкой USDT), `MULTI_REQUESTS=40` (на весь эксперимент, в пределах суточного лимита провайдера). Удалите `ARENA_INTERVAL_SECONDS`.

### DeepSeek

`LLM_DEMO_AGENT=deepseek` выбирает агента явно. Это также значение по умолчанию. Обязательны `DEEPSEEK_API_KEY`, `DEEPSEEK_BASE_URL=https://api.deepseek.com`, `DEEPSEEK_MODEL=deepseek-flash`, `ARENA_DEEPSEEK_DAILY_REQUESTS=40`, `ARENA_DEEPSEEK_MONTHLY_USDT=0.10` и три тарифа в USD за миллион токенов.

| Параметр | Тариф |
| --- | ---: |
| `ARENA_DEEPSEEK_INPUT_USD_PER_M` | 0.30 |
| `ARENA_DEEPSEEK_OUTPUT_USD_PER_M` | 1.20 |
| `ARENA_DEEPSEEK_CACHED_INPUT_USD_PER_M` | 0.006 |

Тарифы взяты из локального профиля `.env.llm-demo.ds`. Шаблон явно задаёт `ARENA_DEEPSEEK_THINKING=disabled` и `ARENA_DEEPSEEK_MAX_OUTPUT_TOKENS=64`. Оставьте reasoning effort пустым или опустите его. Перед вызовом бот резервирует верхнюю оценку стоимости. Месячный лимит действует на ключ с учётом предыдущих расходов.

### GPT через MOZG

Обязательны `LLM_DEMO_AGENT=gpt`, `ARENA_GPT_PROVIDER=mozg`, `MOZG_API_KEY`, `MOZG_BASE_URL=https://api.mozg.world/v1`, `MOZG_MODEL=openai/gpt-6-luna`, `ARENA_GPT_DAILY_REQUESTS=40` и положительный `MULTI_MAX_CREDITS=30`. Профиль явно задаёт `ARENA_GPT_REASONING_EFFORT=none` (также выбирается моделью по умолчанию) и `ARENA_GPT_MAX_OUTPUT_TOKENS=64`.

Бот суммирует фактически указанные MOZG credits за эксперимент. При достижении 30 следующий запрос блокируется. Последний вызов может превысить порог, тогда бот отклонит торговое решение. Для обоих агентов неизвестная стоимость блокирует следующие запросы до сверки. Суточный лимит учитывает другие эксперименты с тем же ключом и более строгие лимиты текущих суток UTC.

### Общие торговые настройки этих профилей

- `MULTI_MINUTES=5` и `MULTI_DECISION_MINUTES=5` задают длительность свечи и период решений. За два часа ожидается около 24 окон по одному пакетному запросу на все пары.
- `MULTI_ENTRIES=6`, `MULTI_ORDERS=12` в сутки, `MULTI_POSITIONS=1`. Защитные выходы имеют приоритет. Список пар и порядок совпадают в шаблонах.
- `MULTI_MIN_TURNOVER=1000000` USDT за 24 часа, `MULTI_MAX_SPREAD_BPS=10` (0.10%), `MULTI_FEE_SOURCE=demo`. Бот сверяет комиссию биржи с профилем.
- Остальные лимиты риска берутся из `Settings`. Загрузчик multi-demo использует из `BOT_*` только `BOT_INITIAL_CAPITAL_USDT`. Для окна истории действует `ARENA_CANDLES` от 2 до 100, по умолчанию 24.

`--inspect-demo` проверяет кошелёк и рынок в режиме защиты. Полная проверка платного профиля использует `multi_demo.configure(env, experiment, protect=False)`, включая проверки `llm_demo.configure` и `arena.Config`. Для параллельной работы запустите каждый процесс в отдельном терминале. По истечении времени проверьте остатки и открытые позиции через `--report`. Таймер завершает контроль позиции, автоматическое закрытие по таймеру отсутствует.
