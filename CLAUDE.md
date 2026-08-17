# tradingbot — архитектура и команды

Автоматизированный торговый бот: Bybit, USDT Perpetual, плечо 1x, BTC/USDT, 1h.
Полный пайплайн: загрузка данных → бэктест → walk-forward валидация → отчёт →
dry-run → live. Стартовый капитал для расчётов: 10000 USDT.

## Стек

- Python 3.12, менеджер зависимостей — `uv`. Весь Python-тулинг живёт внутри
  **WSL2 (Ubuntu 24.04)**, Windows-python не используется.
- Биржа: `pybit` (официальный SDK). Загрузка истории (`data pull`) использует
  только публичный kline-эндпоинт — API-ключи для неё не нужны.
- Хранилище истории: Parquet (`data/raw/`). Хранилище сделок/позиций: SQLite
  (`db/tradingbot.sqlite3`, схема в `db/schema.sql`).
- CLI: `typer` (`src/tradingbot/cli.py`), команды сгруппированы по доменам
  (`tradingbot data ...`, далее `backtest`, `validate`, `report`, `dry-run`, `live`).
- Контейнеризация: Docker + docker-compose (Docker Desktop, WSL2-бэкенд).
- Тесты/качество: pytest, mypy, ruff, pre-commit.

## Окружение

- WSL2 + Ubuntu 24.04 установлены, Python 3.12.3 внутри дистрибутива.
- Docker Desktop установлен и работает с WSL2-бэкендом.
- GitHub CLI (`gh`) авторизован, репозиторий приватный.
- Все команды разработки выполняются из WSL:
  ```bash
  wsl -d Ubuntu-24.04
  cd /mnt/c/botForTrade
  make install
  ```

## Команды (Makefile)

| Команда | Что делает |
|---|---|
| `make install` | `uv sync` — установить зависимости |
| `make data` | `tradingbot data pull` — дозагрузить историю OHLCV + отчёт о качестве данных |
| `make init-db` | создать/актуализировать схему SQLite |
| `make backtest` | `tradingbot backtest run` — бэктест с риск-менеджментом (`config/risk.yaml`) + HTML-отчёт. `--no-risk` — старое поведение Фаз 2-3 (вся equity, без стопа), для сравнения |
| `make validate` | `tradingbot validate run` — walk-forward + sensitivity + Monte Carlo, вердикт PASS/FAIL. **Долго (~13 мин на полной истории BTC)** — гоняет сотни бэктестов по сетке параметров |
| `make dry-run` | `tradingbot live run` — живой цикл на paper-брокере (безопасно, ключи не нужны). `--live` — реальные ордера, требует BYBIT_API_KEY/SECRET в `.env`, `dry_run: false` в `config/execution.yaml` И подтверждения в консоли |
| `make report` | `tradingbot report daily` — сделки/PnL за сегодня, отклонение от бэктест-бейзлайна, дублируется в Telegram (если настроен) |
| `make healthcheck` | `tradingbot ops healthcheck` — жив ли live-цикл (свежий heartbeat в БД), код возврата 0/1 |
| `make lint` | `ruff check` |
| `make typecheck` | `mypy` |
| `make test` | `pytest` |
| `make fmt` | автоформатирование (`ruff format` + `ruff check --fix`) |
| `make precommit` | прогнать все pre-commit хуки |

## Архитектура (`src/tradingbot/`)

```
config.py          # pydantic-модели конфигов (config/*.yaml), никаких магических чисел в коде
data/
  interval.py       # маппинг таймфреймов на Bybit-интервалы и timedelta
  loader.py          # инкрементальная докачка OHLCV, дедуп по open_time, protocol KlineClient для тестов
  validator.py        # DataQualityReport: гэпы, дубликаты, нулевой объём, аномальные свечи
  storage.py            # parquet read/write, инициализация SQLite-схемы
  report.py              # HTML-рендер отчёта о качестве данных
backtest/
  engine.py             # событийный движок: SignalGenerator protocol, сигнал на баре i → исполнение по open(i+1)
  metrics.py             # total return, CAGR, Sharpe, Sortino, max DD(+длительность), PF, win rate, expectancy;
                          # sanity_warnings() — Sharpe>3 / DD<5% считается багом (см. жёсткие правила)
  lookahead_check.py      # find_lookahead_bias(): сравнение сигналов на полном df и на урезанных срезах
  report.py                # HTML-отчёт бэктеста (plotly): equity curve, drawdown, PnL-гистограмма, сделки на цене
strategy/
  base.py                   # Strategy(ABC): indicators/entry_signals/exit_signals -> generate(df, i)
                             # чистая функция от (df, i), sticky-позиция кэшируется по id(df) —
                             # безопасно и для движка, и для find_lookahead_bias (см. докстринг класса)
  ema_cross.py                # референсная стратегия: EMA(fast)/EMA(slow) кроссовер + трендовый
                               # фильтр EMA(trend_filter); 3 параметра, без стопов/сайзинга (это risk/, Фаза 5)
  donchian_breakout.py         # пробой Donchian-канала + режим-фильтр (EMA200/ADX/ATR%) + структурный
                                # выход (EMA50xEMA200); симметрично long/short (Perpetual, не спот —
                                # адаптация внешней спецификации). Свой ATR-стоп через stop_distance()
                                # вместо фиксированного risk.yaml — см. Strategy.stop_distance ниже.
                                # Частичный тейк/безубыток/chandelier-трейлинг/тайм-стоп/пирамидинг из
                                # исходной спецификации НЕ реализованы — двиг бэктеста и брокеры считают
                                # позицию неделимым блоком, это отдельное расширение, не сделано.
  registry.py                   # load_strategy(path) -> (Strategy, warmup_bars): диспетчер по name: в
                                 # YAML стратегии. Использует `backtest run`; `validate run`/`live run`
                                 # пока жёстко на ema_cross (walk-forward и Telegram-панель настроек
                                 # агента завязаны на EmaCrossParams) — не обобщены на любую стратегию.
validation/
  param_grid.py                # 2D-сетка fast/slow_period вокруг базовых параметров (±10/20%,
                                # trend_filter_period фиксирован) — общее пространство поиска
                                # для sensitivity И для in-sample оптимизации в walk-forward
  sensitivity.py                 # прогон по сетке, heatmap Sharpe, эвристика переобучения
                                  # (результат живёт только в узкой точке параметров)
  walk_forward.py                  # train(12мес)→test(3мес)→сдвиг; на train — перебор сетки по
                                    # Sharpe, test строго out-of-sample; сшитая компаундящаяся
                                    # OOS equity curve по всем окнам (см. докстринг run_walk_forward)
  monte_carlo.py                     # перемешивание порядка реализованных сделок, распределение max DD
  verdict.py                          # PASS/FAIL по порогам (сделок≥300, Sharpe>1.0, DD<20%, PF>1.3) —
                                       # применяется к сшитому OOS walk-forward, не к бэктесту на всей истории
  holdout.py                           # split_holdout(): отрезает последние N месяцев ДО walk-forward/
                                        # sensitivity — финальный период, который не видит подбор параметров
  report.py                             # HTML-отчёт: таблица по окнам, OOS equity, heatmap, MC-гистограмма
risk/
  config.py                              # RiskConfig (config/risk.yaml): risk_per_trade_pct, stop_loss_pct,
                                          # daily_loss_limit_pct, max_drawdown_kill_switch_pct,
                                          # max_concurrent_positions, max_exposure_per_symbol_pct
  manager.py                              # RiskManager: сайзинг от риска (qty = risk_amount/stop_distance),
                                           # kill-switch по просадке от пика (необратим в рамках прогона —
                                           # нужен новый RiskManager, т.е. "ручной перезапуск"), дневной лимит
                                           # убытка (сбрасывается по календарному дню). Стратегия не знает
                                           # про размер позиции/стопы — это принципиально отдельно от strategy/.
                                           # plan_position() принимает опциональный stop_distance (ценовые
                                           # единицы) от Strategy.stop_distance() — переопределяет
                                           # фиксированный stop_loss_pct для стратегий с адаптивным стопом
                                           # (например ATR-based у DonchianBreakoutStrategy); без него —
                                           # прежнее поведение, обратная совместимость.
  risk_backtest.py                          # run_risk_managed_backtest(): тот же движок N->open(N+1), но
                                             # сайзинг/стоп через RiskManager; стоп проверяется каждый бар по
                                             # high/low, включая гэп через уровень и тот же бар, что и вход
execution/
  broker.py                                  # Protocol Broker (place_order/get_position/get_equity) —
                                              # единый интерфейс для paper и real
  paper_broker.py                             # PaperBroker: идемпотентность и позиция живут в SQLite
                                               # (orders/trades/positions — переживают рестарт процесса),
                                               # филл симулируется по reference_price+slippage+fee
  bybit_broker.py                              # BybitBroker: orderLinkId=client_order_id, свой ретрай с
                                                # экспоненциальным backoff поверх встроенного в pybit; при
                                                # любой ошибке публикации ордера сверяется реальный статус
                                                # по orderLinkId, а не гадание по тексту ошибки. НЕ проверен
                                                # вживую (нет API-ключей) — см. TODO.md. Опциональный
                                                # db_path (Фаза 8) — best-effort лог в trades ТОЛЬКО для
                                                # экрана истории в Telegram, не источник истины для equity
  broker_switch.py                              # BrokerSwitch (Фаза 8): переключение paper/live в
                                                 # рантайме по кнопке из Telegram вместо выбора брокера
                                                 # один раз при старте процесса; структурно совместим с
                                                 # Broker (делегирует place_order/get_position/get_equity
                                                 # активному брокеру) — передаётся как обычный broker всюду.
                                                 # switch_to_live() блокируется, если в paper открыта
                                                 # позиция, и сверяет реальную позицию с локальной БД
                                                 # (reconciliation.py) перед переключением
  agent_settings.py                              # AgentSettings (Фаза 8): периоды EMA, риск/стоп %,
                                                  # лимит капитала агента ($), пресет длительности сделки —
                                                  # всё, что редактируется из Telegram без рестарта
                                                  # процесса (SQLite agent_settings, одна UPSERT-строка).
                                                  # daily_loss_limit_pct/max_drawdown_kill_switch_pct сюда
                                                  # намеренно не входят — редактируются только в
                                                  # config/risk.yaml (см. жёсткие правила проекта)
  reconciliation.py                             # reconcile_positions(): сверка биржа vs локальная БД при
                                                 # старте; расхождение — сигнал не торговать
  ws_client.py                                   # ReconnectingStream: реконнект с экспоненциальным backoff
                                                  # (сбрасывается после удачного получения сообщений),
                                                  # детект залипшего стрима по heartbeat-таймауту
  live_trader.py                                  # run_decision_cycle(): сигнал -> RiskManager -> Broker,
                                                   # детерминированный client_order_id (symbol+время бара)
                                                   # для идемпотентности при рестарте на том же баре; halt
                                                   # (kill-switch/дневной лимит) форсирует закрытие позиции
                                                   # даже если сигнал стратегии не поменялся. capital_limit
                                                   # (Фаза 8) урезает equity только для расчёта размера
                                                   # позиции — kill-switch/дневной лимит всегда считаются от
                                                   # реальной equity счёта (иначе ложное срабатывание из-за
                                                   # рассинхронизации масштабов с peak_equity). duration-
                                                   # таймаут сделки — через position_timers (SQLite).
                                                   # run_live_loop(): REST-поллинг (не WS) закрытых свечей —
                                                   # часовой бар не требует WS для корректности решений;
                                                   # опциональный get_agent_settings (Фаза 8) на каждой
                                                   # новой свече пересобирает EmaCrossStrategy и подменяет
                                                   # risk_per_trade_pct/stop_loss_pct у risk_manager
ops/
  logging_setup.py                         # JSON-логгер: одна строка на событие
                                            # (decision/reconciliation/алерты), stdout + файл
  heartbeat.py                              # heartbeats (SQLite, одна UPSERT-строка): пишется
                                             # на каждой итерации опроса, не только при новом
                                             # решении — сигнал healthcheck "процесс жив"
  config.py                                  # TelegramConfig (config/telegram.yaml)
  telegram.py                                 # HttpTelegramClient поверх urllib (без новой
                                               # зависимости), TelegramNotifier (алерты,
                                               # дедупликация повторов), TradingState +
                                               # TelegramCommandListener (/status /positions
                                               # /pnl /stop /start, long-polling в потоке,
                                               # реагирует только на свой chat_id; /stop —
                                               # пауза новых входов, НЕ форс-закрытие позиции
                                               # и НЕ остановка процесса). Фаза 8: инлайн-
                                               # кнопки (callback_query) поверх тех же команд —
                                               # render_main_menu/render_strategy_menu/
                                               # render_pair_menu/render_history_menu/
                                               # render_live_confirmation; Демо/Реал через
                                               # BrokerSwitch с подтверждением кнопкой
  trade_history.py                             # recent_trades()/session_summary() (Фаза 8) —
                                                # экран истории сделок в Telegram, читает
                                                # trades (paper — источник истины, live —
                                                # best-effort лог из bybit_broker.py)
  pnl.py                                       # PnL по изменению equity_snapshots
                                                # (mark-to-market) — работает для live тоже,
                                                # в отличие от сумм по trades (BybitBroker не
                                                # пишет сделки в локальную SQLite, Фаза 6)
  baseline.py                                   # снимок метрик бэктеста в reports/
                                                 # backtest_baseline_{symbol}_{timeframe}.json,
                                                 # пишется `backtest run`, единственное
                                                 # исключение из reports/* в .gitignore
  daily_report.py                                # сделки/PnL за день + грубое отклонение от
                                                  # ожидания из CAGR бэктеста (не строгая
                                                  # статистика на один день)
  regression.py                                   # сравнение свежего бэктеста с committed
                                                   # baseline для daily.yml, щедрый допуск —
                                                   # smoke-тест пайплайна, не строгий тест
cli.py                    # единая точка входа (tradingbot ...)
```

`SignalGenerator` (`backtest/engine.py`) — протокол стратегии (`generate(df, i) -> "long"|"short"|"flat"`),
получает весь df целиком ради дешёвых векторизованных индикаторов; обязан использовать
только `df.iloc[: i + 1]`. `Strategy` (`strategy/base.py`) реализует этот протокол: подклассы
переопределяют `indicators`/`entry_signals`/`exit_signals` векторно на весь df, а базовый класс
одним проходом (numpy-массивы, не построчный pandas `.iat[]` — иначе на 50k+ барах ощутимо
медленнее) собирает из них sticky-позицию и кэширует по `id(df)`.

## Жёсткие правила проекта

- Никаких сетевых вызовов в юнит-тестах — только фейковые/мок-клиенты
  (см. `FakeKlineClient` в `tests/unit/data/test_loader.py`).
- Параметры стратегий и рисков — только из YAML-конфигов (`config/`), не в коде.
- API-ключи только из `.env` (см. `.env.example`), никогда не логировать и не коммитить.
- `dry_run` по умолчанию `true`; live включается тремя независимыми предохранителями:
  явный флаг `--live`, `dry_run: false` в `config/execution.yaml`, и подтверждение —
  в консоли (набрать символ инструмента), если Telegram выключен, или кнопкой
  "Да, торгую реальными деньгами" в Telegram (Фаза 8, `execution/broker_switch.py`),
  если включён — тогда переключение paper/live доступно в любой момент, не только при
  старте. Реализовано в `cli.py::live_run`.
- Из Telegram (Фаза 8) редактируются только периоды EMA, риск/стоп %, лимит капитала
  агента, пресет длительности сделки (`execution/agent_settings.py`).
  `daily_loss_limit_pct`/`max_drawdown_kill_switch_pct` — только через
  `config/risk.yaml`, никогда из чата (случайное нажатие не должно отключать
  предохранители от слива депозита).
- Плечо по умолчанию отключено (сейчас 1x). Никаких мартингейлов/усреднения без стопа.
- Sharpe > 3 или просадка < 5% на бэктесте — считать багом, искать ошибку.

## Статус по фазам

- [x] Фаза 0 — вопросы, стек, структура согласованы.
- [x] Фаза 1 — каркас, загрузчик данных, валидатор качества, SQLite-схема, CI (лог: `TODO.md`).
- [x] Фаза 2 — движок бэктеста (событийный, N→N+1), метрики, детектор look-ahead bias, HTML-отчёт.
- [x] Фаза 3 — базовый класс Strategy, референсная EMA-crossover стратегия, CLI `backtest run`.
- [x] Фаза 4 — walk-forward, sensitivity, Monte Carlo, вердикт PASS/FAIL (CLI `validate run`).
- [x] Фаза 5 — риск-менеджмент: сайзинг от риска, стоп-лосс, дневной лимит, kill-switch.
- [x] Фаза 6 — исполнение и live: paper/real брокер, идемпотентные ордера, реконнект WS,
      сверка при старте, dry_run по умолчанию. BybitBroker не проверен вживую (нет ключей).
- [x] Фаза 7 — эксплуатация: структурные JSON-логи, Telegram-бот (алерты + команды
      /status /positions /pnl /stop /start, проверено вживую с реальным токеном),
      heartbeat/healthcheck, ежедневный автоотчёт, systemd + скрипт деплоя на VPS
      (не проверен вживую — нет арендованного VPS), `daily.yml` регрессионный CI.
- [x] Фаза 8 — Telegram-панель управления агентом: инлайн-кнопки поверх существующих
      команд (главный экран, настройки стратегии, пара, история сделок), лимит
      капитала агента и таймаут длительности сделки (`execution/agent_settings.py`),
      переключение paper/live в рантайме с подтверждением (`execution/broker_switch.py`).
      Никакой новой торговой логики/стратегий/ИИ-агента/TradingView/бинарных опционов —
      осознанно вне скоупа по итогам опроса. Проверено paper-режимом на реальных данных
      (`tradingbot live run --max-iterations 1`); переключение на реальный Bybit-счёт
      не проверено вживую (наследует ограничение Фазы 6 — нет API-ключей).

Подробный чеклист — в `TODO.md`.
