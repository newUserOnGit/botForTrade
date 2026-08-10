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
| `make lint` | `ruff check` |
| `make typecheck` | `mypy` |
| `make test` | `pytest` |
| `make fmt` | автоформатирование (`ruff format` + `ruff check --fix`) |
| `make precommit` | прогнать все pre-commit хуки |

Дальнейшие фазы добавят `make backtest`, `make validate`, `make report`,
`make dry-run`, `make live` (live — только с явным флагом и подтверждением).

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
cli.py                    # единая точка входа (tradingbot ...)
```

`SignalGenerator` — протокол стратегии (`generate(df, i) -> "long"|"short"|"flat"`), получает
весь df целиком ради дешёвых векторизованных индикаторов; обязан использовать только
`df.iloc[: i + 1]`. Это единственная связка с будущей Фазой 3 — конкретных стратегий
(индикаторы/entry/exit, YAML-конфиги) в Фазе 2 намеренно ещё нет, поэтому `make backtest` /
CLI-команда `tradingbot backtest` появятся вместе с первой реальной стратегией.

Будущие фазы (ещё не реализованы):
`strategy/` (базовый класс + референсная стратегия),
`validation/` (walk-forward, sensitivity, Monte Carlo),
`risk/` (позиционный сайзинг, стопы, дневной лимит, kill-switch — отдельно от strategy),
`execution/` (paper/real брокер на pybit, идемпотентные ордера, реконнект WS, сверка при старте),
`ops/` (Telegram-бот, structured logging, healthcheck).

## Жёсткие правила проекта

- Никаких сетевых вызовов в юнит-тестах — только фейковые/мок-клиенты
  (см. `FakeKlineClient` в `tests/unit/data/test_loader.py`).
- Параметры стратегий и рисков — только из YAML-конфигов (`config/`), не в коде.
- API-ключи только из `.env` (см. `.env.example`), никогда не логировать и не коммитить.
- `dry_run` по умолчанию `true`; live включается только явным флагом и
  подтверждением в консоли (реализуется в Фазе 6).
- Плечо по умолчанию отключено (сейчас 1x). Никаких мартингейлов/усреднения без стопа.
- Sharpe > 3 или просадка < 5% на бэктесте — считать багом, искать ошибку.

## Статус по фазам

- [x] Фаза 0 — вопросы, стек, структура согласованы.
- [x] Фаза 1 — каркас, загрузчик данных, валидатор качества, SQLite-схема, CI (лог: `TODO.md`).
- [x] Фаза 2 — движок бэктеста (событийный, N→N+1), метрики, детектор look-ahead bias, HTML-отчёт.
- [ ] Фаза 3 — стратегия.
- [ ] Фаза 4 — walk-forward / sensitivity / Monte Carlo.
- [ ] Фаза 5 — риск-менеджмент.
- [ ] Фаза 6 — исполнение и live.
- [ ] Фаза 7 — эксплуатация (Telegram, деплой, регрессионный CI).

Подробный чеклист — в `TODO.md`.
