CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    client_order_id TEXT NOT NULL UNIQUE,
    exchange_order_id TEXT,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
    qty REAL NOT NULL,
    entry_price REAL,
    exit_price REAL,
    stop_loss REAL,
    opened_at TEXT NOT NULL,
    closed_at TEXT,
    pnl REAL,
    fee REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL CHECK (status IN ('open', 'closed', 'cancelled', 'rejected')),
    strategy TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('backtest', 'paper', 'live')),
    reason TEXT
);

CREATE TABLE IF NOT EXISTS positions (
    symbol TEXT PRIMARY KEY,
    side TEXT NOT NULL CHECK (side IN ('long', 'short', 'flat')),
    qty REAL NOT NULL,
    entry_price REAL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS equity_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    equity REAL NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('backtest', 'paper', 'live'))
);

CREATE INDEX IF NOT EXISTS idx_trades_opened_at ON trades (opened_at);
CREATE INDEX IF NOT EXISTS idx_equity_ts ON equity_snapshots (ts);

-- Реестр отдельных ордеров (не round-trip сделок) — источник истины для идемпотентности.
-- trades.client_order_id — это ордер на ОТКРЫТИЕ; ордер на закрытие получает свой
-- собственный client_order_id и тоже должен быть безопасен для повторной отправки
-- (сетевой таймаут, рестарт процесса на том же баре) — для этого и нужна эта таблица.
-- Единственная строка (id=1, UPSERT), обновляется на каждой итерации live-цикла
-- (paper и live одинаково, в отличие от equity_snapshots) — источник для healthcheck.
CREATE TABLE IF NOT EXISTS heartbeats (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    ts TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('paper', 'live')),
    iteration INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    client_order_id TEXT PRIMARY KEY,
    exchange_order_id TEXT,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
    qty REAL NOT NULL,
    purpose TEXT NOT NULL CHECK (purpose IN ('open', 'close')),
    status TEXT NOT NULL CHECK (status IN ('new', 'filled', 'partially_filled', 'rejected', 'cancelled')),
    avg_fill_price REAL,
    filled_qty REAL NOT NULL DEFAULT 0,
    fee REAL NOT NULL DEFAULT 0,
    reason TEXT,
    mode TEXT NOT NULL CHECK (mode IN ('paper', 'live')),
    created_at TEXT NOT NULL
);

-- Настройки агента, редактируемые кнопками из Telegram (Фаза 8). Единственная строка
-- (id=1, UPSERT, как heartbeats) — параметры стратегии/риска, которые разрешено менять
-- на лету без рестарта процесса. daily_loss_limit_pct и max_drawdown_kill_switch_pct сюда
-- намеренно НЕ входят — это предохранители, они остаются только в config/risk.yaml
-- (см. CLAUDE.md, жёсткие правила проекта).
CREATE TABLE IF NOT EXISTS agent_settings (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    symbol TEXT NOT NULL,
    fast_period INTEGER NOT NULL,
    slow_period INTEGER NOT NULL,
    trend_filter_period INTEGER NOT NULL,
    risk_per_trade_pct REAL NOT NULL,
    stop_loss_pct REAL NOT NULL,
    capital_limit_usd REAL,
    duration_preset TEXT NOT NULL CHECK (duration_preset IN ('1h', '4h', '24h', 'none')),
    updated_at TEXT NOT NULL
);

-- Время открытия текущей позиции по символу — источник для принудительного закрытия по
-- истечении duration_preset. Отдельная таблица (не trades.opened_at), потому что
-- BybitBroker не пишет свои сделки в trades — это должно работать одинаково для paper и live.
CREATE TABLE IF NOT EXISTS position_timers (
    symbol TEXT PRIMARY KEY,
    mode TEXT NOT NULL CHECK (mode IN ('paper', 'live')),
    opened_at TEXT NOT NULL
);
