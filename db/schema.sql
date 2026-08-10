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
