"""SQLite connection factory and schema for local DriftAware storage."""
import sqlite3
from contextlib import contextmanager
from pathlib import Path


class StorageError(RuntimeError):
    pass


SCHEMA = """
CREATE TABLE IF NOT EXISTS interactions (
    request_id TEXT PRIMARY KEY NOT NULL,
    campaign_id TEXT,
    week INTEGER,
    query_id TEXT,
    timestamp TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_interactions_campaign_week
    ON interactions(campaign_id, week, timestamp);
CREATE TABLE IF NOT EXISTS campaigns (
    campaign_id TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS weekly_reports (
    campaign_id TEXT NOT NULL, week INTEGER NOT NULL, phase TEXT NOT NULL,
    payload TEXT NOT NULL, PRIMARY KEY(campaign_id, week, phase)
);
CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY NOT NULL, campaign_id TEXT, payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_alerts_campaign ON alerts(campaign_id);
CREATE TABLE IF NOT EXISTS remediations (
    remediation_id TEXT PRIMARY KEY NOT NULL, campaign_id TEXT, payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS system_state (
    key TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL
);
"""


def database_path(url: str) -> Path:
    """Accept file-backed sqlite:/// URLs. Relative paths use the working directory."""
    if not isinstance(url, str) or not url.startswith("sqlite:///"):
        raise ValueError("Expected a file-backed sqlite:/// URL")
    path = url[len("sqlite:///"):]
    if not path or path == ":memory:" or "?" in path or "#" in path:
        raise ValueError("A local SQLite file path is required")
    return Path(path).expanduser().resolve()


class Database:
    def __init__(self, path: Path):
        self.path = Path(path).resolve()

    @contextmanager
    def connection(self):
        conn = None
        try:
            conn = sqlite3.connect(self.path, timeout=10)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=10000")
            conn.execute("PRAGMA foreign_keys=ON")
            with conn:
                yield conn
        except sqlite3.Error as exc:
            raise StorageError("SQLite operation failed") from exc
        finally:
            if conn is not None:
                conn.close()

    def initialize(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StorageError("Cannot create database directory") from exc
        with self.connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)


def create_database(url: str) -> Database:
    db = Database(database_path(url))
    db.initialize()
    return db
