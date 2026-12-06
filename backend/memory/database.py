import os
import sqlite3
from contextlib import closing

from backend.core import config

legacy_path = os.path.join(config.BASE_DIR, "memory.db")
db_path = config.PROFILE_DB_PATH
if os.path.exists(legacy_path) and not os.path.exists(db_path):
    try:
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        os.replace(legacy_path, db_path)
    except OSError:
        db_path = legacy_path

db_parent = os.path.dirname(db_path)
if db_parent:
    os.makedirs(db_parent, exist_ok=True)


def _connect():
    connection = sqlite3.connect(db_path, timeout=15)
    connection.execute("PRAGMA busy_timeout=15000")
    return connection


# Enable WAL once during initialisation rather than on every request.
with closing(_connect()) as connection:
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute(
        """CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            name TEXT,
            personality TEXT
        )"""
    )
    connection.commit()


def save_user(user_id, name, personality):
    # sqlite3.Connection's context manager commits/rolls back but does not close.
    with closing(_connect()) as connection:
        with connection:
            connection.execute(
                "INSERT OR REPLACE INTO users (user_id, name, personality) VALUES (?, ?, ?)",
                (user_id, name, personality),
            )


def get_user(user_id):
    with closing(_connect()) as connection:
        row = connection.execute(
            "SELECT name, personality FROM users WHERE user_id=?",
            (user_id,),
        ).fetchone()
    return row
