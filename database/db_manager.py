import sqlite3
from contextlib import contextmanager
from pathlib import Path
import config
from database.models import SCHEMA


def connect(path=None) -> sqlite3.Connection:
    path = Path(path or config.DB_PATH)
    con = sqlite3.connect(str(path), timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


def init_db(path=None):
    con = connect(path)
    try:
        con.executescript(SCHEMA)
        con.commit()
    finally:
        con.close()


@contextmanager
def transaction(path=None):
    """Safe transaction: commit on success, rollback on any error."""
    con = connect(path)
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()
