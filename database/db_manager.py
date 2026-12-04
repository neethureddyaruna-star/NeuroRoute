
import sqlite3
from pathlib import Path
from datetime import datetime


DATABASE_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "neuroroute.db"
)


def get_connection():
    """Create a connection to the NeuroRoute database."""

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():
    """Create the execution history table if it does not exist."""

    connection = get_connection()

    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS execution_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_input TEXT NOT NULL,
                complexity TEXT,
                strategy TEXT,
                modality TEXT,
                execution_time REAL,
                quality_score REAL,
                confidence_score REAL,
                cost_level TEXT,
                verification_status TEXT,
                created_at TEXT NOT NULL
            )
        """)

        connection.commit()

    finally:
        connection.close()


def save_execution(
    user_input,
    complexity=None,
    strategy=None,
    modality="text",
    execution_time=None,
    quality_score=None,
    confidence_score=None,
    cost_level=None,
    verification_status=None
):
    """Save one NeuroRoute execution to SQLite."""

    initialize_database()

    connection = get_connection()

    try:
        cursor = connection.execute("""
            INSERT INTO execution_history (
                user_input,
                complexity,
                strategy,
                modality,
                execution_time,
                quality_score,
                confidence_score,
                cost_level,
                verification_status,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user_input,
            complexity,
            strategy,
            modality,
            execution_time,
            quality_score,
            confidence_score,
            cost_level,
            verification_status,
            datetime.now().isoformat(timespec="seconds")
        ))

        connection.commit()

        return cursor.lastrowid

    finally:
        connection.close()


def get_execution_history(limit=50):
    """Retrieve recent execution records."""

    initialize_database()

    connection = get_connection()

    try:
        cursor = connection.execute("""
            SELECT *
            FROM execution_history
            ORDER BY id DESC
            LIMIT ?
        """, (limit,))

        return [dict(row) for row in cursor.fetchall()]

    finally:
        connection.close()


def get_execution_count():
    """Return the total number of recorded executions."""

    initialize_database()

    connection = get_connection()

    try:
        cursor = connection.execute(
            "SELECT COUNT(*) FROM execution_history"
        )

        return cursor.fetchone()[0]

    finally:
        connection.close()
