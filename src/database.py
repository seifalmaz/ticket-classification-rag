"""
database.py
-----------
SQLite persistence layer for users, employees, tickets, notifications,
and human-in-the-loop administrator feedback.

Security & reliability improvements:
- Passwords are stored using salted PBKDF2-HMAC-SHA256 hashes (`hashlib.pbkdf2_hmac`)
  verified in constant time with `hmac.compare_digest`.
- Context-managed database connections ensure clean commit/rollback and closing.
- Structured dictionary return values eliminate brittle positional tuple indexing.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator, Optional

DB_NAME = os.getenv("TICKET_DB_PATH", "users.db")

_PBKDF2_PREFIX = "pbkdf2_sha256"
_PBKDF2_ITERATIONS = 100_000


def hash_password(password: str) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a random salt."""
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        _PBKDF2_ITERATIONS,
    )
    return f"{_PBKDF2_PREFIX}${_PBKDF2_ITERATIONS}${salt}${dk.hex()}"


def verify_password(password: str, stored_value: str) -> bool:
    """Verify a password against a PBKDF2 hash (with legacy plaintext fallback)."""
    if not stored_value:
        return False

    if stored_value.startswith(f"{_PBKDF2_PREFIX}$"):
        parts = stored_value.split("$")
        if len(parts) != 4:
            return False
        _, iter_str, salt, expected_hex = parts
        try:
            iterations = int(iter_str)
        except ValueError:
            return False
        dk = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            iterations,
        )
        return hmac.compare_digest(dk.hex(), expected_hex)

    # Legacy plaintext compatibility for pre-existing local databases
    return hmac.compare_digest(password, stored_value)


def _db_path() -> str:
    return DB_NAME


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection that commits on success and always closes."""
    conn = sqlite3.connect(_db_path(), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def create_tables() -> None:
    """Create schema tables and seed default admin/employee demo accounts."""
    with get_connection() as conn:
        cursor = conn.cursor()

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS users(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                role TEXT DEFAULT 'user'
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS employees(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                name TEXT NOT NULL,
                department TEXT NOT NULL,
                workload INTEGER DEFAULT 0,
                status TEXT DEFAULT 'Available'
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS tickets(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                ticket TEXT NOT NULL,
                category TEXT,
                priority TEXT,
                department TEXT,
                assigned_to TEXT,
                confidence REAL,
                sentiment TEXT,
                urgency TEXT,
                status TEXT DEFAULT 'Open',
                created_at TEXT
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket TEXT NOT NULL,
                predicted_category TEXT,
                corrected_category TEXT,
                created_at TEXT
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS notifications(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                message TEXT NOT NULL,
                created_at TEXT,
                is_read INTEGER DEFAULT 0
            )
            """
        )

        # Seed default support staff (demo credentials)
        default_employees = [
            ("ahmed", "1234", "Ahmed Hassan", "Finance"),
            ("mohamed", "1234", "Mohamed Ali", "Finance"),
            ("omar", "1234", "Omar Khaled", "Technical Support"),
            ("mariam", "1234", "Mariam Ahmed", "Technical Support"),
            ("nour", "1234", "Nour Mohamed", "Account"),
            ("sara", "1234", "Sara Adel", "Account"),
            ("support", "1234", "General Support", "Support"),
        ]

        for username, raw_password, name, department in default_employees:
            hashed = hash_password(raw_password)
            cursor.execute(
                """
                INSERT OR IGNORE INTO employees(username, password, name, department)
                VALUES(?, ?, ?, ?)
                """,
                (username, hashed, name, department),
            )
            cursor.execute(
                """
                INSERT OR IGNORE INTO users(username, password, role)
                VALUES(?, ?, 'employee')
                """,
                (username, hashed),
            )

        # Seed default admin account
        cursor.execute(
            """
            INSERT OR IGNORE INTO users(username, password, role)
            VALUES(?, ?, 'admin')
            """,
            ("admin", hash_password("admin123")),
        )


def make_admin(username: str) -> None:
    with get_connection() as conn:
        conn.execute("UPDATE users SET role = 'admin' WHERE username = ?", (username,))


def register_user(username: str, password: str) -> bool:
    username = username.strip()
    if not username or not password or username.lower() == "admin":
        return False

    try:
        with get_connection() as conn:
            conn.execute(
                "INSERT INTO users(username, password, role) VALUES(?, ?, 'user')",
                (username, hash_password(password)),
            )
        return True
    except sqlite3.IntegrityError:
        return False


def login_user(username: str, password: str) -> Optional[dict[str, str]]:
    username = username.strip()
    if not username or not password:
        return None

    with get_connection() as conn:
        row = conn.execute(
            "SELECT username, password, role FROM users WHERE username = ?",
            (username,),
        ).fetchone()

    if row is None or not verify_password(password, row["password"]):
        return None

    return {"username": row["username"], "role": row["role"]}


def login_employee(username: str, password: str) -> Optional[dict[str, str]]:
    username = username.strip()
    if not username or not password:
        return None

    with get_connection() as conn:
        row = conn.execute(
            "SELECT username, password, name, department FROM employees WHERE username = ?",
            (username,),
        ).fetchone()

    if row is None or not verify_password(password, row["password"]):
        return None

    return {
        "username": row["username"],
        "name": row["name"],
        "department": row["department"],
    }


def save_ticket(username: str, result: dict[str, Any], ticket: str) -> int:
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO tickets(
                username, ticket, category, priority, department,
                assigned_to, confidence, sentiment, urgency, status, created_at
            )
            VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                username,
                ticket,
                result.get("category", "General Inquiry"),
                result.get("priority", "Medium"),
                result.get("department", "Support"),
                result.get("assigned_to", "unassigned"),
                float(result.get("confidence", 0.0)),
                result.get("sentiment", "Neutral"),
                result.get("urgency", "Low"),
                "Open",
                datetime.now().strftime("%Y-%m-%d %H:%M"),
            ),
        )
        return int(cursor.lastrowid)


def load_history(username: str) -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, ticket, category, priority, department, assigned_to,
                   confidence, sentiment, urgency, status, created_at
            FROM tickets
            WHERE username = ?
            ORDER BY id DESC
            """,
            (username,),
        ).fetchall()

    return [dict(row) for row in rows]


def get_all_users() -> list[dict[str, str]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT username, role FROM users ORDER BY username"
        ).fetchall()
    return [dict(row) for row in rows]


def get_all_tickets() -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, username, ticket, category, priority,
                   department, assigned_to, status, created_at
            FROM tickets
            ORDER BY id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def delete_ticket(ticket_id: int) -> None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT assigned_to, status FROM tickets WHERE id = ?", (ticket_id,)
        ).fetchone()
        if row and row["status"] != "Resolved" and row["assigned_to"]:
            conn.execute(
                """
                UPDATE employees
                SET workload = workload - 1
                WHERE username = ? AND workload > 0
                """,
                (row["assigned_to"],),
            )
        conn.execute("DELETE FROM tickets WHERE id = ?", (ticket_id,))


def update_ticket_status(ticket_id: int, status: str) -> None:
    if status == "Resolved":
        finish_ticket(ticket_id)
        return

    with get_connection() as conn:
        conn.execute(
            "UPDATE tickets SET status = ? WHERE id = ?",
            (status, ticket_id),
        )


def finish_ticket(ticket_id: int) -> None:
    """Mark a ticket Resolved and decrement the assigned employee's active workload."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT assigned_to, status FROM tickets WHERE id = ?",
            (ticket_id,),
        ).fetchone()

        if row and row["status"] != "Resolved":
            conn.execute(
                "UPDATE tickets SET status = 'Resolved' WHERE id = ?",
                (ticket_id,),
            )
            if row["assigned_to"]:
                conn.execute(
                    """
                    UPDATE employees
                    SET workload = workload - 1
                    WHERE username = ? AND workload > 0
                    """,
                    (row["assigned_to"],),
                )


def get_ticket_owner(ticket_id: int) -> Optional[str]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT username FROM tickets WHERE id = ?",
            (ticket_id,),
        ).fetchone()
    return row["username"] if row else None


def delete_user(username: str) -> bool:
    if username == "admin":
        return False

    with get_connection() as conn:
        conn.execute("DELETE FROM users WHERE username = ?", (username,))
        conn.execute("DELETE FROM tickets WHERE username = ?", (username,))
        conn.execute("DELETE FROM employees WHERE username = ?", (username,))
    return True


def change_password(username: str, new_password: str) -> None:
    hashed = hash_password(new_password)
    with get_connection() as conn:
        conn.execute(
            "UPDATE users SET password = ? WHERE username = ?",
            (hashed, username),
        )
        conn.execute(
            "UPDATE employees SET password = ? WHERE username = ?",
            (hashed, username),
        )


def assign_employee(department: str) -> str:
    """Assign the least-loaded available employee in `department` (with fallback)."""
    with get_connection() as conn:
        employee = conn.execute(
            """
            SELECT id, username
            FROM employees
            WHERE department = ? AND status = 'Available'
            ORDER BY workload ASC, id ASC
            LIMIT 1
            """,
            (department,),
        ).fetchone()

        if employee is None:
            employee = conn.execute(
                """
                SELECT id, username
                FROM employees
                WHERE status = 'Available'
                ORDER BY workload ASC, id ASC
                LIMIT 1
                """
            ).fetchone()

        if employee is None:
            employee = conn.execute(
                """
                SELECT id, username
                FROM employees
                ORDER BY workload ASC, id ASC
                LIMIT 1
                """
            ).fetchone()

        if employee is None:
            return "unassigned"

        conn.execute(
            "UPDATE employees SET workload = workload + 1 WHERE id = ?",
            (employee["id"],),
        )
        return employee["username"]


def get_all_employees() -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, username, name, department, workload, status
            FROM employees
            ORDER BY department, name
            """
        ).fetchall()
    return [dict(row) for row in rows]


def add_employee(
    name: str,
    department: str,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> bool:
    """Create both an employee profile and a corresponding employee login account."""
    name = name.strip()
    if not name:
        return False

    emp_username = (username or name.lower().replace(" ", "_")).strip()
    emp_password = password or "1234"
    hashed = hash_password(emp_password)

    try:
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO employees(username, password, name, department)
                VALUES(?, ?, ?, ?)
                """,
                (emp_username, hashed, name, department),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO users(username, password, role)
                VALUES(?, ?, 'employee')
                """,
                (emp_username, hashed),
            )
        return True
    except sqlite3.IntegrityError:
        return False


def delete_employee(employee_id: int) -> None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT username FROM employees WHERE id = ?", (employee_id,)
        ).fetchone()
        conn.execute("DELETE FROM employees WHERE id = ?", (employee_id,))
        if row:
            conn.execute(
                "DELETE FROM users WHERE username = ? AND role = 'employee'",
                (row["username"],),
            )


def update_employee_status(employee_id: int, status: str) -> None:
    with get_connection() as conn:
        conn.execute(
            "UPDATE employees SET status = ? WHERE id = ?",
            (status, employee_id),
        )


def get_employee_tickets(employee_username: str) -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, ticket, category, priority, status, created_at
            FROM tickets
            WHERE assigned_to = ?
            ORDER BY id DESC
            """,
            (employee_username,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_employee_name(username: Optional[str]) -> str:
    if not username or username == "unassigned":
        return "Unassigned"

    with get_connection() as conn:
        row = conn.execute(
            "SELECT name FROM employees WHERE username = ?",
            (username,),
        ).fetchone()
    return row["name"] if row else username


def add_notification(username: Optional[str], message: str) -> None:
    if not username or username == "unassigned":
        return
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO notifications(username, message, created_at)
            VALUES(?, ?, ?)
            """,
            (username, message, datetime.now().strftime("%Y-%m-%d %H:%M")),
        )


def get_notifications(username: str) -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, message, created_at, is_read
            FROM notifications
            WHERE username = ?
            ORDER BY id DESC
            """,
            (username,),
        ).fetchall()
    return [dict(row) for row in rows]


def mark_notifications_read(username: str) -> None:
    with get_connection() as conn:
        conn.execute(
            "UPDATE notifications SET is_read = 1 WHERE username = ?",
            (username,),
        )


def get_unread_notification_count(username: str) -> int:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM notifications WHERE username = ? AND is_read = 0",
            (username,),
        ).fetchone()
    return int(row["cnt"]) if row else 0


def save_feedback(ticket: str, predicted: str, corrected: str) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO feedback(ticket, predicted_category, corrected_category, created_at)
            VALUES(?, ?, ?, ?)
            """,
            (ticket, predicted, corrected, datetime.now().strftime("%Y-%m-%d %H:%M")),
        )


def get_feedback() -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, ticket, predicted_category, corrected_category, created_at FROM feedback ORDER BY id DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def get_feedback_tickets() -> list[dict[str, str]]:
    rows = get_feedback()
    return [
        {
            "ticket": row["ticket"],
            "predicted": row["predicted_category"],
            "corrected": row["corrected_category"],
        }
        for row in rows
    ]


create_tables()
