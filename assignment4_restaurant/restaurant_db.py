"""SQLite setup and query helpers for the restaurant chatbot."""

import sqlite3
from typing import Any, Dict, List, Optional, Tuple, cast


def initialize_database(db_path: str = "restaurant.sqlite") -> None:
    """Create tables and seed starter data if this is a new database."""
    # 'with sqlite3.connect(...)' opens a connection and auto-commits on success.
    # The database file is created automatically if it does not exist yet.
    with sqlite3.connect(db_path) as conn:
        # CREATE TABLE IF NOT EXISTS means this is safe to run multiple times —
        # it only creates the table the very first time.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS menu_items (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                item_name     TEXT NOT NULL,
                category      TEXT NOT NULL,
                description   TEXT NOT NULL,
                price         REAL NOT NULL,
                is_vegetarian INTEGER NOT NULL DEFAULT 0,
                is_spicy      INTEGER NOT NULL DEFAULT 0,
                is_available  INTEGER NOT NULL DEFAULT 1
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS restaurant_details (
                id      INTEGER PRIMARY KEY CHECK (id = 1),
                name    TEXT NOT NULL,
                address TEXT NOT NULL,
                phone   TEXT NOT NULL,
                email   TEXT NOT NULL,
                website TEXT NOT NULL
            )
            """
            # id = 1 with a CHECK constraint guarantees there is only ever one row.
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS opening_hours (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                day_of_week TEXT NOT NULL UNIQUE,
                open_time   TEXT NOT NULL,
                close_time  TEXT NOT NULL,
                notes       TEXT
            )
            """
        )
        # ── NEW (Assignment 4): reservations table ─────────────────────
        # status is 'confirmed' when booked and becomes 'cancelled' on cancel
        # (soft delete — the row stays in the table as history).
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reservations (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_name TEXT NOT NULL,
                date          TEXT NOT NULL,
                time          TEXT NOT NULL,
                party_size    INTEGER NOT NULL,
                contact       TEXT,
                status        TEXT NOT NULL DEFAULT 'confirmed',
                created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        # Seed the tables only when they are empty (first run).
        _seed_if_empty(conn)


def _seed_if_empty(conn: sqlite3.Connection) -> None:
    """Insert a small demo dataset once, keeping reruns idempotent."""
    has_menu    = conn.execute("SELECT COUNT(*) FROM menu_items").fetchone()[0] > 0
    has_details = conn.execute("SELECT COUNT(*) FROM restaurant_details").fetchone()[0] > 0
    has_hours   = conn.execute("SELECT COUNT(*) FROM opening_hours").fetchone()[0] > 0

    if not has_menu:
        # (item_name, category, description, price, is_vegetarian, is_spicy, is_available)
        menu_rows = [
            ("Margherita Pizza",     "Main",    "Tomato, mozzarella, basil",          10.50, 1, 0, 1),
            ("Spicy Chicken Burger", "Main",    "Grilled chicken, jalapeno mayo",     11.90, 0, 1, 1),
            ("Caesar Salad",         "Starter", "Romaine, parmesan, croutons",         7.25, 0, 0, 1),
            ("Mushroom Risotto",     "Main",    "Creamy arborio rice with mushrooms", 12.75, 1, 0, 1),
            ("Lemon Tart",           "Dessert", "House-made tart with lemon curd",     5.20, 1, 0, 1),
            ("Iced Latte",           "Drinks",  "Espresso with cold milk and ice",     4.60, 1, 0, 1),
        ]
        conn.executemany(
            """
            INSERT INTO menu_items
            (item_name, category, description, price, is_vegetarian, is_spicy, is_available)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            menu_rows,
        )

    if not has_details:
        conn.execute(
            """INSERT INTO restaurant_details (id, name, address, phone, email, website)
               VALUES (1, ?, ?, ?, ?, ?)""",
            (
                "Sunset Bistro",
                "123 Market Street, Springfield",
                "+1-555-0142",
                "hello@sunsetbistro.example",
                "www.sunsetbistro.example",
            ),
        )

    if not has_hours:
        hours_rows = [
            ("Monday",    "09:00", "21:00", ""),
            ("Tuesday",   "09:00", "21:00", ""),
            ("Wednesday", "09:00", "21:00", ""),
            ("Thursday",  "09:00", "22:00", ""),
            ("Friday",    "09:00", "23:00", ""),
            ("Saturday",  "10:00", "23:00", "Brunch menu until 14:00"),
            ("Sunday",    "10:00", "20:00", "Family set menu available"),
        ]
        conn.executemany(
            """INSERT INTO opening_hours (day_of_week, open_time, close_time, notes)
               VALUES (?, ?, ?, ?)""",
            hours_rows,
        )


def get_menu_items(db_path: str) -> List[Dict[str, Any]]:
    """Return every menu item (used when a question has no useful keywords)."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT item_name, category, description, price, is_vegetarian, is_spicy, is_available "
            "FROM menu_items ORDER BY category, item_name"
        ).fetchall()
    return [cast(Dict[str, Any], dict(row)) for row in rows]


def search_menu_items(db_path: str, query: str) -> List[Dict[str, Any]]:
    """Simple LIKE-based search — returns only the rows relevant to the question."""
    tokens = [t.strip("?!.,").lower() for t in query.split() if len(t.strip("?!.,")) >= 3]
    if not tokens:
        return get_menu_items(db_path)  # no useful words — return everything

    where_clauses = []
    params: List[str] = []
    for token in tokens[:6]:  # cap at 6 tokens to keep the SQL short
        where_clauses.append(
            "(LOWER(item_name) LIKE ? OR LOWER(description) LIKE ? OR LOWER(category) LIKE ?)")
        wildcard = f"%{token}%"
        params.extend([wildcard, wildcard, wildcard])

    # "vegetarian" / "spicy" are stored as 0/1 flags, not as words in the text,
    # so match them through the flag columns
    if any(t.startswith(("vegetarian", "vegan", "veggie")) for t in tokens):
        where_clauses.append("is_vegetarian = 1")
    if any(t.startswith("spic") for t in tokens):
        where_clauses.append("is_spicy = 1")

    sql = (
        "SELECT item_name, category, description, price, is_vegetarian, is_spicy, is_available "
        "FROM menu_items WHERE " + " OR ".join(where_clauses) + " ORDER BY category, item_name"
    )
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(sql, params).fetchall()
    return [cast(Dict[str, Any], dict(row)) for row in rows]


def get_restaurant_details_and_hours(db_path: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Return the single restaurant details row and all opening-hours rows."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        details_row = conn.execute(
            "SELECT name, address, phone, email, website FROM restaurant_details WHERE id = 1"
        ).fetchone()
        hours_rows = conn.execute(
            "SELECT day_of_week, open_time, close_time, notes FROM opening_hours ORDER BY id"
        ).fetchall()
    details = cast(Dict[str, Any], dict(details_row)) if details_row else {}
    hours   = [cast(Dict[str, Any], dict(row)) for row in hours_rows]
    return details, hours


# ═════════════════════════════════════════════════════════════════════
# NEW (Assignment 4): reservation helpers
# ═════════════════════════════════════════════════════════════════════
def book_reservation(
    db_path: str, customer_name: str, date: str,
    time: str, party_size: int, contact: str = None
) -> int:
    """Insert a new reservation and return its ID."""
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO reservations (customer_name, date, time, party_size, contact)"
            " VALUES (?, ?, ?, ?, ?)",
            (customer_name, date, time, party_size, contact)
        )
        return cursor.lastrowid


def cancel_reservation(db_path: str, reservation_id: int) -> bool:
    """Mark a reservation as cancelled (soft delete).

    Returns True if a confirmed reservation was cancelled, False if no such
    confirmed booking exists (wrong ID, or already cancelled).
    """
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            "UPDATE reservations SET status = 'cancelled' WHERE id = ? AND status = 'confirmed'",
            (reservation_id,)
        )
        return cursor.rowcount > 0


def get_reservation(db_path: str, reservation_id: int) -> Optional[Dict[str, Any]]:
    """Return one reservation by ID (any status), or None."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM reservations WHERE id = ?", (reservation_id,)).fetchone()
    return dict(row) if row else None


def get_reservations(db_path: str, customer_name: str = None) -> list:
    """Return confirmed reservations, optionally filtered by customer name."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        if customer_name:
            rows = conn.execute(
                "SELECT * FROM reservations WHERE status='confirmed'"
                " AND customer_name LIKE ?", (f"%{customer_name}%",)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM reservations WHERE status='confirmed'"
            ).fetchall()
        return [dict(r) for r in rows]
