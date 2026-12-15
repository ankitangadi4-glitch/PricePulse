
"""SQLite storage, admin auth helpers and validated CSV ingestion."""
import os
import sqlite3
import hashlib
import secrets
import hmac

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(__file__))
DB_PATH = os.environ.get("PRICEPULSE_DB", os.path.join(BASE, "pricepulse.db"))
MAX_ROWS = 500_000
REQUIRED = ["date", "product_id", "product_name", "price", "units_sold"]


class ServiceError(Exception):
    def __init__(self, status, msg):
        super().__init__(msg)
        self.status, self.msg = status, msg


def conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def hash_pw(pw, salt=None):
    salt = salt or secrets.token_hex(8)
    return salt + "$" + hashlib.pbkdf2_hmac(
        "sha256", pw.encode(), salt.encode(), 100_000
    ).hex()


def verify_pw(pw, stored):
    salt, _ = stored.split("$")
    return hmac.compare_digest(hash_pw(pw, salt), stored)


def init_db():
    with conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS users(
            username TEXT PRIMARY KEY,
            pw TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS products(
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            category TEXT DEFAULT 'General',
            cost REAL NOT NULL,
            current_price REAL NOT NULL,
            stock INTEGER NOT NULL DEFAULT 0,
            cost_assumed INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS sales(
            product_id INTEGER,
            date TEXT,
            price REAL,
            units_sold INTEGER,
            competitor_price REAL,
            competitor_source TEXT,
            inventory INTEGER,
            PRIMARY KEY(product_id, date)
        );
        """)

        product_columns = {
            r["name"] for r in c.execute("PRAGMA table_info(products)")
        }
        sales_columns = {
            r["name"] for r in c.execute("PRAGMA table_info(sales)")
        }

        if "cost_assumed" not in product_columns:
            c.execute(
                "ALTER TABLE products ADD COLUMN cost_assumed INTEGER DEFAULT 0"
            )

        for column, definition in (
            ("competitor_price", "REAL"),
            ("competitor_source", "TEXT"),
            ("inventory", "INTEGER"),
        ):
            if column not in sales_columns:
                c.execute(
                    f"ALTER TABLE sales ADD COLUMN {column} {definition}"
                )

        # Create the first admin account only when a password is configured.
        if not c.execute("SELECT 1 FROM users").fetchone():
            admin_password = os.environ.get("ADMIN_PASSWORD")

            if not admin_password:
                raise RuntimeError(
                    "Set ADMIN_PASSWORD before starting PricePulse "
                    "for the first time."
                )

            c.execute(
                "INSERT INTO users VALUES(?,?)",
                (
                    os.environ.get("ADMIN_USER", "admin"),
                    hash_pw(admin_password),
                ),
            )


def check_login(user, pw):
    with conn() as c:
        r = c.execute(
            "SELECT pw FROM users WHERE username=?", (user,)
        ).fetchone()

    return bool(r and verify_pw(pw, r["pw"]))


def ingest_csv(df: pd.DataFrame):
    """Validate + store a sales dataframe. Competitor data is labelled simulated/real/missing."""

    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    miss = [c for c in REQUIRED if c not in df.columns]

    if miss:
        raise ServiceError(
            400,
            f"Missing required column(s): {', '.join(miss)}. "
            f"Required: {', '.join(REQUIRED)}"
        )

    if len(df) == 0:
        raise ServiceError(400, "CSV has no rows.")

    if len(df) > MAX_ROWS:
        raise ServiceError(413, f"Too many rows (max {MAX_ROWS}).")

    n0 = len(df)

    df["date"] = pd.to_datetime(
        df["date"], format="mixed", errors="coerce"
    )

    for col in ["product_id", "price", "units_sold"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col, default in [
        ("competitor_price", np.nan),
        ("inventory", np.nan),
        ("cost", np.nan),
        ("category", "General"),
    ]:
        if col not in df.columns:
            df[col] = default

    for col in ["competitor_price", "inventory", "cost"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "competitor_source" not in df.columns:
        df["competitor_source"] = np.where(
            df["competitor_price"].notna(),
            "unspecified",
            "missing"
        )

    df = df.dropna(
        subset=["date", "product_id", "price", "units_sold"]
    )

    df = df[(df.price > 0) & (df.units_sold >= 0)]

    dropped = n0 - len(df)

    if len(df) == 0:
        raise ServiceError(
            400,
            "No valid rows after validation "
            "(check dates, positive prices, non-negative units)."
        )

    df["product_id"] = df["product_id"].astype(int)
    df["units_sold"] = df["units_sold"].round().astype(int)

    df["competitor_source"] = np.where(
        df["competitor_price"].isna(),
        "missing",
        df["competitor_source"].fillna("unspecified")
    )

    # Neutral value when competitor price is unknown.
    df["competitor_price"] = df["competitor_price"].fillna(df["price"])

    df["inventory"] = (
        df["inventory"]
        .fillna(
            df["units_sold"]
            .groupby(df["product_id"])
            .transform("mean") * 30
        )
        .round()
        .astype(int)
    )

    df = (
        df.sort_values(["product_id", "date"])
        .drop_duplicates(["product_id", "date"], keep="last")
    )

    df["d"] = df["date"].dt.strftime("%Y-%m-%d")

    with conn() as c:
        c.executemany(
            "INSERT OR REPLACE INTO sales VALUES(?,?,?,?,?,?,?)",
            df[
                [
                    "product_id",
                    "d",
                    "price",
                    "units_sold",
                    "competitor_price",
                    "competitor_source",
                    "inventory",
                ]
            ].itertuples(index=False, name=None)
        )

        for pid, g in df.groupby("product_id"):
            last = g.iloc[-1]
            name = str(g["product_name"].iloc[-1])
            cat = str(g["category"].iloc[-1])

            cost_known = g["cost"].notna().any()

            cost = (
                float(g["cost"].dropna().iloc[-1])
                if cost_known
                else float(last.price) * 0.6
            )

            ex = c.execute(
                "SELECT cost, cost_assumed FROM products WHERE id=?",
                (pid,)
            ).fetchone()

            if ex and not cost_known:
                cost = ex["cost"]
                assumed = ex["cost_assumed"]
            else:
                assumed = 0 if cost_known else 1

            c.execute(
                """
                INSERT INTO products(
                    id, name, category, cost,
                    current_price, stock, cost_assumed
                )
                VALUES(?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    category=excluded.category,
                    cost=excluded.cost,
                    current_price=excluded.current_price,
                    stock=excluded.stock,
                    cost_assumed=excluded.cost_assumed
                """,
                (
                    int(pid),
                    name,
                    cat,
                    cost,
                    float(last.price),
                    int(last.inventory),
                    assumed,
                )
            )

    return {
        "rows_imported": int(len(df)),
        "rows_rejected": int(dropped),
        "products": int(df.product_id.nunique()),
    }


def load_sales(pid=None):
    q = (
        "SELECT * FROM sales"
        + (" WHERE product_id=?" if pid else "")
        + " ORDER BY product_id, date"
    )

    a = (pid,) if pid else ()

    with conn() as c:
        return pd.read_sql_query(q, c, params=a)
