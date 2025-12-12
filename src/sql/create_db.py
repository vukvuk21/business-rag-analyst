import sqlite3
from pathlib import Path

DB_PATH = Path("data/sql/business.db")

def main():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS companies (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        sector TEXT NOT NULL,
        industry TEXT NOT NULL,
        country TEXT NOT NULL,
        revenue_2023 REAL,
        revenue_2024 REAL,
        employees INTEGER,
        market_cap REAL,
        founded_year INTEGER
    )
    """)

    conn.commit()
    conn.close()

    print(f"[✓] Created DB + companies table at: {DB_PATH}")

if __name__ == "__main__":
    main()
