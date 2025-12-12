import random
import sqlite3
from pathlib import Path

DB_PATH = Path("data/sql/business.db")

SECTORS = {
    "Technology": ["Semiconductors", "Software", "Cloud", "Cybersecurity"],
    "Automotive": ["EV", "OEM", "Auto Parts", "Mobility"],
    "Finance": ["Banking", "Insurance", "Asset Management", "FinTech"],
    "Energy": ["Oil & Gas", "Renewables", "Utilities", "Energy Services"],
    "Retail": ["E-commerce", "Consumer Goods", "Luxury", "Grocery"],
    "Healthcare": ["Pharma", "MedTech", "Biotech", "Healthcare Services"],
}

COUNTRIES = ["USA", "Germany", "France", "UK", "Netherlands", "Sweden", "Norway", "Switzerland", "Japan", "South Korea"]


BASE_COMPANIES = [
    ("NVIDIA", "Technology", "Semiconductors", "USA"),
    ("Tesla", "Automotive", "EV", "USA"),
    ("SAP", "Technology", "Software", "Germany"),
    ("ASML", "Technology", "Semiconductors", "Netherlands"),
    ("Siemens", "Technology", "Industrial Tech", "Germany"),  
    ("Shell", "Energy", "Oil & Gas", "UK"),
    ("BP", "Energy", "Oil & Gas", "UK"),
    ("Allianz", "Finance", "Insurance", "Germany"),
    ("UBS", "Finance", "Banking", "Switzerland"),
    ("LVMH", "Retail", "Luxury", "France"),
]


def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def clear_table(conn):
    cur = conn.cursor()
    cur.execute("DELETE FROM companies;")
    conn.commit()


def rand_company_name(i: int) -> str:

    prefixes = ["Nova", "Blue", "Prime", "Apex", "Vertex", "Omega", "Solar", "North", "Euro", "Global"]
    cores = ["Tech", "Capital", "Energy", "Retail", "Systems", "Dynamics", "Industries", "Analytics", "Labs", "Holdings"]
    suffixes = ["Group", "Inc", "AG", "PLC", "SA", "BV", "AS", "GmbH", "Ltd", "Co"]
    return f"{random.choice(prefixes)}{random.choice(cores)} {random.choice(suffixes)} {i}"


def rand_metrics():
    
    revenue_2023 = round(random.uniform(2.0, 200.0), 2)
    growth = random.uniform(-0.15, 0.35)  # -15% to +35%
    revenue_2024 = round(revenue_2023 * (1.0 + growth), 2)

    employees = random.randint(500, 250000)
    market_cap = round(random.uniform(5.0, 3000.0), 2)
    founded_year = random.randint(1900, 2020)

    return revenue_2023, revenue_2024, employees, market_cap, founded_year


def normalize_industry(sector: str) -> str:
    # Picking an industry that belongs to the sector
    return random.choice(SECTORS.get(sector, ["Other"]))


def insert_company(conn, name, sector, industry, country):
    revenue_2023, revenue_2024, employees, market_cap, founded_year = rand_metrics()

    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO companies (name, sector, industry, country, revenue_2023, revenue_2024, employees, market_cap, founded_year)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (name, sector, industry, country, revenue_2023, revenue_2024, employees, market_cap, founded_year),
    )


def main():
    random.seed(42)  

    conn = connect()
    clear_table(conn)

   
    for name, sector, industry, country in BASE_COMPANIES:
        
        if sector in SECTORS and industry not in SECTORS[sector]:
            industry = normalize_industry(sector)
        insert_company(conn, name, sector, industry, country)

    
    remaining = 100 - len(BASE_COMPANIES)
    for i in range(1, remaining + 1):
        sector = random.choice(list(SECTORS.keys()))
        industry = normalize_industry(sector)
        country = random.choice(COUNTRIES)
        name = rand_company_name(i)
        insert_company(conn, name, sector, industry, country)

    conn.commit()

    # quick sanity check
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM companies;")
    total = cur.fetchone()[0]

    cur.execute("SELECT name, sector, industry, country, revenue_2024 FROM companies ORDER BY revenue_2024 DESC LIMIT 5;")
    top5 = cur.fetchall()

    conn.close()

    print(f"[✓] Seeded companies table with {total} rows.")
    print("\nTop 5 by revenue_2024:")
    for row in top5:
        print(" -", row)


if __name__ == "__main__":
    main()
