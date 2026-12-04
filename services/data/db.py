import pandas as pd
from dotenv import load_dotenv
import os
import psycopg
from functools import lru_cache
from services.data.stock_data_quality_service import VALID_OHLC_SQL, filter_valid_ohlc
from psycopg.rows import dict_row
from services.data.news_symbol_service import get_news_symbols, normalize_news_ticker

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")
NEWS_DETAILS_SCHEMA = """ALTER TABLE news_articles
    ADD COLUMN IF NOT EXISTS summary TEXT,
    ADD COLUMN IF NOT EXISTS content TEXT,
    ADD COLUMN IF NOT EXISTS url TEXT"""

def get_connection():
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not set")

    conn = psycopg.connect(DATABASE_URL)
    return conn

def create_tables():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute('''CREATE TABLE IF NOT EXISTS stock_prices (
    ticker TEXT NOT NULL,
    interval TEXT NOT NULL,
    date TEXT NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume BIGINT NOT NULL,
    dividends REAL default 0,
    stock_splits REAL default 0,
        
    PRIMARY KEY (ticker, interval, date))
    ''')

    cur.execute('''CREATE TABLE IF NOT EXISTS companies (
    ticker TEXT PRIMARY KEY,
    name TEXT NOT NULL)
    ''')

    cur.execute('''CREATE TABLE IF NOT EXISTS news_articles (
    article_id BIGINT NOT NULL,
    headline TEXT NOT NULL,
    symbols TEXT[],
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    fetched_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    
    PRIMARY KEY (article_id, updated_at)
    )
    ''')
    cur.execute(NEWS_DETAILS_SCHEMA)


    cur.execute('''CREATE TABLE IF NOT EXISTS news_sentiments (
    article_id BIGINT NOT NULL,
    article_updated_at TIMESTAMPTZ NOT NULL,
    model_name TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    positive_probability DOUBLE PRECISION NOT NULL,
    negative_probability DOUBLE PRECISION NOT NULL,
    neutral_probability DOUBLE PRECISION NOT NULL,
    analyzed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    
    PRIMARY KEY (
        article_id, article_updated_at, model_name, model_revision
    ),

    FOREIGN KEY (article_id, article_updated_at)
        REFERENCES news_articles (article_id, updated_at)
    )
    ''')

    cur.execute("""CREATE TABLE IF NOT EXISTS news_imports (
        ticker TEXT NOT NULL,
        start_at TIMESTAMPTZ NOT NULL,
        end_at TIMESTAMPTZ NOT NULL,
        fetched_count INTEGER NOT NULL CHECK (fetched_count >= 0),
        completed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

        PRIMARY KEY (ticker, start_at, end_at),
        CHECK (start_at < end_at)
        )
    """)

    cur.execute("CREATE INDEX IF NOT EXISTS news_articles_symbols_idx ON news_articles USING GIN (symbols)")

    conn.commit()
    conn.close()

def save_stock_data(data):
    data = filter_valid_ohlc(data)
    if data.empty:
        return
    conn = get_connection()
    cur = conn.cursor()

    rows = data[[
        "ticker",
        "interval",
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "dividends",
        "stock_splits"
    ]].values.tolist()
    cur.executemany("""INSERT INTO stock_prices (ticker, interval, date, open, high, low, close, volume, dividends, stock_splits)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (ticker, interval, date) DO UPDATE SET
            open = EXCLUDED.open,
            high = EXCLUDED.high,
            low = EXCLUDED.low,
            close = EXCLUDED.close,
            volume = EXCLUDED.volume,
            dividends = EXCLUDED.dividends,
            stock_splits = EXCLUDED.stock_splits
    """, rows)

    conn.commit()
    conn.close()

def get_stock_data(ticker, interval="1d", years=5):
    conn = get_connection()
    cur = conn.cursor()
    ticker = ticker.upper()

    if years is None:
        query = "SELECT * FROM stock_prices WHERE ticker = %s AND interval = %s ORDER BY date ASC"
        cur.execute(query, (ticker, interval))

    else:
        query = """SELECT * FROM stock_prices WHERE ticker = %s AND interval = %s
              AND date >= to_char(CURRENT_DATE - (%s * INTERVAL '1 year'), 'YYYY-MM-DD') ORDER BY date ASC"""
        cur.execute(query, (ticker, interval, years))

    columns = [column.name for column in cur.description]
    data = pd.DataFrame(cur.fetchall(), columns=columns)

    conn.close()
    return data

def get_recent_stock_prices(ticker, interval="1d", limit=7):
    conn = get_connection()
    ticker = ticker.upper()

    query = f"""
        SELECT date, close
        FROM stock_prices
        WHERE ticker = %s AND interval = %s
          AND ({VALID_OHLC_SQL})
        ORDER BY date DESC
        LIMIT %s
    """

    data = pd.read_sql_query(query, conn, params=(ticker, interval, limit))
    conn.close()

    if data.empty:
        return data

    return data.sort_values("date").reset_index(drop=True)

def get_company_name_from_db(ticker):
    conn = get_connection()
    cur = conn.cursor()

    ticker = ticker.upper()
    cur.execute("SELECT name from companies WHERE ticker = %s", (ticker,))
    row = cur.fetchone()
    conn.close()

    if row is None:
        return None

    return row[0]

def save_company_data(ticker, name):
    conn = get_connection()
    cur = conn.cursor()
    ticker = ticker.upper()

    cur.execute("INSERT INTO companies VALUES (%s, %s)", (ticker, name))

    conn.commit()
    conn.close()


def get_latest_stock_summary(ticker, interval="1d"):
    conn = get_connection()

    ticker = ticker.upper()

    query = f"""
        SELECT date, close, volume
        FROM stock_prices
        WHERE ticker = %s AND interval = %s
          AND ({VALID_OHLC_SQL})
        ORDER BY date DESC
        LIMIT 2
    """

    data = pd.read_sql_query(query, conn, params=(ticker, interval))
    conn.close()
    if data.empty:
        return None

    latest = data.iloc[0]
    last_price = float(latest["close"])
    volume = int(latest["volume"])
    last_date = latest["date"]

    previous_price = None
    price_change = None
    price_change_percent = None
    trend = "-"

    if len(data) > 1:
        previous = data.iloc[1]
        previous_price = float(previous["close"])

        price_change = last_price - previous_price

        if previous_price != 0:
            price_change_percent = (price_change / previous_price) * 100

    return {
        "last_price": last_price,
        "volume": volume,
        "last_date": last_date,
        "previous_price": previous_price,
        "price_change": price_change,
        "price_change_percent": price_change_percent,
    }

def save_news(articles, *, include_content=False):
    if len(articles) <= 0:
        return 0
    ensure_news_details_schema()

    rows = []
    for article in articles:
        row = (
            article["id"],
            article["headline"],
            article.get("symbols") or [],
            article["created_at"],
            article["updated_at"],
            article.get("summary"),
            (article.get("content") or "") if include_content else None,
            article.get("url")
        )
        rows.append(row)

    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.executemany("""INSERT INTO news_articles (article_id, headline, symbols, created_at, updated_at, summary, content, url)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (article_id, updated_at) DO NOTHING""", rows)
        inserted_count = cur.rowcount
        details = [(row[5], row[6], row[7], row[0], row[4]) for row in rows]
        cur.executemany("""UPDATE news_articles SET
            summary = COALESCE(NULLIF(%s, ''), summary),
            content = COALESCE(%s, content),
            url = COALESCE(NULLIF(%s, ''), url)
            WHERE article_id = %s AND updated_at = %s""", details)
        conn.commit()
        return inserted_count
    finally:
        conn.close()

def get_news(ticker):
    conn = get_connection()
    cur = conn.cursor(row_factory=dict_row)

    cur.execute(f"""SELECT article_id, headline, symbols, created_at, updated_at
    FROM news_articles
    WHERE symbols && %s::text[]
    ORDER BY created_at, article_id, updated_at""", (get_news_symbols(ticker),))

    articles = cur.fetchall()

    conn.close()

    return articles


def save_sentiment(results, model_name, model_revision):
    if len(results) <= 0:
        return 0

    rows = []
    for result in results:
        row = (
            result["article_id"],
            result["updated_at"],
            model_name,
            model_revision,
            result["sentiment"]["positive"],
            result["sentiment"]["negative"],
            result["sentiment"]["neutral"],
        )
        rows.append(row)

    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.executemany("""INSERT INTO news_sentiments (article_id, article_updated_at, model_name, model_revision, positive_probability, negative_probability, neutral_probability)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (article_id, article_updated_at, model_name, model_revision) DO NOTHING""", rows)
        inserted_count = cur.rowcount
        conn.commit()
        return inserted_count
    finally:
        conn.close()

def get_news_without_sentiment(ticker, model_name, model_revision, *,start_date=None, end_date=None):
    if (start_date is None) != (end_date is None):
        raise ValueError("Provide both start_date and end_date")

    query = """
        SELECT n.article_id, n.headline, n.symbols, n.created_at, n.updated_at
        FROM news_articles AS n
        WHERE n.symbols && %s::text[]
        AND NOT EXISTS (
            SELECT 1
            FROM news_sentiments AS s
            WHERE s.article_id = n.article_id
            AND s.article_updated_at = n.updated_at
            AND s.model_name = %s
            AND s.model_revision = %s)"""

    params = [get_news_symbols(ticker), model_name, model_revision]

    if start_date is not None:
        range_start = pd.to_datetime(start_date, utc=True)
        range_end = pd.to_datetime(end_date, utc=True)

        if pd.isna(range_start) or pd.isna(range_end):
            raise ValueError("Range dates cannot be missing")

        if range_start >= range_end:
            raise ValueError("Start date must be before end date")

        query += """
            AND GREATEST(n.created_at, n.updated_at) >= %s
            AND GREATEST(n.created_at, n.updated_at) < %s"""
        params.extend([range_start, range_end])

    query += "\nORDER BY n.created_at, n.article_id, n.updated_at"

    conn = get_connection()
    try:
        cur = conn.cursor(row_factory=dict_row)
        cur.execute(query, params)
        return cur.fetchall()
    finally:
        conn.close()

def get_news_with_sentiment(ticker, model_name, model_revision):
    conn = get_connection()
    cur = conn.cursor(row_factory=dict_row)
    cur.execute("""SELECT
    n.article_id, n.headline, n.symbols, n.created_at, n.updated_at,
    s.positive_probability, s.negative_probability, s.neutral_probability
    FROM news_articles AS n
    JOIN news_sentiments AS s
    ON s.article_id = n.article_id
    AND s.article_updated_at = n.updated_at
    WHERE n.symbols && %s::text[]
    AND s.model_name = %s
    AND s.model_revision = %s
    ORDER BY n.created_at, n.article_id, n.updated_at""", (get_news_symbols(ticker), model_name, model_revision))

    articles = cur.fetchall()
    conn.close()
    return articles



def ensure_news_details_schema():
    conn = get_connection()
    try:
        conn.cursor().execute(NEWS_DETAILS_SCHEMA)
        conn.commit()
    finally:
        conn.close()


def get_news_for_range(ticker, start_date, end_date, model_name, model_revision):
    conn = get_connection()
    try:
        cur = conn.cursor(row_factory=dict_row)
        cur.execute("""SELECT * FROM (
            SELECT DISTINCT ON (n.article_id)
                n.article_id, n.headline, n.symbols, n.created_at, n.updated_at,
                n.summary, n.content, n.url,
                GREATEST(n.created_at, n.updated_at) AS available_at,
                s.positive_probability, s.negative_probability, s.neutral_probability
            FROM news_articles AS n
            LEFT JOIN news_sentiments AS s ON s.article_id = n.article_id
                AND s.article_updated_at = n.updated_at
                AND s.model_name = %s AND s.model_revision = %s
            WHERE n.symbols && %s::text[]
                AND GREATEST(n.created_at, n.updated_at) < %s
            ORDER BY n.article_id, n.updated_at DESC
        ) AS latest
        WHERE available_at >= %s
        ORDER BY available_at DESC, article_id DESC""", (
            model_name, model_revision, get_news_symbols(ticker), end_date, start_date
        ))
        return cur.fetchall()
    finally:
        conn.close()


def get_news_imports(ticker, start_date, end_date):
    conn = get_connection()
    try:
        cur = conn.cursor(row_factory=dict_row)
        cur.execute("""
            SELECT start_at, end_at, completed_at
            FROM news_imports
            WHERE ticker = %s AND start_at < %s AND end_at > %s
            ORDER BY start_at, end_at
        """, (normalize_news_ticker(ticker), end_date, start_date))
        return cur.fetchall()
    finally:
        conn.close()


def save_news_import(ticker, start_date, end_date, fetched_count):
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("""INSERT INTO news_imports (ticker, start_at, end_at, fetched_count)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (ticker, start_at, end_at) DO UPDATE SET
        fetched_count = EXCLUDED.fetched_count, completed_at = NOW()
        """, (normalize_news_ticker(ticker), start_date, end_date, fetched_count))
        saved_count = cur.rowcount
        conn.commit()
        return saved_count
    finally:
        conn.close()

if __name__ == "__main__":
    create_tables()
