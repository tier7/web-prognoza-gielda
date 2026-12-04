from services.data.data_fetcher import fetch_stock_data
from services.data.db import get_connection, save_stock_data
from datetime import datetime, timedelta
from services.data.stock_data_quality_service import VALID_OHLC_SQL


REFRESH_LOOKBACK_DAYS = 30
_closed_downloads = {}


def get_next_day(datestr):
    date = datetime.strptime(datestr, "%Y-%m-%d")
    next_day = date + timedelta(days=1)
    return next_day.strftime("%Y-%m-%d")

def ensure_stock_data(ticker, interval="1d", *, completed_session=None):
    conn = get_connection()
    cur = conn.cursor()
    ticker = ticker.upper()
    cur.execute(
        f"SELECT MAX(date), MAX(date) FILTER (WHERE {VALID_OHLC_SQL}) "
        "FROM stock_prices WHERE ticker = %s AND interval = %s", (ticker, interval))
    row = cur.fetchone()
    conn.close()

    last_date, last_valid_date = row or (None, None)
    key = (ticker, interval)
    if last_date is None:
        print(f"No stock data for {ticker}. Downloading max period data")
        data = fetch_stock_data(ticker=ticker, interval=interval, period="max")
    else:
        if completed_session is None and last_valid_date == datetime.today().strftime('%Y-%m-%d'):
            print(f"Stock data for {ticker} already up to date")
            return True
        if (completed_session is not None and _closed_downloads.get(key) == completed_session
                and last_valid_date is not None and last_valid_date >= completed_session):
            return True
        refresh_start = (datetime.strptime(last_date, "%Y-%m-%d") - timedelta(days=REFRESH_LOOKBACK_DAYS)).strftime("%Y-%m-%d")
        print(f"Updating {ticker} from {refresh_start}")
        data = fetch_stock_data(ticker=ticker, interval=interval, start_date=refresh_start)

    if completed_session is not None and (data.empty or not data["date"].eq(completed_session).any()):
        return False
    if data.empty:
        print(f"No new data for {ticker}")
        return last_valid_date is not None

    save_stock_data(data)
    if completed_session is not None:
        _closed_downloads[key] = completed_session
    print(f"Saved {len(data)} records for {ticker}")
    return True


if __name__ == "__main__":
    ensure_stock_data("AAPL")
