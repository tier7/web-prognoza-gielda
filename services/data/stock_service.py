from math import isfinite
from services.data.db import get_stock_data, get_latest_stock_summary, get_recent_stock_prices
from services.data.data_updater import ensure_stock_data
from services.data.company_service import ensure_stock_name
from services.data.resample_service import resample_data
from services.data.technical_indicator_service import calculate_all_indicators


FEATURED_STOCKS = (
    {"ticker": "AAPL", "name": "Apple"},
    {"ticker": "NVDA", "name": "Nvidia"},
    {"ticker": "GOOGL", "name": "Google"},
    {"ticker": "MSFT", "name": "Microsoft"},
    {"ticker": "AMZN", "name": "Amazon"},
    {"ticker": "META", "name": "Meta"},
)


def build_sparkline_points(values, width=184, height=56, padding=4):
    if not values:
        values = [1, 1]
    elif len(values) == 1:
        values = [values[0], values[0]]

    min_value = min(values)
    max_value = max(values)
    value_range = max_value - min_value
    x_step = (width - padding * 2) / (len(values) - 1)
    points = []

    for index, value in enumerate(values):
        x = padding + index * x_step
        if value_range == 0:
            y = height / 2
        else:
            y = height - padding - ((value - min_value) / value_range) * (height - padding * 2)
        points.append(f"{x:.1f},{y:.1f}")

    return " ".join(points)


def get_featured_stocks():
    featured_stocks = []

    for stock in FEATURED_STOCKS:
        ensure_stock_data(stock["ticker"], "1d")
        recent_prices = get_recent_stock_prices(stock["ticker"], "1d", 7)
        closes = []

        if not recent_prices.empty:
            for value in recent_prices["close"].tolist():
                close = float(value)
                if isfinite(close):
                    closes.append(close)

        change_percent = None
        if len(closes) > 1 and closes[0] != 0:
            change_percent = ((closes[-1] - closes[0]) / closes[0]) * 100

        if change_percent is None:
            trend_class = "is-flat"
            change_label = "brak danych"
        elif change_percent >= 0:
            trend_class = "is-up"
            change_label = f"+{change_percent:.1f}%"
        else:
            trend_class = "is-down"
            change_label = f"{change_percent:.1f}%"

        featured_stocks.append({
            "ticker": stock["ticker"],
            "name": stock["name"],
            "change_label": change_label,
            "sparkline_points": build_sparkline_points(closes),
            "trend_class": trend_class,
        })

    return featured_stocks


class StockDataNotFound(LookupError):
    pass


def load_stock_prices(ticker, *, missing_message=None, empty_message=None, completed_session=None):
    if not ensure_stock_data(ticker, "1d", completed_session=completed_session):
        raise StockDataNotFound(missing_message or f"Brak danych spółki {ticker}.")
    data = get_stock_data(ticker, "1d", None)
    if data.empty:
        raise StockDataNotFound(empty_message or f"Brak danych spółki {ticker} w bazie.")
    return data


def get_stock_overview(ticker):
    if not ensure_stock_data(ticker, "1d"):
        return None
    company_name = ensure_stock_name(ticker)
    summary = get_latest_stock_summary(ticker, "1d")
    return {
        "ticker": ticker,
        "name": company_name,
        "last_price": round(summary["last_price"], 2),
        "volume": summary["volume"],
        "last_date": summary["last_date"],
        "price_change": round(summary["price_change"], 2) if summary["price_change"] is not None else "-",
        "price_change_percent": round(summary["price_change_percent"], 2) if summary["price_change_percent"] is not None else "-"
    }


def get_chart_candles(ticker, interval="1d"):
    message = f"No data found for ticker {ticker}"
    data = load_stock_prices(ticker, missing_message=message, empty_message=message)
    data = resample_data(data, interval)
    candles = data[["date", "open", "high", "low", "close"]].copy()
    candles = candles.rename(columns={"date": "time"})
    for column in ("open", "high", "low", "close"):
        candles[column] = candles[column].astype(float)
    return candles.to_dict(orient="records")


def get_chart_indicators(ticker, interval="1d"):
    message = f"No data found for ticker {ticker}"
    data = load_stock_prices(ticker, missing_message=message, empty_message=message)
    data = resample_data(data, interval)
    indicators = calculate_all_indicators(data)
    columns = ("sma_12", "sma_26", "ema_12", "ema_26", "bollinger_mid", "bollinger_upper", "bollinger_lower")
    result = {}
    for column in columns:
        series = indicators[["date", column]].dropna().copy()
        series = series.rename(columns={"date": "time", column: "value"})
        series["time"] = series["time"].astype(str)
        series["value"] = series["value"].astype(float)
        result[column] = series.to_dict(orient="records")
    return result


def get_candle_indicator_values(ticker, interval, date):
    prices = get_stock_data(ticker, "1d", None)
    if prices.empty:
        raise StockDataNotFound("No stock data for ticker")

    candles = resample_data(prices, interval)
    history = candles.loc[candles["date"] <= date]
    if history.empty or history.iloc[-1]["date"] != date:
        raise StockDataNotFound("No candle for chosen date")

    row = calculate_all_indicators(history).iloc[-1]
    columns = (
        "sma_12", "sma_26", "ema_12", "ema_26",
        "rsi_14", "macd", "macd_signal", "adx_14", "atr_14",
        "bollinger_upper", "bollinger_mid", "bollinger_lower"
    )

    values = {}
    for column in columns:
        value = float(row[column])
        values[column] = value if isfinite(value) else None

    return {"date": date, "interval": interval, "values": values}