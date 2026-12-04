import numpy as np

from services.data.technical_indicator_service import calculate_all_indicators
from services.data.feature_schema import (TECHNICAL_FEATURE_COLUMNS as FEATURE_COLUMNS, NEWS_FEATURE_COLUMNS)
import pandas as pd
from services.data.feature_schema import (get_feature_columns,MARKET_FEATURE_COLUMNS,SECTOR_FEATURE_COLUMNS)
from services.data.prediction_time_service import DEFAULT_MARKET_CALENDAR, market_session_dates

def add_calendar_features(data):
    data = data.copy()
    dates = pd.to_datetime(data["date"], errors="raise")

    if dates.isna().any():
        raise ValueError("Missing session dates")

    day_of_week = dates.dt.dayofweek
    month = dates.dt.month - 1

    data["day_of_week_sin"] = np.sin(2 * np.pi * day_of_week / 7)
    data["day_of_week_cos"] = np.cos(2 * np.pi * day_of_week / 7)
    data["month_sin"] = np.sin(2 * np.pi * month / 12)
    data["month_cos"] = np.cos(2 * np.pi * month / 12)

    return data

def prepare_features(data,*, feature_groups=("technical",), news_features=None, market_features=None, sector_features=None):
    get_feature_columns(feature_groups)
    data = data.copy()
    data = data.sort_values("date")

    if "technical" in feature_groups:
        data = calculate_all_indicators(data)

        data["price_vs_sma_12"] = data["close"] / data["sma_12"] - 1
        data["price_vs_sma_26"] = data["close"] / data["sma_26"] - 1
        data["price_vs_ema_12"] = data["close"] / data["ema_12"] - 1
        data["price_vs_ema_26"] = data["close"] / data["ema_26"] - 1

        data["atr_14_vs_price"] = data["atr_14"] / data["close"]
        data["macd_vs_price"] = data["macd"] / data["close"]
        data["macd_signal_vs_price"] = data["macd_signal"] / data["close"]
        avg_volume = data["volume"].rolling(window=20).mean()
        data["volume_vs_avg"] = data["volume"] / avg_volume
    if "news" in feature_groups:
        data["date"] = pd.to_datetime(data["date"]).dt.strftime("%Y-%m-%d")
        news_columns = ["execution_date", "decision_at"] + NEWS_FEATURE_COLUMNS
        data = attach_features_by_date(data, news_features, news_columns).reset_index(drop=True)
    if "market" in feature_groups:
        data = attach_features_by_date(data,market_features,MARKET_FEATURE_COLUMNS)
    if "sector" in feature_groups:
        data = attach_features_by_date(data,sector_features,SECTOR_FEATURE_COLUMNS)
    if "calendar" in feature_groups:
        data = add_calendar_features(data)

    return data


def prepare_dataset(data, horizon=1, *, feature_columns=None, feature_groups=("technical",), news_features=None,
                    market_features=None, sector_features=None, calendar_name=DEFAULT_MARKET_CALENDAR):
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Horizon must be a positive integer")
    if feature_columns is None:
        feature_columns = get_feature_columns(feature_groups)

    data = prepare_features(data, feature_groups=feature_groups, news_features=news_features, market_features=market_features, sector_features=sector_features)
    data["next_close"] = data["close"].shift(-1)
    data["next_open"] = data["open"].shift(-1)
    data["next_date"] = data["date"].shift(-1)

    data["target_end_open"] = data["open"].shift(-(horizon+1))
    data["target_end_date"] = data["date"].shift(-(horizon+1))

    if not data.empty:
        dates = pd.to_datetime(data["date"], errors="raise").dt.tz_localize(None).dt.normalize()
        if dates.isna().any() or dates.duplicated().any():
            raise ValueError("Nieprawidłowe lub powtórzone daty notowań.")
        sessions = market_session_dates(dates.min(), dates.max(), calendar_name)
        positions = pd.Series(sessions.get_indexer(dates), index=data.index)
        next_session = positions.ge(0) & positions.shift().ge(0) & positions.diff().eq(1)
        consecutive = next_session.rolling(horizon + 1).sum().eq(horizon + 1)
        valid_horizon = consecutive.shift(-(horizon + 1), fill_value=False)
        if "news" in feature_groups:
            entry_dates = pd.to_datetime(data["execution_date"], errors="raise").dt.tz_localize(None).dt.normalize()
            valid_horizon &= entry_dates.eq(dates.shift(-1))
        data = data.loc[valid_horizon]
    data = data.dropna(subset=list(feature_columns) + ["next_date", "next_open", "next_close", "target_end_open", "target_end_date"]).copy()

    data["target_return"] = data["target_end_open"] / data["next_open"] - 1
    data["target"] = (data["target_end_open"] > data["next_open"]).astype(int)

    return data

def prepare_latest_features(data, feature_columns, *, feature_groups=("technical",), news_features=None, market_features=None, sector_features=None, history_rows=1):
    if data.empty:
        raise ValueError("Empty data")
    if type(history_rows) is not int or history_rows < 1:
        raise ValueError("History rows must be a positive integer")

    features_df = prepare_features(data, feature_groups=feature_groups, news_features=news_features, market_features = market_features, sector_features=sector_features)

    latest = features_df.tail(history_rows).copy()

    finite = np.isfinite(latest[feature_columns].to_numpy(dtype=float)).all(axis=1)
    if not finite[-1]:
        raise ValueError("No complete features for latest session")

    return latest.loc[finite].copy()

def prepare_xy(data, feature_columns, config, *, require_both_classes=True):

    if data.empty:
        raise ValueError("Empty data")
    if not feature_columns:
        raise ValueError("Feature columns cannot be empty")

    required_columns = list(feature_columns) + [config.target_column]
    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    x = data[feature_columns]
    y = data[config.target_column]



    if (not np.isfinite(x.to_numpy(dtype=float)).all() or not np.isfinite(y.to_numpy(dtype=float)).all()):
        raise ValueError("X and Y must contain only finite values")

    if config.task == "classification":
        if not y.isin([0, 1]).all():
            raise ValueError("y must contain only 0 and 1")

        if require_both_classes and y.nunique() != 2:
            raise ValueError("Training data must contain both target classes 0 and 1.")

    return x, y

def attach_features_by_date(data, features_df, feature_columns):
    if features_df is None or features_df.empty:
        raise ValueError("Feature data is required")

    required_columns = ["date"] + list(feature_columns)
    missing_columns = [column for column in required_columns if column not in features_df.columns]

    if missing_columns:
        raise ValueError(f"Missing feature columns: {missing_columns}")

    features = features_df[required_columns].copy()
    features["date"] = pd.to_datetime(features["date"],errors="raise").dt.normalize()

    if features["date"].isna().any():
        raise ValueError("Missing feature dates")
    if features["date"].duplicated().any():
        raise ValueError("Duplicate feature dates")

    features = features.set_index("date")
    stock_dates = pd.to_datetime(data["date"],errors="raise").dt.normalize()

    if stock_dates.isna().any():
        raise ValueError("Missing stock session dates")

    result = data.copy()

    for column in feature_columns:
        result[column] = stock_dates.map(features[column])

    return result

