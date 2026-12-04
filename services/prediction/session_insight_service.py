from functools import lru_cache
from html.parser import HTMLParser
from math import isfinite
from urllib.parse import urlparse
import pandas as pd
from services.data.data_fetcher import fetch_market_metadata
from services.data.data_updater import ensure_stock_data
from services.data.db import ensure_news_details_schema, get_news_for_range, get_stock_data
from services.data.finbert_service import MODEL_NAME, MODEL_REVISION
from services.data.market_feature_service import market_profile_from_metadata
from services.prediction.model_service import predict_latest
from services.prediction.model_catalog_service import read_catalog_metadata
from services.data.prediction_time_service import build_market_schedule, last_completed_session, NEWS_MINUTES_BEFORE_OPEN
from services.data.news_fetcher import classify_news_relevance, ensure_news_data, NewsPreparationError


class ArticleTextParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.ignored = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.ignored += 1
        elif tag in ("p", "div", "br", "li", "h1", "h2", "h3"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.ignored = max(0, self.ignored - 1)
        elif tag in ("p", "div", "li"):
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.ignored:
            self.parts.append(data)


def article_text(value):
    parser = ArticleTextParser()
    parser.feed(value if isinstance(value, str) else "")
    return "\n".join(line.strip() for line in "".join(parser.parts).splitlines() if line.strip())


def serialize_article(article):
    probabilities = {}
    for label in ("positive", "negative", "neutral"):
        value = article.get(f"{label}_probability")
        if value is None:
            probabilities = None
            break
        value = float(value)
        if not isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid FinBERT probabilities")
        probabilities[label] = value
    sentiment = None
    if probabilities is not None:
        if not abs(sum(probabilities.values()) - 1) < 0.001:
            raise ValueError("Invalid FinBERT probability sum")
        sentiment = "neutral"
        if probabilities["positive"] > max(probabilities["negative"], probabilities["neutral"]):
            sentiment = "positive"
        elif probabilities["negative"] > max(probabilities["positive"], probabilities["neutral"]):
            sentiment = "negative"
    url = article.get("url") or ""
    parsed_url = urlparse(url)
    url = url if parsed_url.scheme in ("http", "https") and parsed_url.netloc else None
    return {
        "article_id": article["article_id"],
        "headline": article_text(article["headline"]),
        "summary": article_text(article.get("summary")),
        "content": article_text(article.get("content")),
        "url": url,
        "created_at": pd.to_datetime(article["created_at"], utc=True).isoformat(),
        "available_at": pd.to_datetime(max(article["created_at"], article["updated_at"]), utc=True).isoformat(),
        "sentiment": sentiment,
        "probabilities": probabilities
    }


def market_profile(ticker):
    return market_profile_from_metadata(fetch_market_metadata(ticker))


def forecast_for_session(ticker, session_date, model_id, model_dir, profile, *, explanation_store=None):
    if not model_id:
        raise ValueError("Wybierz dostępną wersję modelu dla wskazanej sesji.")
    metadata = read_catalog_metadata(model_id, model_dir)
    config = metadata["config"]
    if session_date < metadata["available_from"]:
        raise ValueError(f"Wybrany model jest dostępny od {metadata['available_from']}.")
    if not profile["news_supported"] and any(group in config["feature_groups"] for group in ("news", "market", "sector")):
        raise ValueError("Wybrane cechy kontekstowe obsługują obecnie rynek USA.")
    now = pd.Timestamp.now(tz="UTC")
    schedule = build_market_schedule(session_date, (pd.Timestamp(session_date) + pd.DateOffset(days=max(60, 4 * (config["horizon"] + 1)))).date().isoformat(), calendar_name=profile["calendar"])
    if schedule.empty or schedule.index[0].strftime("%Y-%m-%d") != session_date:
        raise ValueError("Wybrany dzień nie jest sesją giełdową.")
    if now < schedule.iloc[0]["market_close"] + pd.DateOffset(minutes=1):
        raise ValueError("Prognoza będzie dostępna po zakończeniu wybranej sesji.")
    latest_session = last_completed_session(now, profile["calendar"]).date().isoformat()
    if not ensure_stock_data(ticker, "1d", completed_session=latest_session if session_date == latest_session else None):
        raise ValueError("Brak cen wybranej spółki.")
    prices = get_stock_data(ticker, "1d", None)
    if prices.empty:
        raise ValueError("Brak cen wybranej spółki.")
    dates = pd.to_datetime(prices["date"], errors="raise").dt.strftime("%Y-%m-%d")
    history = prices.loc[dates <= session_date].copy()
    if history.empty or dates.loc[history.index].max() != session_date:
        raise ValueError("Brak świecy dla wskazanej sesji.")
    as_of = min(now, schedule.iloc[1]["market_open"] - pd.DateOffset(minutes=NEWS_MINUTES_BEFORE_OPEN) + pd.DateOffset(microseconds=1))
    explanation = {}
    def capture_explanation(*args, **kwargs):
        try:
            explanation["explanation_id"] = explanation_store.register(*args, **kwargs)
        except ValueError as error:
            explanation["explanation_error"] = str(error)
    options = {"explanation_callback": capture_explanation} if explanation_store is not None else {}
    result = predict_latest(history, model_id, model_dir=model_dir, ticker=ticker, as_of=as_of,
                            calendar_name=profile["calendar"], **options)
    if pd.Timestamp(result["date"]).strftime("%Y-%m-%d") != session_date:
        raise ValueError("Prognoza nie odpowiada wybranej świecy.")
    horizon = result["horizon"]
    if len(schedule) <= 1 + horizon:
        raise ValueError("Brak kalendarza dla końca prognozy.")
    return {
        key: value for key, value in {
            "date": session_date, "task": result["task"], "horizon": horizon,
            "execution_date": schedule.index[1].strftime("%Y-%m-%d"),
            "target_end_date": schedule.index[1 + horizon].strftime("%Y-%m-%d"),
            "decision_at": result.get("decision_at"),
            "probability_up": result.get("probability_up"),
            "predicted_return": result.get("predicted_return"),
            "model_id": model_id, **explanation
        }.items() if value is not None
    }


def news_for_session(ticker, session_date, profile, progress_callback=None):
    if not profile["news_supported"]:
        raise ValueError("Źródło wiadomości obsługuje tylko spółki z rynku USA")
    start = pd.Timestamp(session_date, tz=profile["timezone"])
    end = min(start + pd.DateOffset(days=1), pd.Timestamp.now(tz="UTC"))
    if start >= end:
        raise ValueError("Nie można pobrać wiadomości z przyszłości.")
    ensure_news_details_schema()
    articles = get_news_for_range(ticker, start, end, MODEL_NAME, MODEL_REVISION)
    needs_content = any(article.get("content") is None for article in articles if classify_news_relevance(article, ticker)["use_for_model"])
    ensure_news_data(ticker, start.isoformat(), end.isoformat(), include_content=True, refresh=needs_content, progress_callback=progress_callback)
    articles = get_news_for_range(ticker, start, end, MODEL_NAME, MODEL_REVISION)
    accepted = [serialize_article(article) for article in articles if classify_news_relevance(article, ticker)["use_for_model"]]
    return {"date": session_date, "timezone": profile["timezone"], "articles": accepted, "sentiment_input": "headline"}

def prepare_session_insight(ticker, session_date, model_id, model_dir, *, explanation_store=None, include_forecast=True):
    profile = market_profile(ticker)
    forecast = {"status": "skipped"}
    if include_forecast:
        try:
            forecast_result = forecast_for_session(ticker, session_date, model_id, model_dir, profile,explanation_store=explanation_store)
            forecast = {"status": "ready", "result": forecast_result}
        except (ValueError, FileNotFoundError, NewsPreparationError) as error:
            forecast = {"status": "error", "message": str(error)}

    try:
        news_result = news_for_session(ticker, session_date, profile)
        news = {"status": "ready", "result": news_result}
    except (ValueError, FileNotFoundError, NewsPreparationError) as error:
        news = {"status": "error", "message": str(error)}

    result = {"status": "completed", "forecast": forecast, "news": news}
    return result

