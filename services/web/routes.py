import re
from math import isfinite
from pathlib import Path
import subprocess
import sys
from threading import Lock
from uuid import uuid4
from flask import current_app, render_template, request, redirect, url_for, jsonify
from services.data.stock_service import (
    StockDataNotFound,
    get_candle_indicator_values,
    get_chart_candles,
    get_chart_indicators,
    get_featured_stocks,
    get_stock_overview,
)
from services.data.news_fetcher import NewsPreparationError
from services.data.data_preparation_service import validate_simulation_dates, validate_date
from services.prediction.model_catalog_service import MODEL_DIRECTORIES, get_saved_model_directory, list_saved_models
from services.prediction.analysis_service import run_saved_model_action
from services.prediction.explanation_service import ExplanationStore
from services.prediction.model_config import ModelConfig
from services.prediction.session_insight_service import prepare_session_insight
from services.prediction.strategy_service import DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_EXIT_THRESHOLD, StrategyConfig


def is_valid_ticker_format(ticker):
    return re.match(r"^[A-Z0-9.\-]{1,15}$", ticker) is not None


def parse_float_parameter(value, default, label):
    if value is None:
        return float(default)

    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a number.")


def index():
    error = request.args.get("error")
    featured_stocks = get_featured_stocks()
    if request.method == "POST":
        ticker = (request.form.get("ticker") or "").upper().strip()

        if not ticker:
            return render_template("index.html", error="No ticker provided", featured_stocks=featured_stocks)
        if not is_valid_ticker_format(ticker):
            return render_template("index.html", error="Invalid ticker format", featured_stocks=featured_stocks)

        return redirect(url_for("stock", ticker=ticker))

    return render_template("index.html", error=error, featured_stocks=featured_stocks)


def stock(ticker):
    ticker = ticker.upper().strip()
    if not is_valid_ticker_format(ticker):
        return redirect(url_for("index", error="Invalid ticker format"))
    stock_info = get_stock_overview(ticker)
    if stock_info is None:
        return redirect(url_for("index", error="No data found for ticker " + ticker))
    return render_template("stock.html", data=stock_info)


def stock_candles_api(ticker):
    ticker = ticker.upper()
    try:
        candles = get_chart_candles(ticker, request.args.get("interval", "1d"))
    except StockDataNotFound as error:
        return jsonify({"error": str(error)}), 404
    return jsonify(candles)


def stock_indicators_api(ticker):
    ticker = ticker.upper()
    interval = request.args.get("interval", "1d")
    date = request.args.get("date")
    try:
        if date is not None:
            validate_date(date, "Candle date")
            if interval not in ("1d", "1w", "1mo"):
                raise ValueError("Invalid candle format")
            return jsonify(get_candle_indicator_values(ticker, interval, date))

        return jsonify(get_chart_indicators(ticker, interval))
    except StockDataNotFound as error:
        return jsonify({"error": str(error)}), 404
    except ValueError as error:
        return jsonify({"error": str(error)}), 400


def saved_models_api():
    return jsonify({"models": list_saved_models(current_app.config["MODEL_DIRECTORIES"])})


def training_variant_key(config):
    return (
        config["algorithm"], config["task"], config["horizon"],
        frozenset(config["feature_groups"])
    )


def start_model_training_api():
    payload = request.get_json(silent=True)
    fields = {"algorithm", "task", "horizon", "feature_groups"}
    if (not isinstance(payload, dict) or set(payload) != fields
            or not isinstance(payload["feature_groups"], list)):
        return jsonify(error="Podaj pełną konfigurację modelu."), 400

    try:
        config = ModelConfig.from_dict(payload)
        if config.horizon not in (1, 5, 20):
            raise ValueError("Wybierz horyzont 1, 5 albo 20 sesji.")
    except (ValueError, TypeError) as error:
        return jsonify(error=str(error)), 400

    key = training_variant_key(config.to_dict())
    directories = current_app.config["MODEL_DIRECTORIES"]
    training = current_app.extensions["model_training"]
    with training["lock"]:
        existing = next(
            (model for model in list_saved_models(directories)
             if training_variant_key(model["config"]) == key),
            None
        )
        if existing is not None:
            return jsonify(status="completed")

        jobs = training["jobs"]
        for job_id, job in jobs.items():
            if job["process"].poll() is None:
                if job["key"] == key:
                    return jsonify(status="running", job_id=job_id), 202
                return jsonify(error="Trwa już trening innej konfiguracji."), 409

        root = Path(__file__).resolve().parents[2]
        job_id = uuid4().hex
        log_path = root / ".cache" / "gui_models" / "training_logs" / f"{job_id}.log"
        command = [
            sys.executable, str(root / "build_gui_models.py"),
            "--algorithm", config.algorithm, "--task", config.task,
            "--horizons", str(config.horizon),
            "--model-dir", str(Path(directories[config.algorithm]).resolve()),
            "--feature-groups", *config.feature_groups
        ]
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("wb") as log_file:
                process = subprocess.Popen(
                    command, cwd=root, stdin=subprocess.DEVNULL,
                    stdout=log_file, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                )
        except OSError:
            current_app.logger.exception("Failed to start model training")
            return jsonify(error="Nie udało się uruchomić treningu."), 500

        if len(jobs) >= 32:
            del jobs[next(iter(jobs))]
        jobs[job_id] = {"process": process, "key": key}
        return jsonify(status="running", job_id=job_id), 202


def model_training_status_api(job_id):
    training = current_app.extensions["model_training"]
    with training["lock"]:
        job = training["jobs"].get(job_id)
        if job is None:
            return jsonify(error="Nie znaleziono zadania treningu."), 404
        exit_code = job["process"].poll()

    if exit_code is None:
        return jsonify(status="running")
    if exit_code != 0:
        return jsonify(error=f"Trening nie powiódł się. Zobacz training_logs/{job_id}.log."), 500
    return jsonify(status="completed")


def saved_model_action_api(ticker):
    ticker = ticker.upper().strip()
    if not is_valid_ticker_format(ticker):
        return jsonify({"error": "Nieprawidłowy symbol spółki."}), 400
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Wybierz zapisaną wersję modelu."}), 400
    simulation = request.path.endswith("model-simulation")
    try:
        model_id = payload.get("model_id")
        model_dir = get_saved_model_directory(model_id, current_app.config["MODEL_DIRECTORIES"])
        initial_cash = 10000
        strategy = None
        if simulation:
            validate_simulation_dates(payload.get("start_date"), payload.get("end_date"))
            initial_cash = parse_float_parameter(payload.get("initial_cash"), 10000, "Kapitał")
            if not isfinite(initial_cash) or initial_cash <= 0:
                raise ValueError("Kapitał musi być skończoną liczbą większą od zera.")
            defaults = {"confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD, "exit_threshold": DEFAULT_EXIT_THRESHOLD,
                "min_net_return": 0, "fee_rate": 0.001, "slippage_rate": 0, "position_fraction": 1}
            strategy = StrategyConfig(**{name: parse_float_parameter(payload.get(name), default, name) for name, default in defaults.items()})
        result = run_saved_model_action(ticker, model_id, model_dir, simulation=simulation, start_date=payload.get("start_date"), end_date=payload.get("end_date"), initial_cash=initial_cash, strategy_config=strategy,
            include_explanations=payload.get("include_explanations") is True, include_trade_chart=payload.get("include_trade_chart") is True, explanation_store=current_app.extensions["explanation_store"])
    except StockDataNotFound as error:
        return jsonify({"error": str(error)}), 404
    except FileNotFoundError:
        return jsonify({"error": "Nie znaleziono zapisanej wersji modelu. Odśwież listę modeli."}), 404
    except NewsPreparationError as error:
        current_app.logger.exception("News preparation failed for %s.", ticker)
        return jsonify({"error": str(error)}), 503
    except (ValueError, TypeError, KeyError) as error:
        return jsonify({"error": str(error)}), 400
    return jsonify(result)


def session_insight_api(ticker):
    ticker = ticker.upper().strip()
    if not is_valid_ticker_format(ticker):
        return jsonify({"error": "Nieprawidłowy symbol spółki."}), 400
    try:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("date"), str):
            raise ValueError("Wybierz świecę na wykresie.")
        validate_date(payload["date"], "Data sesji")
        if payload.get("interval", "1d") != "1d":
            raise ValueError("Podgląd prognozy i newsów wymaga świecy dziennej.")
        include_forecast = payload.get("include_forecast", True)
        if not isinstance(include_forecast, bool):
            raise ValueError("include_forecast musi być wartością logiczną.")
        model_id = payload.get("model_id")
        model_dir = get_saved_model_directory(model_id, current_app.config["MODEL_DIRECTORIES"]) if model_id is not None else None
        result = prepare_session_insight(ticker, payload["date"], model_id, model_dir, explanation_store=current_app.extensions["forecast_explanation_store"], include_forecast=include_forecast)
        return jsonify(result)
    except FileNotFoundError:
        return jsonify({"error": "Nie znaleziono zapisanej wersji modelu."}), 404
    except (ValueError, TypeError, KeyError) as error:
        return jsonify({"error": str(error)}), 400
    except RuntimeError as error:
        return jsonify({"error": str(error)}), 409


def model_explanation_api(ticker, token):
    ticker = ticker.upper().strip()
    payload = request.get_json(silent=True)
    if not is_valid_ticker_format(ticker) or not re.fullmatch(r"[a-f0-9]{32}", token) or not isinstance(payload, dict):
        return jsonify({"error": "Nieprawidłowe żądanie SHAP."}), 400
    if payload.get("scope") not in ("session", "period") or (payload["scope"] == "session" and not isinstance(payload.get("date"), str)):
        return jsonify({"error": "Wybierz sesję lub analizę okresu."}), 400
    forecast = "/forecast-explanations/" in request.path
    if forecast and payload["scope"] != "session":
        return jsonify({"error": "Wyjaśnienie prognozy dotyczy jednej sesji."}), 400
    store = current_app.extensions["forecast_explanation_store" if forecast else "explanation_store"]
    try:
        result = store.request(token, ticker, payload.get("date") if payload["scope"] == "session" else None)
    except LookupError as error:
        return jsonify({"error": str(error)}), 410
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    except RuntimeError as error:
        return jsonify({"error": str(error)}), 409
    return jsonify(result)


def register_routes(app):
    app.config["MODEL_DIRECTORIES"] = dict(MODEL_DIRECTORIES)
    app.extensions["model_training"] = {"lock": Lock(), "jobs": {}}
    app.extensions["explanation_store"] = ExplanationStore()
    app.extensions["forecast_explanation_store"] = ExplanationStore(max_contexts=8, ttl_seconds=900)
    routes = (
        ('/', index, ['GET', 'POST']),
        ('/stock/<ticker>', stock, ['GET']),
        ('/api/stock/<ticker>/candles', stock_candles_api, ['GET']),
        ('/api/stock/<ticker>/indicators', stock_indicators_api, ['GET']),
        ('/api/models', saved_models_api, ['GET']),
        ('/api/model-training', start_model_training_api, ['POST']),
        ('/api/model-training/<job_id>', model_training_status_api, ['GET']),
        ('/api/stock/<ticker>/model-simulation', saved_model_action_api, ['POST']),
        ('/api/stock/<ticker>/model-prediction', saved_model_action_api, ['POST']),
        ('/api/stock/<ticker>/session-insight', session_insight_api, ['POST']),
        ('/api/stock/<ticker>/explanations/<token>', model_explanation_api, ['POST']),
        ('/api/stock/<ticker>/forecast-explanations/<token>', model_explanation_api, ['POST'])
    )
    for rule, view, methods in routes:
        app.add_url_rule(rule, view_func=view, methods=methods)
