from math import isfinite

import pandas as pd
import sklearn
import lightgbm

from services.prediction.model_config import ModelConfig
from services.data.evaluation_universe import SEEN_TICKERS as DEFAULT_TRAINING_TICKERS
from services.data.data_preparation_service import (prediction_calendar, prepare_training_data, prepare_prediction_data,
                                                   prepare_latest_prediction_data, validate_simulation_dates)
from services.prediction.tree_model_service import TREE_MODEL_DEFAULTS, fit as fit_tree, predict as predict_tree
from services.prediction.mlp_service import MLP_TRAINING_DEFAULTS, fit as fit_mlp, predict as predict_mlp
from services.prediction.model_store_service import (build_training_metadata, save_global_model, save_torch_model, load_model, get_model_config)
from services.prediction.simulator_service import build_backtest_result
from services.prediction.strategy_service import StrategyConfig
from services.prediction.evaluation_service import evaluate, calculate_baseline_loss



def resolve_training_parameters(config, *, n_estimators=None, epochs=None, learning_rate=None, batch_size=None, patience=None, weight_decay=None, **tree_parameters):
    if config.algorithm == "mlp":
        if n_estimators is not None or tree_parameters:
            raise ValueError("n_estimators concerns tree models only")
        parameters = dict(MLP_TRAINING_DEFAULTS)
        parameters.update({name: value for name, value in {
            "epochs": epochs, "learning_rate": learning_rate, "batch_size": batch_size,
            "patience": patience, "weight_decay": weight_decay
        }.items() if value is not None})
        for name in ("epochs", "batch_size", "patience"):
            if type(parameters[name]) is not int or parameters[name] < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isfinite(parameters["learning_rate"]) or parameters["learning_rate"] <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not isfinite(parameters["weight_decay"]) or parameters["weight_decay"] < 0:
            raise ValueError("weight_decay must be finite and non-negative")
        return parameters

    if config.algorithm not in ("random_forest", "lightgbm"):
        raise ValueError("Unsupported algorithm")
    if any(value is not None for value in (epochs, batch_size, weight_decay)):
        raise ValueError("epochs, batch_size and weight_decay concern MLP only")
    parameters = dict(TREE_MODEL_DEFAULTS[config.algorithm])
    if set(tree_parameters) - set(parameters):
        raise ValueError("Unsupported tree model parameters")
    parameters.update(tree_parameters)
    if n_estimators is not None:
        parameters["n_estimators"] = n_estimators
    if type(parameters["n_estimators"]) is not int or parameters["n_estimators"] < 1:
        raise ValueError("n_estimators must be a positive integer")
    if config.algorithm == "lightgbm":
        if learning_rate is not None:
            parameters["learning_rate"] = learning_rate
        parameters["patience"] = 20 if patience is None else patience
        for name in ("patience", "num_leaves", "min_child_samples"):
            if type(parameters[name]) is not int or parameters[name] < 1:
                raise ValueError(f"{name} must be a positive integer")
        if parameters["num_leaves"] < 2:
            raise ValueError("num_leaves must be at least 2")
        if not isfinite(parameters["learning_rate"]) or parameters["learning_rate"] <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not isfinite(parameters["reg_lambda"]) or parameters["reg_lambda"] < 0:
            raise ValueError("reg_lambda must be finite and non-negative")
    else:
        if patience is not None or learning_rate is not None:
            raise ValueError("patience and learning_rate concern MLP and LightGBM only")
        depth = parameters["max_depth"]
        if depth is not None and (type(depth) is not int or depth < 1):
            raise ValueError("max_depth must be None or a positive integer")
        if type(parameters["min_samples_leaf"]) is not int or parameters["min_samples_leaf"] < 1:
            raise ValueError("min_samples_leaf must be a positive integer")
    return parameters


def fit_model(train_df, feature_columns, config, *, validation_df=None, n_estimators=None, epochs=None, learning_rate=None,
    batch_size=None, patience=None, weight_decay=None, progress_callback=None, **tree_parameters):
    parameters = resolve_training_parameters(config, n_estimators=n_estimators, epochs=epochs, learning_rate=learning_rate, batch_size=batch_size, patience=patience, weight_decay=weight_decay, **tree_parameters)

    if config.algorithm == "mlp":
        return fit_mlp(train_df, feature_columns, config, validation_df=validation_df, progress_callback=progress_callback, **parameters)

    model = fit_tree(train_df, feature_columns, config, validation_df=validation_df, **parameters)
    details = {"sklearn_version": sklearn.__version__}
    if config.algorithm == "random_forest":
        details["n_estimators"] = model.n_estimators
        details["random_state"] = model.random_state
        details["training_parameters"] = {**parameters, "model_parameters": model.get_params()}
    else:
        details.update({
            "lightgbm_version": lightgbm.__version__,
            "trained_iterations": int(model.n_estimators_),
            "training_parameters": {
                "max_estimators": parameters["n_estimators"],
                "patience": parameters["patience"],
                "model_parameters": model.get_params()}})
        if validation_df is not None:
            details["best_iteration"] = int(model.best_iteration_)
            details["selection_scores"] = model.best_score_
    return model, None, details


def predict_model(model, data, feature_columns, config, scaler=None):

    if config.algorithm == "mlp":
        if scaler is None:
            raise ValueError("MLP prediction requires a scaler")
        return predict_mlp(model, data, feature_columns, scaler, config)
    if scaler is not None:
        raise ValueError("Tree prediction does not use a scaler")
    return predict_tree(model, data, feature_columns, config=config)


def fit_prepared_model(training_data, config, parameters, *, validation_start=None, progress_callback=None):
    final_train_df = training_data["final_train_df"]
    feature_columns = training_data["feature_columns"]
    metadata = {}

    report = progress_callback or print
    if config.algorithm == "random_forest":
        report(f"Train random forest on {len(final_train_df)} samples.")
        model, scaler, details = fit_model(final_train_df, feature_columns, config, **parameters)
        metadata.update(details)
    else:
        train_df = training_data["selection_train_df"]
        validation_df = training_data["validation_df"]
        selection_model, selection_scaler, selection_details = fit_model(train_df, feature_columns, config, validation_df=validation_df, progress_callback=progress_callback, **parameters)

        metadata["validation_start"] = validation_start
        metadata["validation_rows"] = int(len(validation_df))
        metadata["baseline_validation_loss"] = float(calculate_baseline_loss(train_df, validation_df, config))
        final_parameters = dict(parameters)
        if config.algorithm == "mlp":
            selected_steps = selection_details["best_epoch"]
            if selected_steps is None or selected_steps < 1:
                raise ValueError("No valid best epoch selected")
            final_parameters["epochs"] = selected_steps
            validation_results = predict_model(selection_model, validation_df, feature_columns, config, selection_scaler)
            evaluation = evaluate(validation_results, config)
            report(f"Baseline loss: {metadata['baseline_validation_loss']:.6f}")
            report(f"Best epoch: {selected_steps}")
            if config.task == "classification":
                report(f"Validation accuracy: {evaluation['accuracy']:.2%}")
                report(f"Validation log loss: {evaluation['log_loss']:.6f}")
            else:
                report(f"Validation MAE: {evaluation['mae']:.6f}")
                report(f"Validation RMSE: {evaluation['rmse']:.6f}")
        else:
            selected_steps = selection_details["best_iteration"]
            if selected_steps < 1:
                raise ValueError("No valid best iteration selected")
            final_parameters["n_estimators"] = selected_steps

        model, scaler, details = fit_model(final_train_df, feature_columns, config, progress_callback=progress_callback, **final_parameters)
        if config.algorithm == "mlp":
            metadata.update({key: value for key, value in selection_details.items() if key not in ("history", "best_epoch")})
            metadata["epochs"] = selected_steps
            metadata["selection_history"] = selection_details["history"]
            metadata["final_history"] = details["history"]
            metadata["best_validation_loss"] = float(min(row["validation_loss"] for row in selection_details["history"]))
        else:
            metadata.update(details)
            metadata["best_iteration"] = selected_steps
            metadata["selection_scores"] = selection_details["selection_scores"]
            metadata["training_parameters"]["max_estimators"] = parameters["n_estimators"]


    return model, scaler, metadata


def train_model(training_cutoff, model_dir=None, progress_callback=None, *, config=None, training_tickers=None, validation_start=None, n_estimators=None,
    epochs=None, learning_rate=None, batch_size=None, patience=None, news_start=None, news_end=None, prepare_news=True, sector_assignments=None):

    if config is None:
        config = ModelConfig(algorithm="random_forest", task="classification")
    if config.scope != "global":
        raise ValueError("Expected a global model configuration")
    parameters = resolve_training_parameters(config, n_estimators=n_estimators, epochs=epochs,learning_rate=learning_rate, batch_size=batch_size, patience=patience)
    if config.algorithm == "random_forest":
        if validation_start is not None:
            raise ValueError("Random Forest training does not use validation_start")
        if "news" in config.feature_groups and training_tickers is None:
            raise ValueError("News features require an explicit list of training tickers")
        tickers = list(DEFAULT_TRAINING_TICKERS if training_tickers is None else training_tickers)
    else:
        if training_tickers is None or validation_start is None:
            raise ValueError("MLP and LightGBM require training tickers and validation_start")
        tickers = list(training_tickers)

    training_data = prepare_training_data(tickers, validation_start, training_cutoff, config, news_start=news_start, news_end=news_end,
        prepare_news=prepare_news, sector_assignments=sector_assignments, progress_callback=progress_callback)

    final_train_df = training_data["final_train_df"]
    feature_columns = training_data["feature_columns"]
    metadata = build_training_metadata(final_train_df, feature_columns, config, training_cutoff, news_start=training_data["news_start"], news_end=training_data["news_end"])

    model, scaler, training_details = fit_prepared_model(training_data, config, parameters, validation_start=validation_start, progress_callback=progress_callback)
    metadata.update(training_details)

    report = progress_callback or print
    report("Saving trained model")

    if config.algorithm == "mlp":
        return save_torch_model(model, scaler, metadata, model_dir)

    return save_global_model(model, metadata, model_dir)



def _predict_with_loaded_model(data, model, scaler, metadata, config, start_date, end_date, *, ticker=None,
                               prepare_news=True, progress_callback=None, sector_assignments=None, calendar_name=None):
    feature_columns = metadata["feature_columns"]
    prediction_cutoff = metadata["training_cutoff"]
    test_df = prepare_prediction_data(data, start_date, end_date, config, feature_columns, prediction_cutoff, ticker=ticker, prepare_news=prepare_news,
        progress_callback=progress_callback, sector_assignments=sector_assignments, saved_benchmarks=metadata.get("sector_benchmarks"),
        calendar_name=calendar_name)
    results = predict_model(model, test_df, feature_columns, config, scaler)
    if config.task == "classification":
        results["baseline_prediction"] = metadata["baseline_prediction"]
        if "baseline_probability_up" in metadata:
            results["baseline_probability_up"] = metadata["baseline_probability_up"]
    elif "baseline_return" in metadata:
        results["baseline_predicted_return"] = metadata["baseline_return"]
    return results


def predict_history(data, model_id, start_date, end_date, model_dir=None, *, ticker=None, prepare_news=True, progress_callback=None, sector_assignments=None):
    validate_simulation_dates(start_date, end_date)
    if data.empty:
        raise ValueError("Empty stock data")
    model, scaler, metadata = load_model(model_id, model_dir)
    config = get_model_config(metadata)
    results = _predict_with_loaded_model(data, model, scaler, metadata, config, start_date, end_date, ticker=ticker,
        prepare_news=prepare_news, progress_callback=progress_callback, sector_assignments=sector_assignments)
    return results, metadata


def simulate_model(data, model_id, start_date, end_date, initial_cash=10000, *,strategy_config=None, model_dir=None,
    ticker=None,prepare_news=True, progress_callback=None, sector_assignments=None, explanation_callback=None):
    validate_simulation_dates(start_date, end_date)
    if data.empty:
        raise ValueError("Empty stock data")
    if strategy_config is None:
        strategy_config = StrategyConfig()
    if not isinstance(strategy_config, StrategyConfig):
        raise ValueError("Expected StrategyConfig")
    initial_cash = float(initial_cash)
    if not isfinite(initial_cash) or initial_cash <= 0:
        raise ValueError("Initial cash must be finite and positive")

    model, scaler, metadata = load_model(model_id, model_dir)
    model_config = get_model_config(metadata)
    calendar_name = prediction_calendar(ticker)

    results = _predict_with_loaded_model(data, model, scaler, metadata, model_config, start_date, end_date, ticker=ticker,
        prepare_news=prepare_news, progress_callback=progress_callback, sector_assignments=sector_assignments,
        calendar_name=calendar_name)

    result = build_backtest_result(results, data, model_config, strategy_config, start_date, end_date, initial_cash,
                                   metadata["training_rows"], calendar_name=calendar_name)

    result["model_type"] = model_config.algorithm

    result["model_metadata"] = metadata

    if explanation_callback is not None:
        explanation_callback(model, scaler, metadata, model_config, results, ticker)

    return result



def predict_latest(data, model_id, model_dir=None, *, ticker=None, as_of=None, prepare_news=True, progress_callback=None,
                   sector_assignments=None, explanation_callback=None, calendar_name=None):
    model, scaler, metadata = load_model(model_id, model_dir)
    config = get_model_config(metadata)
    feature_columns = metadata["feature_columns"]
    prediction_cutoff = metadata["training_cutoff"]
    feature_history, prediction_window = prepare_latest_prediction_data(data, config, feature_columns, prediction_cutoff, ticker=ticker, as_of=as_of, prepare_news=prepare_news, progress_callback=progress_callback,
        sector_assignments=sector_assignments, saved_benchmarks=metadata.get("sector_benchmarks"),
        history_rows=9 if explanation_callback is not None else 1, calendar_name=calendar_name)
    latest = feature_history.iloc[[-1]].copy()
    predictions = predict_model(model, latest, feature_columns, config, scaler)
    forecast = predictions.iloc[0]
    result = {
        "date": str(latest["date"].iloc[0]),
        "task": config.task,
        "horizon": config.horizon,
        "model_metadata": metadata}
    if "sector" in config.feature_groups:
        result["sector_benchmark"] = latest["sector_benchmark"].iloc[0]
    if prediction_window:
        for key in ("execution_date", "decision_at", "as_of", "market_open"):
            result[key] = prediction_window[key]
    if config.task == "classification":
        result["prediction"] = int(forecast["prediction"])
        result["probability_up"] = float(forecast["probability_up"])
    else:
        result["predicted_return"] = float(forecast["predicted_return"])
    if prediction_window and as_of is None:
        completed_at = pd.Timestamp.now(tz="UTC")
        market_open = pd.to_datetime(prediction_window["market_open"], utc=True)
        if completed_at >= market_open:
            raise ValueError(
                "The market opened while preparing the forecast; "
                "the upcoming-open decision is no longer available")
    if explanation_callback is not None:
        explanation_callback(model, scaler, metadata, config, predictions, ticker, background=feature_history.iloc[:-1].copy(), date_column="date", background_scope="previous_sessions")
    return result
