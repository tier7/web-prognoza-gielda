
from services.data.db import get_stock_data
from services.prediction.strategy_service import DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_EXIT_THRESHOLD, StrategyConfig
from services.prediction.walk_forward_service import RETRAIN_INTERVAL, run_walk_forward, train_and_predict
from services.data.data_preparation_service import connect_data, split_dataset_by_date, validate_simulation_dates, prepare_evaluation_data
from services.data.dataset_service import FEATURE_COLUMNS
from services.prediction.model_config import ModelConfig
from services.data.evaluation_universe import UNSEEN_TICKERS
from services.prediction.model_store_service import get_active_global_model, build_training_metadata, save_global_model, save_torch_model
import pandas as pd
from services.prediction.model_service import DEFAULT_TRAINING_TICKERS, simulate_model, fit_prepared_model, predict_model, resolve_training_parameters
from services.prediction.evaluation_service import CORRELATION_POLICY, SCALAR_METRIC_COLUMNS, evaluate, predict_baseline
from services.prediction.simulator_service import SHARPE_POLICY
from uuid import uuid4
import json
from pathlib import Path
import platform
from importlib.metadata import version
import joblib
from hashlib import sha256
from copy import deepcopy
from services.prediction.baseline_service import fit_feature_baseline, get_feature_baseline_spec, predict_feature_baseline

def build_result_row(ticker, model_type, result):
    config = result.get("model_config") or result.get("model_metadata", {}).get("config", {}) or {}
    sharpe_policy = result.get("metric_policies", {}).get("sharpe", {})
    strategy = result["model_summary"].get("strategy_config", {})
    row = {
        "ticker": ticker,
        "model_type": model_type,
        "algorithm": config.get("algorithm"),
        "start_date": result["effective_test_start_date"],
        "end_date": result["effective_test_end_date"],
        "requested_start_date": result.get("requested_start_date"),
        "requested_end_date": result.get("requested_end_date"),
        "confidence_threshold": result["model_summary"]["confidence_threshold"],
        "exit_threshold": strategy.get("exit_threshold"),
        "accuracy": result.get("accuracy"),
        "baseline_accuracy": result.get("baseline_accuracy"),
        "task": result["task"],
        "horizon": result["horizon"],
        "mae": result.get("mae"),
        "rmse": result.get("rmse"),
        "model_return": result["model_summary"]["total_return"],
        "model_drawdown": result["model_summary"]["max_drawdown"],
        "buy_hold_return": result["buyandhold_summary"]["total_return"],
        "buy_hold_drawdown": result["buyandhold_summary"]["max_drawdown"],
        "excess_return": (result["model_summary"]["total_return"]- result["buyandhold_summary"]["total_return"]),
        "model_exposure": result["model_summary"]["market_exposure"],
        "model_sharpe": result["model_summary"].get("sharpe"),
        "buy_hold_sharpe": result["buyandhold_summary"].get("sharpe"),
        "sharpe_sessions_per_year": sharpe_policy.get("sessions_per_year"),
        "sharpe_annual_risk_free_rate": sharpe_policy.get("annual_risk_free_rate"),
        "sharpe_std_ddof": sharpe_policy.get("std_ddof"),
        "linear_baseline_algorithm": (result.get("feature_baseline") or {}).get("algorithm"),
        "transactions": result["model_summary"]["total_transactions"]
    }
    for metric_name in SCALAR_METRIC_COLUMNS:
        row[metric_name] = result.get(metric_name)
    for baseline_name in ("baseline", "linear_baseline"):
        metrics = result.get("baseline_metrics", {}).get(baseline_name, {})
        for metric_name in SCALAR_METRIC_COLUMNS:
            column = f"{baseline_name}_{metric_name}"
            row[column] = metrics.get(metric_name, row.get(column))
    return row

def run_simulation(ticker, model_type, start_date, end_date, global_model_id=None, initial_cash=10000, fee_rate=0.001,
    confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD, *, torch_model_id=None, exit_threshold=DEFAULT_EXIT_THRESHOLD):
    strategy_config = StrategyConfig(confidence_threshold=confidence_threshold, exit_threshold=exit_threshold, fee_rate=fee_rate)
    data = get_stock_data(ticker,years=None)
    if data.empty:
        raise ValueError("No data")

    if model_type in ("global", "mlp"):
        if model_type == "global":
            if global_model_id is None:
                global_model_id = get_active_global_model()["model_id"]
            model_id = global_model_id
        else:
            if torch_model_id is None:
                raise ValueError("torch_model_id is required for MLP")
            model_id = torch_model_id

        result = simulate_model(data,model_id,start_date,end_date,initial_cash=initial_cash,strategy_config=strategy_config,ticker=ticker)
    elif model_type == "local":
        result = train_and_predict(data, start_date, end_date, initial_cash=initial_cash, strategy_config=strategy_config)
    else:
        raise ValueError("model_type must be either 'global', 'local' or 'mlp'")

    row = build_result_row(ticker, model_type, result)
    row["model_id"] = result.get("model_metadata", {}).get("model_id")
    row["initial_cash"] = initial_cash
    row["fee_rate"] = fee_rate
    return row

def run_experiments(tickers,model_types,periods,global_model_id=None,initial_cash=10000,fee_rate=0.001,
    confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,*,torch_model_id=None,exit_threshold=DEFAULT_EXIT_THRESHOLD):
    strategy_config = StrategyConfig(confidence_threshold=confidence_threshold, exit_threshold=exit_threshold, fee_rate=fee_rate)
    rows = []
    if "global" in model_types and global_model_id is None:
        metadata = get_active_global_model()
        global_model_id = metadata["model_id"]

    for period in periods:
        for ticker in tickers:
            for model_type in model_types:
                row = run_simulation(ticker, model_type, period["start_date"], period["end_date"], global_model_id=global_model_id, initial_cash=initial_cash, fee_rate=fee_rate,
                    confidence_threshold=strategy_config.confidence_threshold, torch_model_id=torch_model_id, exit_threshold=strategy_config.exit_threshold)
                row["period"] = period["name"]
                rows.append(row)

    return rows

def summarize_results(report):
    summary = []
    if report.empty:
        return pd.DataFrame(summary)
    if "exit_threshold" not in report.columns:
        report = report.assign(exit_threshold=None)
    group_columns = [column for column in ("model_type", "algorithm", "task", "horizon", "confidence_threshold", "exit_threshold", "fee_rate") if column in report.columns]
    for values, group in report.groupby(group_columns, dropna=False):
        values = values if isinstance(values, tuple) else (values,)
        row = dict(zip(group_columns, values))
        row.update({
            "experiments": len(group),
            "wins_vs_buy_hold": len(group[(group["excess_return"] > 0)]),
            "profitable_runs": len(group[(group["model_return"] > 0)]),
            "mean_excess_return": group["excess_return"].mean(),
            "mean_drawdown": group["model_drawdown"].mean()
        })
        for column in ("model_sharpe", "buy_hold_sharpe"):
            if column in group.columns:
                row[f"mean_{column}"] = group[column].mean()
                row[f"{column}_runs"] = int(group[column].notna().sum())
        summary.append(row)

    return pd.DataFrame(summary)

def run_experiment(start_date, end_date):
    validate_simulation_dates(start_date, end_date)
    train_tickers = list(DEFAULT_TRAINING_TICKERS)
    data = connect_data(train_tickers + list(UNSEEN_TICKERS))
    train_df = data[data["ticker"].isin(train_tickers)]
    unseen_df = data[data["ticker"].isin(UNSEEN_TICKERS)]
    train_period_df, seen_test_df = split_dataset_by_date(train_df, start_date, end_date)
    _, unseen_test_df = split_dataset_by_date(unseen_df, start_date, end_date)
    test_df = pd.concat([seen_test_df, unseen_test_df], ignore_index=True)
    if test_df.empty:
        raise ValueError("No test data in the selected period.")
    print("Train rows:", len(train_period_df))
    print("Seen test rows:", len(seen_test_df))
    print("Unseen test rows:", len(unseen_test_df))

    def print_block(block):
        for key in ("start_date", "end_date", "training_rows", "test_rows"):
            print(block[key])

    config = ModelConfig(algorithm="random_forest", task="classification")
    results, _ = run_walk_forward(train_df, test_df, FEATURE_COLUMNS, config, retrain_interval=RETRAIN_INTERVAL, progress_callback=print_block)
    seen = results[results["ticker"].isin(train_tickers)]
    unseen = results[results["ticker"].isin(UNSEEN_TICKERS)]
    return seen, unseen

def evaluate_prepared_model(evaluation_data, config, parameters, *, validation_start=None, progress_callback=None, include_linear_baseline=True, baseline_parameters=None):

    model, scaler, training_details = fit_prepared_model(evaluation_data, config, parameters, validation_start=validation_start, progress_callback=progress_callback)
    feature_columns = evaluation_data["feature_columns"]
    test_predictions = predict_model(model, evaluation_data["test_df"], feature_columns, config, scaler)
    baseline_predictions = predict_baseline(evaluation_data["final_train_df"], evaluation_data["test_df"], config)
    predictions = {"model": test_predictions, "baseline": baseline_predictions}
    if include_linear_baseline:
        linear_baseline_model = fit_feature_baseline(evaluation_data["final_train_df"],feature_columns,config, parameters=baseline_parameters)
        predictions["linear_baseline"] = predict_feature_baseline(linear_baseline_model,evaluation_data["test_df"],feature_columns,config)


    metrics = {name: evaluate(frame, config) for name, frame in predictions.items()}
    cohort_metrics = {"seen": {}, "unseen": {}}
    training_tickers = evaluation_data["final_train_df"]["ticker"].unique()
    for name, frame in predictions.items():
        seen_mask = frame["ticker"].isin(training_tickers)
        cohorts = {"seen": frame.loc[seen_mask], "unseen": frame.loc[~seen_mask]}
        for cohort_name, cohort_frame in cohorts.items():
            if not cohort_frame.empty:
                cohort_metrics[cohort_name][name] = evaluate(cohort_frame, config)

    return {
        "model": model,
        "scaler": scaler,
        "training_details": training_details,
        "predictions": predictions,
        "metrics": metrics,
        "cohort_metrics": cohort_metrics,
        "feature_baseline": get_feature_baseline_spec(config, baseline_parameters) if include_linear_baseline else None
    }


def build_evaluation_metadata(evaluation_data, config, parameters, validation_start, training_cutoff, test_start, test_end, *, train_start=None):
    training_news_end = evaluation_data["news_end"]
    if training_news_end is not None:
        training_news_end = min(training_news_end, pd.Timestamp(training_cutoff, tz="UTC").isoformat())
    metadata = build_training_metadata(evaluation_data["final_train_df"], evaluation_data["feature_columns"], config, training_cutoff, news_start=evaluation_data["news_start"], news_end=training_news_end)
    project_dir = Path(__file__).resolve().parents[2]
    source_files = sorted(project_dir.glob("*.py")) + sorted((project_dir / "services").rglob("*.py"))
    metadata["code_hashes"] = {path.relative_to(project_dir).as_posix(): sha256(path.read_bytes()).hexdigest() for path in source_files}
    metadata["environment"] = {
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "pandas": version("pandas"),
        "scikit-learn": version("scikit-learn"),
        "torch": version("torch"),
        "lightgbm": version("lightgbm"),
        "joblib": version("joblib")}
    metadata["evaluation_id"] = f"evaluation_{uuid4().hex}"
    metadata["evaluation_method"] = "single"
    metadata["evaluation_parameters"] = deepcopy(parameters)
    metadata["evaluation_periods"] = {
        "train_start": train_start,
        "validation_start": validation_start,
        "training_cutoff": training_cutoff,
        "test_start": test_start,
        "test_end": test_end}
    metadata["evaluation_cohorts"] = {
        "training_tickers": list(evaluation_data["training_tickers"]),
        "unseen_tickers": list(evaluation_data["unseen_tickers"])}
    metadata["evaluation_news_range"] = {"start": evaluation_data["news_start"], "end": evaluation_data["news_end"]}
    if "gui_dataset" in evaluation_data:
        metadata["gui_dataset"] = evaluation_data["gui_dataset"]
    metadata["feature_baseline"] = get_feature_baseline_spec(config)
    metadata["metric_policies"] = {"correlation": CORRELATION_POLICY.copy(), "sharpe": SHARPE_POLICY.copy()}
    dataset_names = ("selection_train_df", "validation_df", "final_train_df", "pretest_history_df", "seen_test_df", "unseen_test_df", "test_df")
    metadata["dataset_rows"] = {name: int(len(evaluation_data[name])) for name in dataset_names}
    return metadata


def save_evaluation_results(result, report_dir, evaluation_data):
    metadata = result["evaluation_metadata"]
    evaluation_id = metadata["evaluation_id"]
    payload = json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False)
    metric_groups = {"all": result["metrics"], "seen": result["cohort_metrics"]["seen"], "unseen": result["cohort_metrics"]["unseen"]}
    metric_rows = []

    for group_name, variants in metric_groups.items():
        for variant_name, metrics in variants.items():
            row = {"evaluation_id": evaluation_id, "group": group_name, "variant": variant_name, "rows": int(len(metrics["predictions"]))}

            for metric_name, value in metrics.items():
                if metric_name in ("predictions", "probability_up"):
                    continue

                if metric_name == "confusion_matrix":
                    row.update({name: int(count) for name, count in value.items()})
                else:
                    row[metric_name] = None if value is None else float(value)

            metric_rows.append(row)

    columns = ["ticker", "date", "next_date", "target_end_date", "target_return"]
    if metadata["config"]["task"] == "classification":
        columns.extend(["target", "probability_up", "prediction"])
    else:
        columns.append("predicted_return")

    prediction_frames = []
    training_tickers = metadata["evaluation_cohorts"]["training_tickers"]

    for variant_name, frame in result["predictions"].items():
        selected_columns = columns + (["sector_benchmark"] if "sector_benchmark" in frame.columns else [])
        predictions = frame[selected_columns].copy()
        groups = predictions["ticker"].isin(training_tickers).map({True: "seen", False: "unseen"})
        predictions.insert(0, "group", groups)
        predictions.insert(0, "variant", variant_name)
        predictions.insert(0, "evaluation_id", evaluation_id)
        prediction_frames.append(predictions)

    metrics_df = pd.DataFrame(metric_rows)
    predictions_df = pd.concat(prediction_frames, ignore_index=True)

    directory = Path(report_dir) / evaluation_id
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "metadata.json").write_text(payload + "\n", encoding="utf-8")
    metrics_df.to_csv(directory / "metrics.csv", index=False, encoding="utf-8")
    predictions_df.to_csv(directory / "predictions.csv", index=False, encoding="utf-8")


    snapshot = {name: value for name, value in evaluation_data.items() if name not in ("seen_test_df", "unseen_test_df")}
    joblib.dump(snapshot, directory / "datasets.joblib", compress=3)

    return str(directory)


def run_model_evaluation(tickers, validation_start, training_cutoff, test_start, test_end, config, *, n_estimators=None, epochs=None, learning_rate=None, batch_size=None, patience=None,
    news_start=None, prepare_news=True, sector_assignments=None, progress_callback=None, save_model=False, model_dir=None, unseen_tickers=None, report_dir=None, train_start=None):
    parameters = resolve_training_parameters(config, n_estimators=n_estimators, epochs=epochs, learning_rate=learning_rate, batch_size=batch_size, patience=patience)

    evaluation_data = prepare_evaluation_data(tickers, validation_start, training_cutoff, test_start, test_end, config,news_start=news_start, prepare_news=prepare_news, sector_assignments=sector_assignments,progress_callback=progress_callback, unseen_tickers=unseen_tickers, train_start=train_start)

    metadata = build_evaluation_metadata(evaluation_data, config, parameters, validation_start, training_cutoff, test_start, test_end,train_start=train_start)

    result = evaluate_prepared_model(evaluation_data, config, parameters, validation_start=validation_start, progress_callback=progress_callback)
    metadata.update(result["training_details"])
    metadata["feature_baseline"] = result["feature_baseline"]
    if save_model:
        if config.algorithm == "mlp":
            result["metadata"] = save_torch_model(result["model"], result["scaler"], metadata, model_dir)
        else:
            result["metadata"] = save_global_model(result["model"], metadata, model_dir)
    result["evaluation_metadata"] = result.get("metadata", metadata)
    if report_dir is not None:
        result["report_dir"] = save_evaluation_results(result, report_dir, evaluation_data)
    return result


def repeat_model_evaluation(report_dir, progress_callback=None):
    directory = Path(report_dir)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    method = metadata.get("evaluation_method", "single")
    if method != "single":
        raise ValueError("Unsupported evaluation method")
    config = ModelConfig.from_dict(metadata["config"])
    if "training_cutoff" not in metadata.get("evaluation_periods", {}):
        raise ValueError("Saved evaluation uses an older protocol; use the original code or its saved predictions.")
    saved_baseline = metadata.get("feature_baseline")
    baseline_parameters = None
    if saved_baseline is not None:
        if not isinstance(saved_baseline, dict) or not isinstance(saved_baseline.get("parameters"), dict):
            raise ValueError("Invalid saved feature baseline")
        baseline_parameters = saved_baseline["parameters"]
        if saved_baseline != get_feature_baseline_spec(config, baseline_parameters):
            raise ValueError("Incompatible saved feature baseline")
    policies = {"correlation": CORRELATION_POLICY.copy(), "sharpe": SHARPE_POLICY.copy()}
    if "metric_policies" in metadata:
        saved_policies = deepcopy(metadata["metric_policies"])
        if isinstance(saved_policies, dict) and isinstance(saved_policies.get("sharpe"), dict):
            saved_policies["sharpe"] = {key: saved_policies["sharpe"].get(key) for key in SHARPE_POLICY}
        if saved_policies != policies:
            raise ValueError("Saved metric policies differ from the current implementation")
    parameters = resolve_training_parameters(config, **metadata["evaluation_parameters"])
    evaluation_data = joblib.load(directory / "datasets.joblib")
    validation_start = metadata["evaluation_periods"]["validation_start"]
    result = evaluate_prepared_model(evaluation_data, config, parameters, validation_start=validation_start, progress_callback=progress_callback, include_linear_baseline=saved_baseline is not None, baseline_parameters=baseline_parameters)

    result["source_metadata"] = metadata
    return result


if __name__ == "__main__":
    seen_test_df, unseen_test_df = run_experiment("2025-01-01", "2025-12-31")
    seen_model_eval = evaluate(seen_test_df)
    unseen_model_eval = evaluate(unseen_test_df)

    print("Seen accuracy: {:.2%}".format(seen_model_eval["accuracy"]))
    print("Precision: {:.2%}".format(seen_model_eval["precision"]))
    print("Recall: {:.2%}".format(seen_model_eval["recall"]))
    print("F1: {:.2%}".format(seen_model_eval["f1"]))
    print("Seen confusion matrix:", seen_model_eval["confusion_matrix"])

    print("Unseen accuracy: {:.2%}".format(unseen_model_eval["accuracy"]))
    print("Unseen precision: {:.2%}".format(unseen_model_eval["precision"]))
    print("Unseen recall: {:.2%}".format(unseen_model_eval["recall"]))
    print("Unseen F1: {:.2%}".format(unseen_model_eval["f1"]))
    print("Unseen confusion matrix:", unseen_model_eval["confusion_matrix"])

    print(seen_test_df["target"].value_counts(normalize=True))
    print(unseen_test_df["target"].value_counts(normalize=True))
