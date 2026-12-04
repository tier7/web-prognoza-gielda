import argparse
import json
import platform
import sys
import traceback
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from itertools import product
from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from services.data.db import get_stock_data
from services.data.data_updater import ensure_stock_data
from services.prediction.baseline_service import get_feature_baseline_spec
from services.data.data_preparation_service import (load_context_data, load_news_features, normalize_evaluation_tickers,
                                                   prepare_evaluation_data, validate_evaluation_dates)
from services.prediction.evaluation_service import SCALAR_METRIC_COLUMNS, evaluate
from services.data.evaluation_universe import EVALUATION_PERIODS, SECTOR_ASSIGNMENTS, SEEN_TICKERS, UNSEEN_TICKERS
from services.data.news_fetcher import NewsPreparationError
from services.prediction.experiment_service import (build_evaluation_metadata, evaluate_prepared_model)
from services.data.feature_schema import get_feature_columns
from services.data.prediction_time_service import DEFAULT_MARKET_CALENDAR, market_session_dates
from services.prediction.model_config import ModelConfig
from services.prediction.model_service import resolve_training_parameters
from services.prediction.walk_forward_service import run_walk_forward
from services.prediction.simulator_service import (SHARPE_POLICY, prepare_simulation_prices, run_backtest, run_buy_and_hold)
from services.prediction.strategy_service import StrategyConfig

ROOT = Path(__file__).resolve().parent
SEEDS = (8, 13, 26)
HORIZONS = (1, 5, 20)
ALGORITHMS = ("random_forest", "mlp", "lightgbm")
TASKS = ("classification", "regression")
METHODS = ("single", "walk_forward")
FEATURE_SETS = [
    ("technical",),
    ("technical", "news"),
    ("technical", "market"),
    ("technical", "sector"),
    ("technical", "calendar"),
    ("technical", "market", "sector", "calendar"),
    ("technical", "news", "market", "sector", "calendar")
]
DATASET_VERSION = 3
RUNNER_FORMAT = 2
DATASET_HASH_METHOD = "pandas-content-sha256-v1"
DATASET_DIR = ROOT / ".cache" / "experiment_datasets"
RESULTS_DIR = ROOT / "reports" / "experiments"
GAIN_COLUMNS = ("accuracy_gain", "log_loss_gain", "mae_gain", "rmse_gain")
METRIC_GROUPS = ["method", "method_variant", "algorithm", "task", "horizon", "feature_groups","prediction_source", "test_group"]


def json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def stable_hash(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=json_value)
    return sha256(payload.encode("utf-8")).hexdigest()


def file_hash(path):
    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_signature():
    paths = [Path(__file__).resolve()] + sorted((ROOT / "services").rglob("*.py"))
    return {
        "source": {str(path.relative_to(ROOT)): file_hash(path) for path in paths},
        "environment": {"python": platform.python_version(),**{name: version(name) for name in ("numpy", "pandas", "scikit-learn", "torch", "lightgbm", "joblib")}}
    }


def code_fingerprint():
    return stable_hash(code_signature())


def dataset_content_hash(data):
    digest = sha256(DATASET_HASH_METHOD.encode("ascii"))
    for name, value in sorted(data.items()):
        digest.update(stable_hash(name).encode("ascii"))
        if isinstance(value, pd.DataFrame):
            descriptor = {
                "columns": list(value.columns), "dtypes": [str(dtype) for dtype in value.dtypes],
                "index_names": list(value.index.names), "index_dtype": str(value.index.dtype),
                "rows": len(value)
            }
            digest.update(stable_hash(descriptor).encode("ascii"))
            for values in [value.index, *(value.iloc[:, number] for number in range(len(value.columns)))]:
                hashes = pd.util.hash_pandas_object(values, index=False, categorize=False)
                digest.update(hashes.to_numpy(dtype="<u8").tobytes())
        else:
            digest.update(stable_hash(value).encode("ascii"))
    return digest.hexdigest()


def read_resume_manifest(batch_dir):
    batch_dir = Path(batch_dir)
    manifest = json.loads((batch_dir / "batch.json").read_text(encoding="utf-8"))
    if manifest.get("format") != RUNNER_FORMAT:
        raise ValueError("Incompatible batch format")
    if manifest["code_fingerprint"] != code_fingerprint():
        raise ValueError("Runner, services or environment changed; start a new batch")
    return manifest

def checked_dataset_entry(data, config, protocol, previous=None):
    path = dataset_path(config, protocol)
    fingerprint = dataset_content_hash(data)
    entry = {"dataset_hash": fingerprint, "hash_method": DATASET_HASH_METHOD, "cache_file": path.name}
    if "session_calendar" in protocol:
        columns = ["ticker", "date", "next_date", "target_end_date", "target", "target_return"]
        frames = {}
        for name in ("selection_train_df", "validation_df", "final_train_df", "pretest_history_df", "test_df"):
            rows = data[name][columns].sort_values(["ticker", "date"]).reset_index(drop=True)
            for column in ("date", "next_date", "target_end_date"):
                rows[column] = pd.to_datetime(rows[column]).dt.strftime("%Y-%m-%d")
            frames[name] = rows
        entry["observation_hash"] = dataset_content_hash(frames)
    if previous:
        if previous["cache_file"] != path.name:
            raise ValueError("Dataset cache file changed during the batch")
        if previous.get("hash_method") != DATASET_HASH_METHOD:
            raise ValueError("Unsupported dataset hash method")
        if previous["dataset_hash"] != fingerprint:
            raise ValueError("Dataset contents changed during the batch; start a new batch")
    return entry

def check_resume(batch_dir):
    batch_dir = Path(batch_dir)
    manifest = read_resume_manifest(batch_dir)
    for identifier, entry in manifest["completed"].items():
        checked_report(batch_dir / entry["directory"], identifier)
        if file_hash(batch_dir / entry["directory"] / "metadata.json") != entry["metadata_hash"]:
            raise ValueError("Report metadata checksum mismatch")
    protocol = manifest["settings"]["protocol"]
    price_snapshot = load_training_snapshot(batch_dir, protocol) if "price_snapshot_hash" in protocol else None
    configurations = {}
    for job in manifest["jobs"]:
        config = ModelConfig.from_dict(job["config"])
        configurations[joblib.hash(dataset_specification(config, protocol))] = config
    for key, previous in manifest["datasets"].items():
        config = configurations[key]
        if not dataset_path(config, protocol).is_file():
            raise ValueError(f"Missing original dataset cache: {previous['cache_file']}")
        data = load_or_prepare_dataset(config, protocol, price_snapshot=price_snapshot)
        checked_dataset_entry(data, config, protocol, previous)
        del data
    print(f"Resume verified: {len(manifest['completed'])}/{len(manifest['jobs'])} completed; {len(manifest['datasets'])} cached datasets. No files changed.", flush=True)
    return manifest


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=json_value) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    report.to_csv(temporary, index=False, encoding="utf-8",compression="gzip" if path.suffix == ".gz" else None)
    temporary.replace(path)


def write_joblib(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    joblib.dump(payload, temporary, compress=3)
    temporary.replace(path)


def default_protocol():
    return {
        "periods": dict(EVALUATION_PERIODS),
        "seen_tickers": list(SEEN_TICKERS),
        "unseen_tickers": list(UNSEEN_TICKERS),
        "sector_assignments": dict(SECTOR_ASSIGNMENTS),
        "dataset_version": DATASET_VERSION, "session_calendar": DEFAULT_MARKET_CALENDAR
    }


def training_prices_hash(snapshot):
    market_features, sector_benchmarks, context_prices = snapshot["context_data"]
    return stable_hash({
        "stock_data": dataset_content_hash(snapshot["stock_data"]),
        "market_features": dataset_content_hash({"market_features": market_features}),
        "sector_benchmarks": sector_benchmarks, "context_prices": dataset_content_hash(context_prices)
    })


def prepare_training_snapshot(batch_dir, settings, configs=None):
    protocol = settings["protocol"]
    tickers = protocol["seen_tickers"] + protocol["unseen_tickers"]
    if configs is None and "explicit_configurations" in settings:
        configs = [ModelConfig.from_dict(config) for config in settings["explicit_configurations"]]
    feature_sets = [config.feature_groups for config in configs] if configs is not None else settings["feature_sets"]
    groups = tuple(dict.fromkeys(group for features in feature_sets for group in features))
    snapshot_at = pd.Timestamp.now(tz="UTC")
    periods = protocol["periods"]
    context_data = load_context_data(tickers, groups, sector_assignments=protocol["sector_assignments"],
                                     as_of=snapshot_at, progress_callback=print)
    stock_data = {}
    for ticker in tickers:
        if not ensure_stock_data(ticker, "1d"):
            raise ValueError(f"No data for ticker {ticker}")
        stock_data[ticker] = get_stock_data(ticker, interval="1d", years=None)
        if stock_data[ticker].empty:
            raise ValueError(f"No data for ticker {ticker}")
        print(f"Frozen training prices: {ticker}", flush=True)
    snapshot = {"stock_data": stock_data, "context_data": context_data}
    if "news" in groups:
        news_data = {}
        for ticker in tickers:
            news_data[ticker] = load_news_features(ticker, periods["train_start"], periods["test_end"],
                                                   prepare_news=False, as_of=snapshot_at)
            print(f"Frozen news features: {ticker}", flush=True)
        snapshot["news_data"] = news_data
    hashes = {"price_snapshot_hash": training_prices_hash(snapshot)}
    if "news" in groups:
        hashes["news_snapshot_hash"] = dataset_content_hash(snapshot["news_data"])
    start, end = pd.Timestamp(periods["test_start"]), pd.Timestamp(periods["test_end"])
    calendar_name = protocol.get("session_calendar", DEFAULT_MARKET_CALENDAR)
    sessions = market_session_dates(start, end, calendar_name)
    if sessions.empty:
        raise ValueError("No market sessions in the test period")
    prices = {}
    simulation_tickers = protocol["unseen_tickers"] if protocol.get("unseen_only") else tickers
    for ticker in simulation_tickers:
        data = snapshot["stock_data"][ticker]
        selected = data.loc[pd.to_datetime(data["date"]).between(start, end), ["date", "open", "close"]]
        if selected.empty:
            raise ValueError(f"No simulation prices in the period for {ticker}")
        prices[ticker] = prepare_simulation_prices(selected, sessions[0], sessions[-1],
                                                   calendar_name=calendar_name).reset_index()
    write_joblib(Path(batch_dir) / "training_prices.joblib", {**snapshot, **hashes})
    write_joblib(Path(batch_dir) / "simulation_prices.joblib", {
        "prices": prices, "periods": periods, "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "prices_hash": dataset_content_hash(prices), "prices_hash_method": DATASET_HASH_METHOD
    })
    return hashes


def load_training_snapshot(batch_dir, protocol):
    snapshot = joblib.load(Path(batch_dir) / "training_prices.joblib")
    if snapshot["price_snapshot_hash"] != protocol["price_snapshot_hash"] or training_prices_hash(snapshot) != protocol["price_snapshot_hash"]:
        raise ValueError("Frozen training prices changed during the batch")
    if "news_snapshot_hash" in protocol:
        news_hash = protocol["news_snapshot_hash"]
        if (snapshot.get("news_snapshot_hash") != news_hash or "news_data" not in snapshot
                or dataset_content_hash(snapshot["news_data"]) != news_hash):
            raise ValueError("Frozen news features changed during the batch")
    return snapshot


def dataset_specification(config, protocol=None):
    protocol = default_protocol() if protocol is None else protocol
    specification = {
        "version": protocol["dataset_version"],
        "scope": config.scope,
        "horizon": config.horizon,
        "feature_groups": config.feature_groups,
        "feature_columns": get_feature_columns(config.feature_groups),
        "periods": protocol["periods"],
        "seen_tickers": tuple(protocol["seen_tickers"]),
        "unseen_tickers": tuple(protocol["unseen_tickers"]),
        "sector_assignments": protocol["sector_assignments"]
    }
    if "price_snapshot_hash" in protocol:
        specification["price_snapshot_hash"] = protocol["price_snapshot_hash"]
    if "session_calendar" in protocol:
        specification["session_calendar"] = protocol["session_calendar"]
    if protocol.get("unseen_only"):
        specification["unseen_only"] = True
    if "news" in config.feature_groups and "news_snapshot_hash" in protocol:
        specification["news_snapshot_hash"] = protocol["news_snapshot_hash"]
    return specification


def dataset_path(config, protocol=None, cache_dir=None):
    specification = dataset_specification(config, protocol)
    return Path(cache_dir or DATASET_DIR) / f"h{config.horizon}_{joblib.hash(specification)}.joblib"


def load_or_prepare_dataset(config, protocol=None, cache_dir=None, price_snapshot=None):
    protocol = default_protocol() if protocol is None else protocol
    specification = dataset_specification(config, protocol)
    path = dataset_path(config, protocol, cache_dir)
    uses_news = "news" in config.feature_groups
    if uses_news and "price_snapshot_hash" in protocol and "news_snapshot_hash" not in protocol:
        raise ValueError("This batch requires a frozen news snapshot")
    cached = path.exists()
    if cached:
        saved = joblib.load(path)
        if joblib.hash(saved["specification"]) != joblib.hash(specification):
            raise ValueError(f"Incompatible dataset specification: {path}")
        data = saved["evaluation_data"]
        print(f"Loaded saved dataset: {path.name}", flush=True)
    else:
        if "price_snapshot_hash" in protocol and price_snapshot is None:
            raise ValueError("Frozen training prices are required to prepare this dataset")
        data = prepare_evaluation_data(tickers=protocol["seen_tickers"], unseen_tickers=protocol["unseen_tickers"], config=config, news_start=protocol["periods"]["train_start"],
            prepare_news=False, sector_assignments=protocol["sector_assignments"], progress_callback=print,
            stock_data=price_snapshot["stock_data"] if price_snapshot is not None else None,
            context_data=price_snapshot["context_data"] if price_snapshot is not None else None,
            news_data=price_snapshot["news_data"] if uses_news and "news_snapshot_hash" in protocol else None,
            unseen_only=protocol.get("unseen_only", False),
            calendar_name=protocol.get("session_calendar", DEFAULT_MARKET_CALENDAR), **protocol["periods"])
    required = (
        "selection_train_df", "validation_df", "final_train_df", "pretest_history_df",
        "seen_test_df", "unseen_test_df", "test_df"
    )
    if any(name not in data or not isinstance(data[name], pd.DataFrame) for name in required):
        raise ValueError("Dataset does not contain the evaluation tables")
    if list(data["feature_columns"]) != specification["feature_columns"]:
        raise ValueError("Dataset feature columns are incompatible")
    if set(data["training_tickers"]) != set(protocol["seen_tickers"]):
        raise ValueError("Dataset training tickers are incompatible")
    if set(data["unseen_tickers"]) != set(protocol["unseen_tickers"]):
        raise ValueError("Dataset unseen tickers are incompatible")
    if not cached:
        write_joblib(path, {"specification": specification, "evaluation_data": data})
        print(f"Saved prepared dataset: {path.name}", flush=True)
    return data


def build_experiment_configs(*, feature_sets=FEATURE_SETS, horizons=HORIZONS, seeds=SEEDS,algorithms=ALGORITHMS, tasks=TASKS):
    return [
        ModelConfig(algorithm=algorithm, task=task, horizon=horizon,feature_groups=tuple(groups), random_state=seed)
        for groups, horizon, seed, algorithm, task in product(feature_sets, horizons, seeds, algorithms, tasks)]


def build_jobs(settings, configs=None):
    if configs is None:
        if "explicit_configurations" in settings:
            configs = [ModelConfig.from_dict(config) for config in settings["explicit_configurations"]]
        else:
            configs = build_experiment_configs(feature_sets=settings["feature_sets"], horizons=settings["horizons"],
                                               seeds=settings["seeds"], algorithms=settings["algorithms"], tasks=settings["tasks"])
    jobs = []
    for config in configs:
        for method in settings["methods"]:
            parameters = settings["parameters"][config.algorithm]
            intervals = settings["retrain_intervals"] if method == "walk_forward" else [None]
            for interval in intervals:
                job = {
                    "protocol_hash": stable_hash(settings["protocol"]),
                    "config": config.to_dict(),
                    "method": method,
                    "parameters": parameters,
                    "retrain_interval": interval,
                    "validation_fraction": settings["validation_fraction"] if method == "walk_forward" else None
                }
                jobs.append({**job, "job_id": stable_hash(job)})
    if not jobs or len({job["job_id"] for job in jobs}) != len(jobs):
        raise ValueError("Experiment configurations must be non-empty and unique")
    return jobs


def collect_metrics(predictions, evaluation_data, config):
    metrics = {name: evaluate(frame, config) for name, frame in predictions.items()}
    cohorts = {"seen": {}, "unseen": {}}
    training_tickers = set(evaluation_data["training_tickers"])
    for name, frame in predictions.items():
        mask = frame["ticker"].isin(training_tickers)
        for cohort, selected in (("seen", frame.loc[mask]), ("unseen", frame.loc[~mask])):
            if not selected.empty:
                cohorts[cohort][name] = evaluate(selected, config)
    return metrics, cohorts


def evaluate_walk_forward(evaluation_data, config, job, protocol):
    history = pd.concat([
        evaluation_data["final_train_df"], evaluation_data["pretest_history_df"],
        evaluation_data["seen_test_df"]
    ], ignore_index=True).drop_duplicates(["ticker", "date"])
    if set(history["ticker"]) & set(evaluation_data["unseen_tickers"]):
        raise ValueError("Unseen tickers cannot enter walk-forward training")
    pool = evaluation_data["test_df"].sort_values(["date", "ticker"]).reset_index(drop=True)
    test, blocks = run_walk_forward(
        history, pool, evaluation_data["feature_columns"], config,
        retrain_interval=job["retrain_interval"],
        validation_fraction=job["validation_fraction"],
        training_parameters=job["parameters"],
        progress_callback=lambda block: print(f"Walk-forward block {block['block']}: {block['start_date']} to {block['end_date']}", flush=True)
    )
    predictions = {"model": test}
    output_columns = (
        ["prediction", "probability_up"] if config.task == "classification" else ["predicted_return"]
    )
    for prefix in ("baseline", "linear_baseline"):
        frame = test.copy()
        for column in output_columns:
            frame[column] = frame[f"{prefix}_{column}"]
        predictions[prefix] = frame
    metrics, cohorts = collect_metrics(predictions, evaluation_data, config)
    return {
        "predictions": predictions, "metrics": metrics, "cohort_metrics": cohorts,
        "training_blocks": blocks,
        "training_details": {
            "training_runs": len(blocks),
            "retrain_interval": job["retrain_interval"],
            "validation_fraction": job["validation_fraction"],
            "history_source": "union_of_purged_cached_seen_frames"
        },
        "feature_baseline": get_feature_baseline_spec(config)
    }


def execute_job(evaluation_data, job, protocol):
    config = ModelConfig.from_dict(job["config"])
    options = {
        "validation_start": protocol["periods"]["validation_start"],
        "progress_callback": print
    }
    if job["method"] == "single":
        return evaluate_prepared_model(evaluation_data, config, job["parameters"], **options)
    if job["method"] == "walk_forward":
        return evaluate_walk_forward(evaluation_data, config, job, protocol)
    raise ValueError("Unsupported experiment method")


def method_variant(job):
    method = job.get("method", "single")
    if method == "walk_forward":
        return f"retrain_{job['retrain_interval']}_validation_{job['validation_fraction']:g}"
    return "fixed"


def result_rows(result, config, method="single", seconds=None, job=None):
    rows = []
    algorithm = config.algorithm
    for cohort, variants in result["cohort_metrics"].items():
        baseline = variants.get("baseline", {})
        for source, metrics in variants.items():
            row = {
                "method": method, "method_variant": method_variant(job or {"method": method}),
                "algorithm": algorithm, "task": config.task,
                "horizon": config.horizon, "feature_groups": "+".join(config.feature_groups),
                "seed": config.random_state, "test_group": cohort, "prediction_source": source,
                "test_rows": len(metrics["predictions"]), "evaluation_seconds": seconds
            }
            row.update({name: metrics.get(name) for name in SCALAR_METRIC_COLUMNS})
            for metric, gain in (
                ("accuracy", "accuracy_gain"), ("log_loss", "log_loss_gain"),
                ("mae", "mae_gain"), ("rmse", "rmse_gain")
            ):
                actual, reference = metrics.get(metric), baseline.get(metric)
                row[gain] = (
                    None if actual is None or reference is None
                    else float(actual - reference if metric == "accuracy" else reference - actual)
                )
            rows.append(row)
    return rows


def run_single_experiment(evaluation_data, config):
    protocol = default_protocol()
    job = {
        "config": config.to_dict(), "method": "single",
        "parameters": resolve_training_parameters(config),
    }
    started = perf_counter()
    result = execute_job(evaluation_data, job, protocol)
    return result, result_rows(result, config, seconds=perf_counter() - started)


def save_experiment_result(evaluation_data, config, result, rows, *, report_dir=None,job=None, protocol=None, seconds=None):
    protocol = default_protocol() if protocol is None else protocol
    if job is None:
        job = {
            "config": config.to_dict(), "method": "single",
            "parameters": resolve_training_parameters(config),
            "retrain_interval": None, "validation_fraction": None
        }
        job["job_id"] = stable_hash(job)
    method = job["method"]
    metadata = build_evaluation_metadata(evaluation_data, config, job["parameters"], **protocol["periods"])
    metadata.update(result.get("training_details", {}))
    if protocol.get("unseen_only"):
        metadata["unseen_only"] = True
    metadata.update({
        "evaluation_method": method,
        "runner_format": RUNNER_FORMAT,
        "runner_job_id": job["job_id"],
        "runner_job": job,
        "runner_code_fingerprint": code_fingerprint(),
        "dataset_version": protocol["dataset_version"],
        "dataset_hash": dataset_content_hash(evaluation_data),
        "dataset_hash_method": DATASET_HASH_METHOD,
        "dataset_cache_file": dataset_path(config, protocol).name,
        "evaluation_seconds": seconds,
        "feature_baseline": result["feature_baseline"]
    })
    if method == "walk_forward":
        first, last = result["training_blocks"][0], result["training_blocks"][-1]
        for name in ("baseline_prediction", "baseline_probability_up", "baseline_return"):
            metadata.pop(name, None)
        metadata.update({
            "training_cutoff": first["start_date"],
            "training_rows": first["training_rows"],
            "training_start_date": first["first_training_date"],
            "training_end_date": first["last_training_date"],
            "last_target_end_date": first["last_target_end_date"],
            "last_retraining_date": last["start_date"],
            "final_training_rows": last["training_rows"],
            "baseline_method": "expanding_training_mean_per_block"
        })
    directory = Path(report_dir or RESULTS_DIR) / metadata["evaluation_id"]
    directory.mkdir(parents=True, exist_ok=False)
    report = pd.DataFrame(rows)
    report.insert(0, "evaluation_id", metadata["evaluation_id"])
    write_csv(directory / "metrics.csv", report)
    columns = ["ticker", "date", "next_date", "target_end_date", "target", "target_return"]
    columns += (
        ["probability_up", "prediction"] if config.task == "classification" else ["predicted_return"]
    )
    frames = []
    for source, frame in result["predictions"].items():
        selected = frame[columns].copy()
        for column in ("date", "next_date", "target_end_date"):
            selected[column] = pd.to_datetime(selected[column]).dt.strftime("%Y-%m-%d")
        selected["evaluation_id"] = metadata["evaluation_id"]
        selected["prediction_source"] = source
        selected["test_group"] = selected["ticker"].isin(evaluation_data["training_tickers"]).map({True: "seen", False: "unseen"})
        if "walk_forward_block" in frame:
            selected["walk_forward_block"] = frame["walk_forward_block"].to_numpy()
        frames.append(selected)
    write_csv(directory / "predictions.csv.gz", pd.concat(frames, ignore_index=True))
    if result.get("training_blocks") is not None:
        write_json(directory / "walk_forward_blocks.json", result["training_blocks"])
    metadata["artifact_hashes"] = {
        path.name: file_hash(path) for path in sorted(directory.iterdir())
    }
    write_json(directory / "metadata.json", metadata)
    print(f"Saved experiment: {directory}", flush=True)
    return directory


def checked_report(directory, job_id=None):
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if metadata["evaluation_id"] != directory.name:
        raise ValueError(f"Incompatible report identifier: {directory}")
    if job_id is not None and metadata.get("runner_job_id") != job_id:
        raise ValueError(f"Incompatible job identifier: {directory}")
    for name in ("metrics.csv", "predictions.csv.gz"):
        if not (directory / name).is_file():
            raise ValueError(f"Missing report file: {directory / name}")
    for name, expected in metadata.get("artifact_hashes", {}).items():
        if Path(name).name != name or file_hash(directory / name) != expected:
            raise ValueError(f"Report checksum mismatch: {directory / name}")
    return metadata


def report_directories(batch_dir):
    batch_dir = Path(batch_dir)
    manifest_path = batch_dir / "batch.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        names = [entry["directory"] for entry in manifest["completed"].values()]
        return [batch_dir / name for name in sorted(set(names))]
    return [path.parent for path in sorted(batch_dir.glob("evaluation_*/metadata.json"))]


def read_metric_report(directory):
    metadata = checked_report(directory)
    report = pd.read_csv(Path(directory) / "metrics.csv")
    report = report.rename(columns={"group": "test_group", "variant": "prediction_source"})
    config = metadata["config"]
    method = metadata.get("evaluation_method", "single")
    variant = metadata.get("runner_job", {"method": method, **metadata})
    for column, value in {
        "evaluation_id": metadata["evaluation_id"], "method": method,
        "method_variant": method_variant(variant),
        "algorithm": config["algorithm"],
        "task": config["task"], "horizon": config["horizon"],
        "feature_groups": "+".join(config["feature_groups"]), "seed": config["random_state"]
    }.items():
        report[column] = value
    for metric, gain in (
        ("accuracy", "accuracy_gain"), ("log_loss", "log_loss_gain"),("mae", "mae_gain"), ("rmse", "rmse_gain")):
        if metric not in report:
            continue
        reference = report.loc[report["prediction_source"].eq("baseline")].set_index("test_group")[metric]
        baseline = report["test_group"].map(reference)
        report[gain] = report[metric] - baseline if metric == "accuracy" else baseline - report[metric]
    return report


def summarize_metrics(report):
    if report.empty:
        return pd.DataFrame()
    rows = []
    metric_columns = [
        name for name in list(SCALAR_METRIC_COLUMNS) + list(GAIN_COLUMNS) + ["evaluation_seconds"]
        if name in report
    ]
    for key, group in report.groupby(METRIC_GROUPS, dropna=False):
        row = dict(zip(METRIC_GROUPS, key))
        row.update({"runs": len(group), "seeds": group["seed"].nunique()})
        for column in metric_columns:
            values = pd.to_numeric(group[column], errors="raise")
            row[f"mean_{column}"] = values.mean()
            row[f"std_{column}"] = values.std()
        rows.append(row)
    return pd.DataFrame(rows)


def refresh_training_reports(batch_dir):
    frames = [read_metric_report(path) for path in report_directories(batch_dir)]
    report = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not report.empty:
        write_csv(Path(batch_dir) / "results.csv", report)
        write_csv(Path(batch_dir) / "summary.csv", summarize_metrics(report))
    return report


def record_failure(directory, identifier, stage, error):
    payload = {
        "time": pd.Timestamp.now(tz="UTC").isoformat(), "identifier": identifier,
        "stage": stage, "error_type": type(error).__name__, "message": str(error),
        "traceback": traceback.format_exc()}
    with (Path(directory) / "errors.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    print(f"FAILED {identifier}: {type(error).__name__}: {error}", flush=True)
    return payload


def run_experiment_series(configs=None, *, settings=None, batch_dir=None, resume=False, fail_fast=False):
    if resume:
        if batch_dir is None:
            raise ValueError("Resume requires a batch directory")
        batch_dir = Path(batch_dir)
        manifest = read_resume_manifest(batch_dir)
        if settings is not None and stable_hash(settings) != stable_hash(manifest["settings"]):
            raise ValueError("Resume settings differ from the saved batch")
        settings = manifest["settings"]
    else:
        if settings is None:
            settings = make_settings(build_parser().parse_args(["train"]))
        if configs is not None:
            configs = list(configs)
            settings = {**settings, "explicit_configurations": [config.to_dict() for config in configs]}
        settings = {**settings, "protocol": dict(settings["protocol"])}
        batch_dir = Path(batch_dir) if batch_dir else RESULTS_DIR / (
            "batch_" + pd.Timestamp.now(tz="UTC").strftime("%Y%m%d_%H%M%S_%f")
        )
        batch_dir.mkdir(parents=True, exist_ok=False)
        jobs = build_jobs(settings, configs)
        manifest = {
            "format": RUNNER_FORMAT, "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "settings": settings, "jobs": jobs, "code_fingerprint": code_fingerprint(),
            "completed": {}, "datasets": {}, "failures": {}, "status": "preparing_prices"
        }
        write_json(batch_dir / "batch.json", manifest)
    protocol = settings["protocol"]
    if manifest["status"] == "preparing_prices":
        protocol.update(prepare_training_snapshot(batch_dir, settings, configs))
        manifest["jobs"] = build_jobs(settings, configs)
        manifest["status"] = "running"
        write_json(batch_dir / "batch.json", manifest)
    price_snapshot = load_training_snapshot(batch_dir, protocol) if "price_snapshot_hash" in protocol else None
    pending = []
    for job in manifest["jobs"]:
        invalid_directories = set()
        entry = manifest["completed"].get(job["job_id"])
        if entry:
            try:
                metadata = checked_report(batch_dir / entry["directory"], job["job_id"])
                if file_hash(batch_dir / entry["directory"] / "metadata.json") != entry["metadata_hash"]:
                    raise ValueError("Report metadata checksum mismatch")
                manifest["failures"].pop(job["job_id"], None)
                continue
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                invalid_directories.add(entry["directory"])
                manifest["completed"].pop(job["job_id"])
        adopted = False
        for path in sorted(batch_dir.glob("evaluation_*/metadata.json")):
            if path.parent.name in invalid_directories:
                continue
            try:
                metadata = checked_report(path.parent, job["job_id"])
                if metadata.get("runner_code_fingerprint") != manifest["code_fingerprint"]:
                    continue
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                continue
            manifest["completed"][job["job_id"]] = {
                "directory": path.parent.name, "metadata_hash": file_hash(path)
            }
            manifest["failures"].pop(job["job_id"], None)
            adopted = True
            break
        if not adopted:
            pending.append(job)
    manifest["status"] = "running"
    write_json(batch_dir / "batch.json", manifest)
    groups = {}
    for job in pending:
        config = ModelConfig.from_dict(job["config"])
        key = joblib.hash(dataset_specification(config, protocol))
        groups.setdefault(key, []).append(job)
    completed = len(manifest["completed"])
    total = len(manifest["jobs"])
    for key, jobs in groups.items():
        config = ModelConfig.from_dict(jobs[0]["config"])
        try:
            previous = manifest["datasets"].get(key)
            if previous and not dataset_path(config, protocol).is_file():
                raise ValueError(f"Missing original dataset cache: {previous['cache_file']}")
            data = load_or_prepare_dataset(config, protocol, price_snapshot=price_snapshot)
            entry = checked_dataset_entry(data, config, protocol, previous)
            if "observation_hash" in entry:
                hashes = manifest.setdefault("observation_hashes", {})
                shared = hashes.setdefault(str(config.horizon), entry["observation_hash"])
                if shared != entry["observation_hash"]:
                    raise ValueError(f"Feature sets use different training or test observations for H={config.horizon}")
            manifest["datasets"][key] = entry
            write_json(batch_dir / "batch.json", manifest)
        except Exception as error:
            for job in jobs:
                manifest["failures"][job["job_id"]] = record_failure(batch_dir, job["job_id"], "prepare_data", error)
            write_json(batch_dir / "batch.json", manifest)
            if fail_fast:
                raise
            continue
        for job in jobs:
            config = ModelConfig.from_dict(job["config"])
            print(
                f"\n[{completed + 1}/{total}] {job['method']} | {config.algorithm} | "
                f"{config.task} | H={config.horizon} | seed={config.random_state} | "
                f"{config.feature_groups}", flush=True
            )
            result = None
            try:
                started = perf_counter()
                result = execute_job(data, job, protocol)
                seconds = perf_counter() - started
                rows = result_rows(result, config, job["method"], seconds, job)
                directory = save_experiment_result(data, config, result, rows, report_dir=batch_dir, job=job, protocol=protocol, seconds=seconds)
                manifest["completed"][job["job_id"]] = {
                    "directory": directory.name,
                    "metadata_hash": file_hash(directory / "metadata.json")
                }
                manifest["failures"].pop(job["job_id"], None)
                completed += 1
                write_json(batch_dir / "batch.json", manifest)
            except Exception as error:
                manifest["failures"][job["job_id"]] = record_failure(batch_dir, job["job_id"], "fit_evaluate_save", error)
                write_json(batch_dir / "batch.json", manifest)
                if fail_fast:
                    raise
            finally:
                del result
            refresh_training_reports(batch_dir)
        del data
    manifest["status"] = "completed" if len(manifest["completed"]) == total else "incomplete"
    manifest["updated_at"] = pd.Timestamp.now(tz="UTC").isoformat()
    write_json(batch_dir / "batch.json", manifest)
    report = refresh_training_reports(batch_dir)
    print(f"Completed configurations: {len(manifest['completed'])}/{total}")
    print(f"Results directory: {batch_dir}")
    return report, batch_dir


def load_simulation_prices(batch_dir, snapshot_path=None, reference=None):
    batch_dir = Path(batch_dir)
    if reference is None:
        metadata = [checked_report(path) for path in report_directories(batch_dir)]
        if not metadata:
            raise ValueError("No saved experiments in the selected batch")
        reference = metadata[0]
        for item in metadata:
            if item["evaluation_periods"] != reference["evaluation_periods"] or item["evaluation_cohorts"] != reference["evaluation_cohorts"]:
                raise ValueError("Simulation batch mixes evaluation periods or ticker cohorts")
    periods = reference["evaluation_periods"]
    cohorts = reference["evaluation_cohorts"]
    tickers = cohorts["unseen_tickers"]
    if not reference.get("unseen_only"):
        tickers = cohorts["training_tickers"] + tickers
    path = Path(snapshot_path) if snapshot_path is not None else batch_dir / "simulation_prices.joblib"
    if not path.is_file():
        raise ValueError(f"Missing frozen simulation prices: {path}; provide --price-snapshots")
    snapshot = joblib.load(path)
    prices = snapshot["prices"]
    if snapshot["periods"] != periods or set(prices) != set(tickers):
        raise ValueError("Price snapshot does not match the batch protocol")
    method = snapshot.get("prices_hash_method")
    if method not in (None, DATASET_HASH_METHOD):
        raise ValueError("Unsupported price snapshot hash method")
    fingerprint = dataset_content_hash(prices) if method == DATASET_HASH_METHOD else joblib.hash(prices)
    if snapshot["prices_hash"] != fingerprint:
        raise ValueError("Price snapshot checksum mismatch")
    print(f"Loaded simulation prices: {path.name}", flush=True)
    return prices


def simulation_prices_match(prices, data):
    for ticker, group in data.groupby("ticker"):
        quotes = prices[ticker].copy()
        quotes["date"] = pd.to_datetime(quotes["date"])
        quotes = quotes.set_index("date")
        for dates, column, expected in (
            ("date", "open", "open"), ("date", "close", "close"),
            ("next_date", "open", "next_open"), ("next_date", "close", "next_close"),
            ("target_end_date", "open", "target_end_open")
        ):
            actual = quotes[column].reindex(pd.to_datetime(group[dates])).to_numpy(dtype=float)
            if not np.allclose(actual, group[expected].to_numpy(dtype=float), rtol=1e-6, atol=1e-9):
                return False
        entries = quotes["open"].reindex(pd.to_datetime(group["next_date"])).to_numpy(dtype=float)
        exits = quotes["open"].reindex(pd.to_datetime(group["target_end_date"])).to_numpy(dtype=float)
        if not np.allclose(exits / entries - 1, group["target_return"].to_numpy(dtype=float), rtol=1e-6, atol=1e-9):
            return False
    return True


def load_simulation_price_sources(batch_dir, metadata, snapshot_paths=None):
    batch_dir = Path(batch_dir)
    reference = metadata[0]
    for item in metadata:
        if item["evaluation_periods"] != reference["evaluation_periods"] or item["evaluation_cohorts"] != reference["evaluation_cohorts"]:
            raise ValueError("Simulation batch mixes evaluation periods or ticker cohorts")
    path = batch_dir / "simulation_price_sources.json"
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"format": 1, "datasets": {}}
    if saved["format"] != 1:
        raise ValueError("Unsupported simulation price sources format")
    snapshot_dir = batch_dir / "simulation_price_snapshots"
    paths = [snapshot_dir / f"{key}.joblib" for key in sorted({entry["prices_hash"] for entry in saved["datasets"].values()})]
    if not paths and (batch_dir / "simulation_prices.joblib").is_file():
        paths.append(batch_dir / "simulation_prices.joblib")
    paths.extend(snapshot_paths or [])
    snapshots = {}
    for candidate in paths:
        prices = load_simulation_prices(batch_dir, candidate, reference)
        fingerprint = dataset_content_hash(prices)
        if Path(candidate).parent == snapshot_dir and Path(candidate).stem != fingerprint:
            raise ValueError("Pinned simulation price snapshot changed")
        snapshots[fingerprint] = prices
    manifest = json.loads((batch_dir / "batch.json").read_text(encoding="utf-8"))
    protocol = manifest["settings"]["protocol"]
    configurations = {item["dataset_cache_file"]: ModelConfig.from_dict(item["config"]) for item in metadata}
    assignments = dict(saved["datasets"])
    for name, config in configurations.items():
        cache = dataset_path(config, protocol)
        if cache.name != name or not cache.is_file():
            raise ValueError(f"Missing or incompatible original dataset: {name}")
        cached = joblib.load(cache)
        if joblib.hash(cached["specification"]) != joblib.hash(dataset_specification(config, protocol)):
            raise ValueError(f"Incompatible dataset specification: {name}")
        data = cached["evaluation_data"]
        key = joblib.hash(dataset_specification(config, protocol))
        anchor = checked_dataset_entry(data, config, protocol, manifest["datasets"][key])
        previous = assignments.get(name)
        if previous and previous["dataset_hash"] != anchor["dataset_hash"]:
            raise ValueError(f"Original dataset changed: {name}")
        candidates = [previous["prices_hash"]] if previous else list(snapshots)
        match = next((fingerprint for fingerprint in candidates if simulation_prices_match(snapshots[fingerprint], data["test_df"])), None)
        if match is None:
            raise ValueError(f"No matching frozen prices for {name}; provide --price-snapshots")
        assignments[name] = {"dataset_hash": anchor["dataset_hash"], "prices_hash": match}
        print(f"Verified dataset prices: {name} -> {match[:12]}", flush=True)
        del data, cached
    for fingerprint, prices in snapshots.items():
        destination = snapshot_dir / f"{fingerprint}.joblib"
        if not destination.exists():
            write_joblib(destination, {
                "prices": prices, "periods": reference["evaluation_periods"],
                "prices_hash": fingerprint, "prices_hash_method": DATASET_HASH_METHOD
            })
    updated = {"format": 1, "datasets": assignments}
    if updated != saved or not path.exists():
        write_json(path, updated)
    return snapshots, {name: assignments[name] for name in configurations}


def build_strategy_grid(task, *, entry_thresholds=(0.6,), exit_thresholds=(0.5,),fee_rates=(0.001,), slippage_rates=(0.0,), position_fractions=(1.0,),min_net_returns=(0.0,)):
    if task not in TASKS:
        raise ValueError("Unsupported strategy task")
    thresholds = (
        [(entry, exit) for entry, exit in product(entry_thresholds, exit_thresholds) if exit < entry]
        if task == "classification" else [(0.6, 0.5)]
    )
    minimums = (0.0,) if task == "classification" else min_net_returns
    strategies = {}
    for (entry, exit), fee, slippage, fraction, minimum in product(thresholds, fee_rates, slippage_rates, position_fractions, minimums):
        strategy = StrategyConfig(confidence_threshold=float(entry), exit_threshold=float(exit), fee_rate=float(fee), slippage_rate=float(slippage), position_fraction=float(fraction), min_net_return=float(minimum))
        strategies[stable_hash(asdict(strategy))] = strategy
    if not strategies:
        raise ValueError("No valid strategy combinations; exit threshold must be below entry")
    return list(strategies.values())


def simulate_saved_experiment(directory, prices, strategy_config, initial_cash=10000, *, tickers=None, sources=None, prices_hash=None, benchmark_cache=None):
    directory = Path(directory)
    metadata = checked_report(directory)
    config = ModelConfig.from_dict(metadata["config"])
    predictions = pd.read_csv(directory / "predictions.csv.gz", float_precision="round_trip")
    if tickers is not None:
        predictions = predictions.loc[predictions["ticker"].isin(tickers)]
    if sources is not None:
        predictions = predictions.loc[predictions["prediction_source"].isin(sources)]
    prices_hash = dataset_content_hash(prices) if prices_hash is None else prices_hash
    benchmark_cache = {} if benchmark_cache is None else benchmark_cache
    method = metadata.get("evaluation_method", "single")
    common = {
        "evaluation_id": metadata["evaluation_id"], "method": method,
        "method_variant": method_variant(metadata.get("runner_job", {"method": method, **metadata})),
        "algorithm": config.algorithm,
        "task": config.task, "horizon": config.horizon,
        "feature_groups": "+".join(config.feature_groups), "seed": config.random_state,
        "initial_cash": float(initial_cash), "prices_hash": prices_hash,
        "strategy_id": stable_hash(asdict(strategy_config)), **asdict(strategy_config)
    }
    rows = []
    for (ticker, source), group in predictions.groupby(["ticker", "prediction_source"]):
        group = group.sort_values("next_date")
        if group["test_group"].nunique() != 1:
            raise ValueError(f"Mixed cohort labels for {ticker}")
        quotes = prices[ticker]
        window = prepare_simulation_prices(quotes, group["next_date"].min(), group["target_end_date"].max(),
                                           calendar_name=DEFAULT_MARKET_CALENDAR)
        entries = window["open"].reindex(pd.to_datetime(group["next_date"])).to_numpy(dtype=float)
        exits = window["open"].reindex(pd.to_datetime(group["target_end_date"])).to_numpy(dtype=float)
        if not np.allclose(exits / entries - 1, group["target_return"].to_numpy(dtype=float), rtol=1e-6, atol=1e-9):
            raise ValueError(f"{ticker}: Prices do not match saved target returns")
        model = run_backtest(group, quotes, config, strategy_config, initial_cash)
        key = (
            ticker, str(window.index[0]), str(window.index[-1]), float(initial_cash),
            strategy_config.fee_rate, strategy_config.slippage_rate, prices_hash
        )
        if key not in benchmark_cache:
            benchmark = run_buy_and_hold(window, strategy_config, initial_cash)
            benchmark_cache[key] = {
                name: benchmark[name] for name in ("total_return", "max_drawdown", "sharpe", "cagr")
            }
        benchmark = benchmark_cache[key]
        rows.append({
            **common, "ticker": ticker, "test_group": group["test_group"].iloc[0],
            "prediction_source": source,
            "start_date": window.index[0].date().isoformat(),
            "end_date": window.index[-1].date().isoformat(),
            "model_return": model["total_return"], "buy_hold_return": benchmark["total_return"],
            "excess_return": model["total_return"] - benchmark["total_return"],
            "model_drawdown": model["max_drawdown"], "buy_hold_drawdown": benchmark["max_drawdown"],
            "model_sharpe": model["sharpe"], "buy_hold_sharpe": benchmark["sharpe"],
            "model_cagr": model["cagr"], "buy_hold_cagr": benchmark["cagr"],
            "model_exposure": model["market_exposure"],
            "transactions": model["total_transactions"], "final_value": model["final_value"],
            "profitable_trades": model["profitable_trades"], "win_rate": model["win_rate"]
        })
    return pd.DataFrame(rows)


def summarize_financial(report):
    if report.empty:
        return pd.DataFrame(), pd.DataFrame()
    keys = METRIC_GROUPS + [
        "strategy_id", "initial_cash", "confidence_threshold", "exit_threshold",
        "fee_rate", "slippage_rate", "position_fraction", "min_net_return", "prices_hash"
    ]
    metrics = [
        "model_return", "buy_hold_return", "excess_return", "model_drawdown",
        "buy_hold_drawdown", "model_sharpe", "buy_hold_sharpe",
        "model_exposure", "transactions"
    ]
    per_seed = []
    for key, group in report.groupby(keys + ["seed"], dropna=False):
        row = dict(zip(keys + ["seed"], key))
        row.update({
            "cases": len(group), "tickers": group["ticker"].nunique(),
            "wins_vs_buy_hold": int(group["excess_return"].gt(0).sum()),
            "profitable_cases": int(group["model_return"].gt(0).sum()),
            "win_fraction": group["excess_return"].gt(0).mean()
        })
        for metric in metrics:
            row[f"mean_{metric}"] = group[metric].mean()
        per_seed.append(row)
    seed_report = pd.DataFrame(per_seed)
    rows = []
    for key, group in seed_report.groupby(keys, dropna=False):
        row = dict(zip(keys, key))
        row.update({"seeds": group["seed"].nunique(), "cases": int(group["cases"].sum())})
        for column in ["win_fraction"] + [f"mean_{metric}" for metric in metrics]:
            row[column] = group[column].mean()
            row[f"std_{column}"] = group[column].std()
        rows.append(row)
    return seed_report, pd.DataFrame(rows)


def refresh_financial_reports(finance_dir, manifest):
    finance_dir = Path(finance_dir)
    frames = []
    for entry in manifest["completed"].values():
        if not entry.get("file"):
            continue
        path = finance_dir / entry["file"]
        if file_hash(path) != entry["sha256"]:
            raise ValueError(f"Financial report checksum mismatch: {path}")
        frames.append(pd.read_csv(path))
    report = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not report.empty:
        write_csv(finance_dir / "financial_results.csv", report)
        per_seed, summary = summarize_financial(report)
        write_csv(finance_dir / "financial_by_seed.csv", per_seed)
        write_csv(finance_dir / "financial_summary.csv", summary)
    return report


def run_simulation_series(batch_dir, *, grid=None, initial_cash=10000, tickers=None, sources=None, fail_fast=False, price_snapshots=None):
    batch_dir = Path(batch_dir)
    initial_cash = float(initial_cash)
    if not np.isfinite(initial_cash) or initial_cash <= 0:
        raise ValueError("Initial cash must be finite and positive")
    grid = {} if grid is None else grid
    for task in TASKS:
        build_strategy_grid(task, **grid)
    directories = report_directories(batch_dir)
    if not directories:
        raise ValueError("No experiments to simulate")
    metadata = {path.name: checked_report(path) for path in directories}
    reference = metadata[directories[0].name]
    unseen_only = reference.get("unseen_only", False)
    if unseen_only and tickers is None:
        tickers = reference["evaluation_cohorts"]["unseen_tickers"]
    price_sources, dataset_prices = load_simulation_price_sources(batch_dir, list(metadata.values()), price_snapshots)
    if tickers is not None and any(set(tickers) - set(prices) for prices in price_sources.values()):
        raise ValueError("Selected simulation tickers are absent from the price snapshot")
    settings = {
        "grid": grid, "initial_cash": initial_cash, "tickers": sorted(set(tickers)) if tickers else None,
        "sources": sorted(set(sources)) if sources else None, "dataset_prices": dataset_prices,
        "prices_hash_method": DATASET_HASH_METHOD,
        "code_fingerprint": code_fingerprint(),
        "prediction_hashes": {
            path.name: file_hash(path / "predictions.csv.gz") for path in directories
        },
        "metadata_hashes": {path.name: file_hash(path / "metadata.json") for path in directories}
    }
    finance_dir = batch_dir / f"finance_{stable_hash(settings)[:20]}"
    finance_dir.mkdir(exist_ok=True)
    manifest_path = finance_dir / "simulation.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if stable_hash(manifest["settings"]) != stable_hash(settings):
            raise ValueError("Simulation settings changed")
    else:
        manifest = {
            "format": RUNNER_FORMAT, "settings": settings,
            "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "sharpe_policy": dict(SHARPE_POLICY), "completed": {}, "failures": {},
            "aggregation": "independent_single_stock_wallets; equal_weight_tickers_then_seeds",
            "status": "running"
        }
        write_json(manifest_path, manifest)
    benchmark_cache = {}
    expected = 0
    for directory in directories:
        item = metadata[directory.name]
        price_hash = dataset_prices[item["dataset_cache_file"]]["prices_hash"]
        prices = price_sources[price_hash]
        job_sources = sources
        if unseen_only and sources is None:
            job_sources = ["model"]
            if item["config"]["algorithm"] == "random_forest":
                job_sources.append("linear_baseline")
        for strategy in build_strategy_grid(item["config"]["task"], **grid):
            strategy_id = stable_hash(asdict(strategy))
            identifier = f"{directory.name}_{strategy_id[:20]}"
            expected += 1
            destination = finance_dir / f"{identifier}.csv"
            entry = manifest["completed"].get(identifier)
            if entry and entry.get("empty"):
                continue
            if entry and destination.exists() and file_hash(destination) == entry["sha256"]:
                continue
            try:
                report = simulate_saved_experiment(directory, prices, strategy, initial_cash, tickers=tickers, sources=job_sources, prices_hash=price_hash, benchmark_cache=benchmark_cache)
                if report.empty:
                    manifest["completed"][identifier] = {"empty": True, "file": None}
                else:
                    write_csv(destination, report)
                    manifest["completed"][identifier] = {
                        "file": destination.name, "sha256": file_hash(destination), "rows": len(report)
                    }
                manifest["failures"].pop(identifier, None)
                write_json(manifest_path, manifest)
                print(f"Simulated {directory.name} | strategy={strategy_id[:12]}", flush=True)
            except Exception as error:
                manifest["completed"].pop(identifier, None)
                manifest["failures"][identifier] = record_failure(finance_dir, identifier, "simulate", error)
                write_json(manifest_path, manifest)
                if fail_fast:
                    raise
    report = refresh_financial_reports(finance_dir, manifest)
    manifest.update({
        "expected": expected, "status": "completed" if len(manifest["completed"]) == expected else "incomplete",
        "updated_at": pd.Timestamp.now(tz="UTC").isoformat()
    })
    if report.empty and manifest["status"] == "completed":
        manifest["status"] = "empty"
    write_json(manifest_path, manifest)
    print(f"Financial rows: {len(report)}")
    print(f"Financial results: {finance_dir}")
    return report, finance_dir


def parse_feature_sets(values):
    aliases = {
        "all": FEATURE_SETS[-1],
        "context": ("technical", "market", "sector", "calendar")
    }
    result = []
    for value in values:
        groups = aliases[value] if value in aliases else tuple(value.split("+"))
        get_feature_columns(groups)
        ModelConfig(algorithm="random_forest", task="classification", feature_groups=groups)
        if list(groups) not in result:
            result.append(list(groups))
    return result


def make_settings(args):
    full = args.suite != "smoke"
    protocol = default_protocol()
    for name in protocol["periods"]:
        value = getattr(args, name, None)
        if value is not None:
            protocol["periods"][name] = value
    validate_evaluation_dates(**protocol["periods"])
    seen, unseen = normalize_evaluation_tickers(args.seen_tickers if args.seen_tickers is not None else protocol["seen_tickers"], args.unseen_tickers if args.unseen_tickers is not None else protocol["unseen_tickers"])
    if set(seen + unseen) - set(protocol["sector_assignments"]):
        raise ValueError("Select tickers from evaluation_universe.py")
    protocol.update({
        "seen_tickers": seen, "unseen_tickers": unseen,
        "dataset_version": args.dataset_version if args.dataset_version is not None else DATASET_VERSION
    })
    if type(protocol["dataset_version"]) is not int or protocol["dataset_version"] < 1:
        raise ValueError("Dataset version must be a positive integer")
    algorithms = list(dict.fromkeys(args.algorithms or ALGORITHMS))
    methods = list(dict.fromkeys(args.methods or ("single",)))
    if full and methods == ["single"] and unseen:
        protocol["unseen_only"] = True
    parameters = {}
    for algorithm in algorithms:
        options = {}
        if algorithm == "random_forest":
            options["n_estimators"] = args.rf_estimators
        elif algorithm == "lightgbm":
            options = {"n_estimators": args.lgbm_estimators, "patience": args.patience}
        else:
            options = {
                "epochs": args.epochs, "learning_rate": args.learning_rate,
                "batch_size": args.batch_size, "patience": args.patience
            }
        parameters[algorithm] = resolve_training_parameters(ModelConfig(algorithm=algorithm, task="classification"), **options)
    intervals = list(dict.fromkeys(args.retrain_intervals or [20]))
    if any(interval < 1 for interval in intervals):
        raise ValueError("Retrain intervals must be positive")
    fraction = 0.2 if args.validation_fraction is None else args.validation_fraction
    if not np.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("Validation fraction must be between zero and one")
    settings = {
        "protocol": protocol, "algorithms": algorithms, "methods": methods,
        "tasks": list(dict.fromkeys(args.tasks or TASKS)),
        "horizons": list(dict.fromkeys(args.horizons or (HORIZONS if full else (1,)))),
        "seeds": list(dict.fromkeys(args.seeds or (SEEDS if full else (SEEDS[0],)))),
        "feature_sets": (
            parse_feature_sets(args.feature_sets) if args.feature_sets is not None
            else [list(groups) for groups in (FEATURE_SETS if full else [("technical",)])]
        ),
        "parameters": parameters,
        "retrain_intervals": intervals, "validation_fraction": fraction
    }
    build_jobs(settings)
    return settings


def add_selection_arguments(parser):
    parser.add_argument("--suite", choices=("smoke", "full"), help="Zakres konfiguracji (domyślnie full).")
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS)
    parser.add_argument("--tasks", nargs="+", choices=TASKS)
    parser.add_argument("--horizons", nargs="+", type=int)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--feature-sets", nargs="+", metavar="GROUPS")
    parser.add_argument("--seen-tickers", nargs="+")
    parser.add_argument("--unseen-tickers", nargs="*")
    for name in EVALUATION_PERIODS:
        parser.add_argument("--" + name.replace("_", "-"))
    parser.add_argument("--dataset-version", type=int)
    parser.add_argument("--rf-estimators", type=int)
    parser.add_argument("--lgbm-estimators", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--retrain-intervals", nargs="+", type=int)
    parser.add_argument("--validation-fraction", type=float)


def add_financial_arguments(parser):
    parser.add_argument("--entry-thresholds", nargs="+", type=float, default=[0.52, 0.55, 0.60])
    parser.add_argument("--exit-thresholds", nargs="+", type=float, default=[0.40, 0.45, 0.50])
    parser.add_argument("--fee-rates", nargs="+", type=float, default=[0.001])
    parser.add_argument("--slippage-rates", nargs="+", type=float, default=[0.0])
    parser.add_argument("--position-fractions", nargs="+", type=float, default=[1.0])
    parser.add_argument("--min-net-returns", nargs="+", type=float, default=[0.0])
    parser.add_argument("--initial-cash", type=float, default=10000)
    parser.add_argument("--tickers", nargs="+")
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--price-snapshots", nargs="+", type=Path)


def build_parser():
    parser = argparse.ArgumentParser(description="Bez argumentów uruchamia pełny eksperyment: trening i symulacje.")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Pokaż konfiguracje bez odczytu bazy i treningu.")
    add_selection_arguments(plan)
    for name in ("train", "all"):
        command = commands.add_parser(name, help="Trening i raporty." if name == "train" else "Trening, a następnie symulacje.")
        add_selection_arguments(command)
        command.add_argument("--batch", type=Path)
        command.add_argument("--resume", type=Path, metavar="BATCH")
        command.add_argument("--fail-fast", action="store_true")
        if name == "all":
            add_financial_arguments(command)
    simulate = commands.add_parser("simulate", help="Symulacje zapisanych prognoz, bez treningu.")
    simulate.add_argument("--batch", type=Path, required=True)
    simulate.add_argument("--fail-fast", action="store_true")
    add_financial_arguments(simulate)
    summarize = commands.add_parser("summarize", help="Odbuduj raporty zbiorcze zapisanej serii.")
    summarize.add_argument("--batch", type=Path, required=True)
    resume_check = commands.add_parser("check-resume", help="Sprawdź kod, gotowe raporty i cache bez treningu lub zapisu.")
    resume_check.add_argument("--batch", type=Path, required=True)
    return parser


def financial_grid(args):
    return {
        "entry_thresholds": args.entry_thresholds, "exit_thresholds": args.exit_thresholds,
        "fee_rates": args.fee_rates, "slippage_rates": args.slippage_rates,
        "position_fractions": args.position_fractions, "min_net_returns": args.min_net_returns}


def validate_financial_options(args):
    if not np.isfinite(args.initial_cash) or args.initial_cash <= 0:
        raise ValueError("Initial cash must be finite and positive")
    for task in TASKS:
        build_strategy_grid(task, **financial_grid(args))


def main(argv=None):
    parser = build_parser()
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv or ["all"])
    try:
        if args.command == "check-resume":
            check_resume(args.batch)
            return 0
        if args.command in ("all", "simulate"):
            validate_financial_options(args)
        if args.command == "summarize":
            report = refresh_training_reports(args.batch)
            if report.empty:
                raise ValueError("No completed experiments in the batch")
            for path in sorted(args.batch.glob("finance_*/simulation.json")):
                manifest = json.loads(path.read_text(encoding="utf-8"))
                refresh_financial_reports(path.parent, manifest)
            print(f"Metric rows: {len(report)}")
            return 0
        if args.command == "plan":
            settings = make_settings(args)
            jobs = build_jobs(settings)
            print(f"Configurations: {len(jobs)}")
            print(f"Datasets: {len(settings['feature_sets']) * len(settings['horizons'])}")
            for method in settings["methods"]:
                print(f"{method}: {sum(job['method'] == method for job in jobs)}")
            print(json.dumps(settings, ensure_ascii=False, indent=2))
            return 0
        training_failed = False
        if args.command in ("train", "all"):
            if args.resume is not None:
                if args.batch is not None:
                    raise ValueError("Use either --batch or --resume")
                forbidden = (
                    "methods", "algorithms", "tasks", "horizons", "seeds", "feature_sets",
                    "seen_tickers", "unseen_tickers", "dataset_version", "rf_estimators",
                    "lgbm_estimators", "epochs", "learning_rate", "batch_size", "patience",
                    "retrain_intervals", "validation_fraction"
                ) + tuple(EVALUATION_PERIODS)
                if args.suite not in (None, "smoke") or any(
                    getattr(args, name) is not None for name in forbidden
                ):
                    raise ValueError("Resume restores saved training settings; omit training overrides")
                settings = None
                batch = args.resume
            else:
                settings = make_settings(args)
                batch = args.batch
            _, batch = run_experiment_series(settings=settings, batch_dir=batch, resume=args.resume is not None, fail_fast=args.fail_fast)
            manifest = json.loads((batch / "batch.json").read_text(encoding="utf-8"))
            training_failed = manifest["status"] != "completed"
            if args.command == "train":
                return 1 if training_failed else 0
        else:
            batch = args.batch
        _, directory = run_simulation_series(batch, grid=financial_grid(args), initial_cash=args.initial_cash, tickers=args.tickers, sources=args.sources,
            fail_fast=args.fail_fast, price_snapshots=args.price_snapshots)
        manifest = json.loads((directory / "simulation.json").read_text(encoding="utf-8"))
        return 0 if not training_failed and manifest["status"] == "completed" else 1
    except (ValueError, OSError, KeyError, TypeError, NewsPreparationError) as error:
        print(f"ERROR: {type(error).__name__}: {error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
