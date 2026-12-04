import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import re
from time import perf_counter
from unittest.mock import patch

import joblib
import pandas as pd

from run_experiments import dataset_content_hash, file_hash, write_json
from services.data import data_preparation_service as preparation
from services.prediction import experiment_service as experiments
from services.data.evaluation_universe import (
    ALL_TICKERS, EVALUATION_PERIODS, SECTOR_ASSIGNMENTS,
)
from services.data.feature_schema import get_feature_columns
from services.prediction.model_catalog_service import MODEL_DIRECTORIES, list_saved_models
from services.prediction.model_config import ModelConfig


ROOT = Path(__file__).resolve().parent
ALGORITHMS = ("random_forest", "mlp", "lightgbm")
GROUPS = ("technical", "news", "market", "sector", "calendar")
FEATURE_SETS = [
    subset for size in range(1, len(GROUPS) + 1)
    for subset in combinations(GROUPS, size)
]


def log(message):
    print(message, flush=True)


def variant_key(family, config):
    return (family, config["task"], config["horizon"],
            tuple(sorted(config["feature_groups"])))


def evaluation_periods_match(metadata):
    periods = metadata.get("evaluation_periods", {})
    return (metadata.get("training_cutoff") == EVALUATION_PERIODS["training_cutoff"]
            and all(periods.get(key) == value for key, value in EVALUATION_PERIODS.items()
                    if key != "training_cutoff"))


def completed_variants(cache, model_dirs=None):
    return {
        variant_key(model["family"], model["config"])
        for model in list_saved_models(model_dirs)
        if evaluation_periods_match(model)
        and set(model["train_tickers"]) == set(ALL_TICKERS)
        and model["config"]["random_state"] == 26
        and cache.has_dataset(model.get("gui_dataset"))
    }


def atomic_dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    joblib.dump(value, temporary, compress=3)
    temporary.replace(path)


class DataCache:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.original_prices = preparation.get_stock_data
        self.original_metadata = preparation.fetch_market_metadata
        self.original_news = preparation.load_news_features
        self.original_prepare = preparation.prepare_evaluation_data
        self.last_dataset = None
        self.source_hashes = {
            path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in sorted((ROOT / "services").rglob("*.py"))
        }
        self.code_hash = sha256(json.dumps(self.source_hashes, sort_keys=True).encode()).hexdigest()

    def has_dataset(self, source):
        if not isinstance(source, dict) or source.get("code_hash") != self.code_hash:
            return False
        key = source.get("key")
        if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key):
            return False
        path = self.directory / "datasets" / f"{key}.joblib"
        manifest = path.with_suffix(".json")
        if not path.is_file() or not manifest.is_file():
            return False
        return (json.loads(manifest.read_text(encoding="utf-8")) == source
                and self.dataset_file_hash(path) == source.get("file_sha256"))

    @lru_cache(maxsize=None)
    def dataset_file_hash(self, path):
        return file_hash(path)

    def load_news(self, ticker, start_date, end_date, *, prepare_news, as_of, progress_callback, analyzer=None):
        key = sha256(f"{ticker}|{start_date}|{end_date}".encode()).hexdigest()
        path = self.directory / "news" / f"{key}.joblib"
        if path.exists():
            cached = joblib.load(path)
            if dataset_content_hash({ticker: cached["data"]}) != cached["hash"]:
                raise ValueError(f"Incompatible news cache: {path}")
            return cached["data"]
        data = self.original_news(ticker, start_date, end_date, prepare_news=prepare_news, as_of=as_of,
                                  analyzer=analyzer, progress_callback=progress_callback)
        atomic_dump(path, {"data": data, "hash": dataset_content_hash({ticker: data})})
        return data

    @lru_cache(maxsize=None)
    def prices(self, ticker, interval="1d"):
        key = sha256(f"{ticker}|{interval}".encode()).hexdigest()
        path = self.directory / "prices" / f"{key}.joblib"
        if path.exists():
            saved = joblib.load(path)
            if saved["ticker"] != ticker or saved["interval"] != interval:
                raise ValueError(f"Incompatible price cache: {path}")
            data = saved["data"]
        else:
            data = self.original_prices(ticker, interval=interval, years=None)
        if not isinstance(data, pd.DataFrame) or data.empty:
            raise ValueError(f"No prices for {ticker} in database/cache")
        if not path.exists():
            atomic_dump(path, {"ticker": ticker, "interval": interval, "data": data})
            log(f"Cache cen z DB: {ticker} ({len(data)} wierszy).")
        return data

    def ensure_prices(self, ticker, interval="1d", *, completed_session=None):
        data = self.prices(ticker, interval)
        if completed_session is not None:
            return data["date"].eq(completed_session).any()
        return not data.empty

    def get_prices(self, ticker, interval="1d", years=None):
        if years is not None:
            raise ValueError("GUI training requires full stored price history")
        return self.prices(ticker, interval).copy()

    @lru_cache(maxsize=None)
    def market_metadata(self, ticker):
        key = sha256(ticker.encode()).hexdigest()
        path = self.directory / "market_metadata" / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        metadata = self.original_metadata(ticker)
        preparation.validate_market_metadata(ticker, metadata)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(metadata), encoding="utf-8")
        temporary.replace(path)
        log(f"Cache metadanych rynku: {ticker}.")
        return metadata

    def prepare(self, tickers, validation_start, training_cutoff, test_start, test_end, config, **options):
        spec = {
            "version": 2,
            "sources": self.source_hashes,
            "tickers": list(tickers),
            "periods": [validation_start, training_cutoff, test_start, test_end],
            "scope": config.scope,
            "horizon": config.horizon,
            "feature_groups": list(config.feature_groups),
            "options": {key: value for key, value in options.items()
                        if key != "progress_callback"},
        }
        key = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        if self.last_dataset is not None and self.last_dataset[0] == key:
            return self.last_dataset[1]
        path = self.directory / "datasets" / f"{key}.joblib"
        if path.exists():
            saved = joblib.load(path)
            if saved["spec"] != spec:
                raise ValueError(f"Incompatible dataset cache: {path}")
            data = saved["data"]
            log(f"Wczytano cache danych: H={config.horizon}, {config.feature_groups}.")
        else:
            log(f"Przygotowanie danych: H={config.horizon}, {config.feature_groups}.")
            data = self.original_prepare(tickers, validation_start, training_cutoff, test_start, test_end, config, **options)
        required = (
            "selection_train_df", "validation_df", "final_train_df",
            "test_df", "seen_test_df", "unseen_test_df", "pretest_history_df",
        )
        if any(not isinstance(data.get(name), pd.DataFrame) for name in required):
            raise ValueError("Cached dataset is missing evaluation tables")
        if any(data[name].empty for name in required[:4]):
            raise ValueError("Cached dataset has an empty required evaluation table")
        if data["feature_columns"] != get_feature_columns(config.feature_groups):
            raise ValueError("Cached dataset has incompatible feature columns")
        if (set(data["training_tickers"]) != set(tickers)
                or set(data["unseen_tickers"]) != set(options.get("unseen_tickers") or [])):
            raise ValueError("Cached dataset has incompatible ticker cohorts")
        if not path.exists():
            atomic_dump(path, {"spec": spec, "data": data})
        manifest = path.with_suffix(".json")
        source = {"key": key, "code_hash": self.code_hash, "dataset_hash": dataset_content_hash(data),
                  "file_sha256": file_hash(path)}
        if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != source:
            raise ValueError(f"Dataset changed since it was saved: {path}")
        if not manifest.exists():
            write_json(manifest, source)
        prepared = {**data, "gui_dataset": source}
        self.last_dataset = (key, prepared)
        return prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizons", nargs="+", type=int, choices=(1, 5, 20), default=[1])
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache" / "gui_models")
    parser.add_argument("--status", action="store_true", help="Show progress without training or DB/API calls")
    parser.add_argument("--algorithm", choices=ALGORITHMS)
    parser.add_argument("--task", choices=("classification", "regression"))
    parser.add_argument("--feature-groups", nargs="+", choices=GROUPS)
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()

    if args.model_dir is not None and args.algorithm is None:
        parser.error("--model-dir wymaga --algorithm")

    algorithms = (args.algorithm,) if args.algorithm else ALGORITHMS
    tasks = (args.task,) if args.task else ("classification", "regression")
    feature_sets = FEATURE_SETS
    if args.feature_groups is not None:
        if len(set(args.feature_groups)) != len(args.feature_groups):
            parser.error("Grupy cech nie mogą się powtarzać")
        feature_sets = [tuple(group for group in GROUPS if group in args.feature_groups)]

    model_dirs = None
    if args.model_dir is not None:
        model_dirs = {**MODEL_DIRECTORIES, args.algorithm: args.model_dir}

    horizons = tuple(dict.fromkeys(args.horizons))
    plan = [
        (family, ModelConfig(algorithm=family, task=task, horizon=horizon, feature_groups=features, random_state=26))
        for horizon, features, task, family in product(horizons, feature_sets, tasks, algorithms)
    ]
    planned = {variant_key(family, config.to_dict()) for family, config in plan}
    cache = DataCache(args.cache_dir)
    completed = completed_variants(cache, model_dirs) & planned
    counts = Counter(key[0] for key in completed)
    log(f"Gotowe: {len(completed)}/{len(planned)}; pozostalo: {len(planned) - len(completed)}.")
    for family in ALGORITHMS:
        log(f"  {family}: {counts[family]}")
    if args.status or completed == planned:
        return

    with patch.object(preparation, "ensure_stock_data", cache.ensure_prices), \
            patch.object(preparation, "get_stock_data", cache.get_prices), \
            patch.object(preparation, "fetch_market_metadata", cache.market_metadata), \
            patch.object(preparation, "load_news_features", cache.load_news), \
            patch.object(experiments, "prepare_evaluation_data", cache.prepare):
        for family, config in plan:
            key = variant_key(family, config.to_dict())
            if key in completed:
                continue
            log(f"\nTrening: {family}, {config.task}, H={config.horizon}, {config.feature_groups}")
            started = perf_counter()
            options = {
                **EVALUATION_PERIODS,
                "tickers": list(ALL_TICKERS),
                "config": config,
                "news_start": EVALUATION_PERIODS["train_start"],
                "sector_assignments": SECTOR_ASSIGNMENTS,
                "prepare_news": False,
                "save_model": True,
                "model_dir": args.model_dir,
                "progress_callback": log,
            }
            result = experiments.run_model_evaluation(**options)
            completed.add(key)
            log(f"Zapisano: {result['metadata']['model_id']} ({perf_counter() - started:.1f} s).")
            log(f"Postep: {len(completed)}/{len(planned)}; pozostalo: {len(planned) - len(completed)}.")
            del result


if __name__ == "__main__":
    main()
