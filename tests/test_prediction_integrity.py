from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

import build_gui_models
import run_experiments as runner
from services.data import data_preparation_service as preparation, data_updater
from services.data.dataset_service import prepare_dataset
from services.data.feature_schema import NEWS_FEATURE_COLUMNS, get_feature_columns
from services.data.prediction_time_service import build_market_schedule, market_session_dates
from services.prediction.model_config import ModelConfig
from services.prediction.simulator_service import calculate_trades_stats, prepare_simulation_prices


def stock_fixture(ticker="AAPL", calendar="NYSE"):
    dates = market_session_dates("2024-10-01", "2026-03-03", calendar)
    random = np.random.default_rng(10)
    opening = 100 * np.exp(np.cumsum(random.normal(0, 0.02, len(dates))))
    closing = opening * np.exp(random.normal(0, 0.01, len(dates)))
    return pd.DataFrame({
        "ticker": ticker, "date": dates.strftime("%Y-%m-%d"), "open": opening, "close": closing,
        "high": np.maximum(opening, closing) * 1.01, "low": np.minimum(opening, closing) * 0.99,
        "volume": random.integers(10000, 12000, len(dates)),
    })


def news_fixture():
    schedule = build_market_schedule("2024-10-01", "2026-03-03")
    dates = pd.Series(schedule.index.strftime("%Y-%m-%d"))
    data = pd.DataFrame({
        "date": dates, "execution_date": dates.shift(-1),
        "decision_at": (schedule["market_open"].shift(-1) - pd.Timedelta(minutes=5)).to_numpy(),
    })
    data[NEWS_FEATURE_COLUMNS] = 0.0
    return data


class PredictionTimeTests(TestCase):
    def setUp(self):
        self.config = ModelConfig("random_forest", "classification")
        self.columns = get_feature_columns(self.config.feature_groups)

    def test_latest_uses_last_completed_session_at_as_of(self):
        result, window = preparation.prepare_latest_prediction_data(
            stock_fixture(), self.config, self.columns, "2025-05-01", ticker="AAPL",
            as_of="2026-02-26T22:00:00Z",
        )
        self.assertEqual(result.iloc[-1]["date"], "2026-02-26")
        self.assertEqual(window["execution_date"], "2026-02-27")

    def test_intraday_candle_does_not_trigger_next_sessions_forecast(self):
        with self.assertRaisesRegex(ValueError, "already opened"):
            preparation.prepare_latest_prediction_data(
                stock_fixture(), self.config, self.columns, "2025-05-01", ticker="AAPL",
                as_of="2026-02-26T18:00:00Z",
            )

    def test_latest_refresh_requires_finalized_quote_even_if_intraday_row_was_saved(self):
        quotes = stock_fixture()
        date = "2026-02-26"
        finalized = quotes.loc[quotes["date"].eq(date)]
        with (patch.object(data_updater, "get_connection") as connection,
              patch.object(data_updater, "fetch_stock_data", side_effect=[quotes.iloc[:0], finalized]) as fetch,
              patch.object(data_updater, "save_stock_data") as save,
              patch.dict(data_updater._closed_downloads, clear=True)):
            connection.return_value.cursor.return_value.fetchone.return_value = date, date
            self.assertFalse(data_updater.ensure_stock_data("AAPL", completed_session=date))
            self.assertTrue(data_updater.ensure_stock_data("AAPL", completed_session=date))
            self.assertTrue(data_updater.ensure_stock_data("AAPL", completed_session=date))
            self.assertEqual(fetch.call_count, 2)
            save.assert_called_once_with(finalized)

    def test_latest_uses_tickers_calendar(self):
        with patch.object(preparation, "fetch_market_metadata", return_value={
            "exchangeName": "WSE", "exchangeTimezoneName": "Europe/Warsaw", "instrumentType": "EQUITY",
        }):
            result, window = preparation.prepare_latest_prediction_data(
                stock_fixture("PKO.WA", "XWAR"), self.config, self.columns, "2025-05-01",
                ticker="PKO.WA", as_of="2026-02-26T18:00:00Z",
            )
        self.assertEqual(result.iloc[-1]["date"], "2026-02-26")
        self.assertEqual(window["execution_date"], "2026-02-27")

    def test_gap_cannot_move_entry_or_horizon_and_cannot_be_simulated(self):
        prices = stock_fixture()
        bad = prices.loc[prices["date"].ne("2025-05-23")]
        complete = prepare_dataset(prices, horizon=5).set_index("date")
        reduced = prepare_dataset(bad, horizon=5).set_index("date")
        self.assertIn("2025-05-22", complete.index)
        self.assertNotIn("2025-05-22", reduced.index)
        pd.testing.assert_frame_equal(reduced[["next_date", "target_end_date"]],
                                      complete.loc[reduced.index, ["next_date", "target_end_date"]])
        with self.assertRaisesRegex(ValueError, "pełnych notowań"):
            prepare_simulation_prices(bad, "2025-05-20", "2025-05-29", calendar_name="NYSE")

    def test_news_attached_to_another_entry_date_is_excluded(self):
        prices, news = stock_fixture(), news_fixture()
        news.loc[news["date"].eq("2025-05-22"), "execution_date"] = "2025-05-27"
        prepared = prepare_dataset(prices, feature_groups=("technical", "news"), news_features=news)
        self.assertNotIn("2025-05-22", set(prepared["date"]))

    def test_trade_stats_distinguish_zero_and_empty(self):
        self.assertEqual(calculate_trades_stats([{"profit": 1}, {"profit": 0}, {"profit": -1}]), (1, 1, 1 / 3))
        self.assertEqual(calculate_trades_stats([]), (0, 0, None))


class SnapshotTests(TestCase):
    def test_default_series_matches_the_thesis_protocol(self):
        args = runner.build_parser().parse_args(["all"])
        settings = runner.make_settings(args)
        protocol = settings["protocol"]

        self.assertEqual(protocol["seen_tickers"], list(runner.SEEN_TICKERS))
        self.assertEqual(protocol["unseen_tickers"], list(runner.UNSEEN_TICKERS))
        self.assertEqual(protocol["periods"], runner.EVALUATION_PERIODS)
        self.assertTrue(protocol["unseen_only"])
        self.assertEqual(settings["methods"], ["single"])
        self.assertEqual(settings["seeds"], [8, 13, 26])
        self.assertEqual(settings["horizons"], [1, 5, 20])
        self.assertEqual(settings["feature_sets"], [list(groups) for groups in runner.FEATURE_SETS])
        self.assertEqual(len(runner.build_jobs(settings)), 378)

        grid = runner.financial_grid(args)
        self.assertEqual(grid["entry_thresholds"], [0.52, 0.55, 0.60])
        self.assertEqual(grid["exit_thresholds"], [0.40, 0.45, 0.50])
        self.assertEqual(len(runner.build_strategy_grid("classification", **grid)), 9)
        self.assertEqual(len(runner.build_strategy_grid("regression", **grid)), 1)

    def test_unseen_only_series_accepts_training_companies_without_test_observations(self):
        args = runner.build_parser().parse_args([
            "plan", "--seen-tickers", "AAPL", "--unseen-tickers", "MSFT", "--train-start", "2025-01-01",
            "--validation-start", "2025-03-01", "--training-cutoff", "2025-05-01",
            "--test-start", "2025-06-01", "--test-end", "2025-12-01", "--rf-estimators", "3",
        ])
        settings = runner.make_settings(args)
        training_prices = stock_fixture()
        training_news = news_fixture()
        prices = {
            "AAPL": training_prices.loc[training_prices["date"].le("2025-05-01")],
            "MSFT": stock_fixture("MSFT"),
        }
        news = {
            "AAPL": training_news.loc[training_news["date"].le("2025-05-01")],
            "MSFT": news_fixture(),
        }
        config = ModelConfig("random_forest", "classification", feature_groups=("technical", "news"))
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (patch.object(runner, "DATASET_DIR", root / "datasets"),
                  patch.object(runner, "load_context_data", return_value=(None, {}, {})),
                  patch.object(runner, "ensure_stock_data", return_value=True),
                  patch.object(runner, "get_stock_data", side_effect=lambda ticker, **options: prices[ticker]),
                  patch.object(runner, "load_news_features", side_effect=lambda ticker, *args, **options: news[ticker])):
                metrics, batch = runner.run_experiment_series(
                    [config], settings=settings, batch_dir=root / "batch", fail_fast=True,
                )
                self.assertEqual(set(metrics["test_group"]), {"unseen"})
                self.assertEqual(len(metrics), 3)
                manifest = runner.check_resume(batch)
                prepared = runner.load_training_snapshot(batch, manifest["settings"]["protocol"])
                self.assertEqual(prepared["stock_data"]["AAPL"]["date"].max(), "2025-05-01")
                predictions = next(batch.glob("evaluation_*/predictions.csv.gz"))
                self.assertEqual(set(pd.read_csv(predictions)["ticker"]), {"MSFT"})
                finance, _ = runner.run_simulation_series(batch, fail_fast=True)
                self.assertEqual(set(finance["ticker"]), {"MSFT"})
                self.assertEqual(set(finance["prediction_source"]), {"model", "linear_baseline"})

    def test_new_series_pins_news_and_uses_matching_rows(self):
        prices = {ticker: stock_fixture(ticker) for ticker in ("AAPL", "MSFT")}
        args = runner.build_parser().parse_args([
            "plan", "--seen-tickers", "AAPL", "--unseen-tickers", "MSFT", "--train-start", "2025-01-01",
            "--validation-start", "2025-03-01", "--training-cutoff", "2025-05-01",
            "--test-start", "2025-06-01", "--test-end", "2025-12-01", "--rf-estimators", "3",
        ])
        settings = runner.make_settings(args)
        configs = [
            ModelConfig("random_forest", "classification", feature_groups=groups)
            for groups in (("technical",), ("technical", "news"))
        ]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (patch.object(runner, "DATASET_DIR", root / "datasets"),
                  patch.object(runner, "load_context_data", return_value=(None, {}, {})),
                  patch.object(runner, "ensure_stock_data", return_value=True),
                  patch.object(runner, "get_stock_data", side_effect=lambda ticker, **options: prices[ticker]),
                  patch.object(runner, "load_news_features", return_value=news_fixture()) as news,
                  patch.object(preparation, "load_news_features", side_effect=AssertionError("Live news access"))):
                _, batch_dir = runner.run_experiment_series(configs, settings=settings, batch_dir=root / "batch",
                                                            fail_fast=True)
                manifest = runner.check_resume(batch_dir)
                protocol = manifest["settings"]["protocol"]
                self.assertEqual(news.call_count, 2)
                self.assertEqual(manifest["status"], "completed")
                self.assertEqual(len(set(manifest["observation_hashes"].values())), 1)
                self.assertTrue(all(job["protocol_hash"] == runner.stable_hash(protocol) for job in manifest["jobs"]))
                finance, finance_dir = runner.run_simulation_series(
                    batch_dir, tickers=["MSFT"], sources=["model"], fail_fast=True,
                )
                self.assertEqual(len(finance), 2)
                self.assertEqual(set(finance["ticker"]), {"MSFT"})
                self.assertTrue((finance_dir / "financial_results.csv").is_file())
                damaged = runner.load_training_snapshot(batch_dir, protocol)
                damaged["news_data"]["AAPL"].loc[0, "news_count"] = 1
                runner.write_joblib(batch_dir / "training_prices.joblib", damaged)
                with self.assertRaisesRegex(ValueError, "Frozen news features changed"):
                    runner.load_training_snapshot(batch_dir, protocol)

    def test_gui_anchors_train_data_and_reuses_pinned_news(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = build_gui_models.DataCache(root / "first")
            periods = ["2025-01-01", "2025-05-01", "2025-06-01", "2025-12-01"]
            config = ModelConfig("random_forest", "classification")
            prepared = prepare_dataset(stock_fixture(), horizon=1)
            data = preparation.split_evaluation_data(prepared, *periods)
            data.update(seen_test_df=data["test_df"], unseen_test_df=prepared.iloc[:0],
                        training_tickers=["AAPL"], unseen_tickers=[], feature_columns=get_feature_columns(("technical",)))
            with patch.object(cache, "original_prepare", return_value=data):
                source = cache.prepare(["AAPL"], *periods, config)["gui_dataset"]
            self.assertTrue(cache.has_dataset(source))
            self.assertFalse(build_gui_models.DataCache(root / "second").has_dataset(source))
            with patch.object(cache, "original_news", return_value=news_fixture()) as source_news:
                for _ in range(2):
                    cache.load_news("AAPL", "2025-01-01", "2025-12-01", prepare_news=False,
                                    as_of=pd.Timestamp("2026-01-01T00:00Z"), progress_callback=None)
            self.assertEqual(source_news.call_count, 1)
