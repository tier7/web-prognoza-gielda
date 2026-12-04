from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Lock
from time import monotonic
from uuid import uuid4

import numpy as np
import pandas as pd

from services.data.feature_schema import FEATURE_GROUPS
from services.prediction.model_service import predict_model


BACKGROUND_ROWS = 8
SUMMARY_ROWS = 32
PERMUTATIONS = 3


def sample_positions(size, limit):
    return np.linspace(0, size - 1, min(size, limit), dtype=int).tolist()


class ExplanationContext:
    def __init__(self, model, scaler, metadata, config, predictions, ticker, *, background=None, date_column="next_date", background_scope="simulation_period"):
        self.model = model
        self.scaler = scaler
        self.metadata = deepcopy(metadata)
        self.config = config
        self.ticker = ticker
        self.columns = list(metadata["feature_columns"])
        frame = predictions.sort_values(date_column).reset_index(drop=True)
        self.features = frame[self.columns].astype(float).copy()
        self.dates = pd.to_datetime(frame[date_column]).dt.strftime("%Y-%m-%d").tolist()
        self.feature_dates = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d").tolist()
        self.output_column = "probability_up" if config.task == "classification" else "predicted_return"
        self.outputs = frame[self.output_column].to_numpy(dtype=float).copy()

        if frame.empty or len(set(self.dates)) != len(self.dates):
            raise ValueError("SHAP requires unique prediction sessions")
        if not np.isfinite(self.features.to_numpy()).all() or not np.isfinite(self.outputs).all():
            raise ValueError("SHAP requires finite features and predictions")

        self.background_scope = background_scope
        self.background_dates = []
        if background is None:
            self.background = self.features.iloc[sample_positions(len(frame), BACKGROUND_ROWS)].copy()
        else:
            background = background.sort_values("date").tail(BACKGROUND_ROWS).copy()
            self.background_dates = pd.to_datetime(background["date"]).dt.strftime("%Y-%m-%d").tolist()
            if any(date >= min(self.feature_dates) for date in self.background_dates):
                raise ValueError("SHAP background must precede the forecast session")
            self.background = background[self.columns].astype(float).copy()
            if self.background.empty or not np.isfinite(self.background.to_numpy()).all():
                raise ValueError("No complete historical features for SHAP background")
        self.groups = {column: group for group, columns in FEATURE_GROUPS.items() for column in columns}
        self.rows = {}
        self.jobs = OrderedDict()
        self.created_at = monotonic()

    def predict(self, values):
        frame = pd.DataFrame(np.asarray(values), columns=self.columns)
        frame["date"] = np.arange(len(frame))
        results = predict_model(self.model, frame, self.columns, self.config, self.scaler)
        values = results[self.output_column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError("Model returned invalid predictions during SHAP analysis")
        return values

    def info(self):
        return {
            "model_id": self.metadata["model_id"],
            "ticker": self.ticker,
            "task": self.config.task,
            "horizon": self.config.horizon,
            "output": self.output_column,
            "method": "permutation",
            "permutations": PERMUTATIONS,
            "seed": self.config.random_state,
            "background_scope": self.background_scope,
            "background_dates": list(self.background_dates),
            "background_rows": len(self.background),
            "total_rows": len(self.features),
            "start_date": self.dates[0],
            "end_date": self.dates[-1]}

    def calculate(self, positions, progress):
        import shap

        masker = shap.maskers.Independent(self.background, max_samples=BACKGROUND_ROWS)
        for completed, position in enumerate(positions, start=1):
            if position not in self.rows:
                seed = (self.config.random_state + position) % (2 ** 32)
                explainer = shap.PermutationExplainer(self.predict, masker, seed=seed)
                explanation = explainer(self.features.iloc[[position]],max_evals=PERMUTATIONS * (2 * len(self.columns) + 1),silent=True)
                contributions = np.asarray(explanation.values, dtype=float).reshape(-1)
                base = float(np.asarray(explanation.base_values).reshape(-1)[0])
                prediction = float(self.predict(self.features.iloc[[position]])[0])
                error = abs(base + contributions.sum() - prediction)
                if (not np.isfinite(contributions).all() or not np.isfinite(base)
                    or not np.isclose(prediction, self.outputs[position], atol=1e-6, rtol=1e-5)
                    or error > 1e-5):
                    raise ValueError("SHAP does not reconstruct the simulated prediction")
                self.rows[position] = {
                    "date": self.dates[position],
                    "feature_date": self.feature_dates[position],
                    "base_value": base,
                    "prediction": prediction,
                    "additivity_error": float(error),
                    "features": [
                        {"feature": column, "group": self.groups.get(column, "other"),
                         "value": float(self.features.iloc[position][column]), "contribution": float(value)}
                        for column, value in zip(self.columns, contributions)
                    ]
                }
            progress(completed, len(positions))
        return {**self.info(), "shap_version": shap.__version__}

    def explain(self, date, progress):
        position = self.dates.index(date)
        info = self.calculate([position], progress)
        return {**info, "scope": "session", **self.rows[position]}

    def summarize(self, progress):
        positions = sample_positions(len(self.features), SUMMARY_ROWS)
        info = self.calculate(positions, progress)
        features = []
        groups = {}
        for column_index, column in enumerate(self.columns):
            points = [
                {"date": self.dates[position],
                 "value": self.rows[position]["features"][column_index]["value"],
                 "contribution": self.rows[position]["features"][column_index]["contribution"]}
                for position in positions]
            importance = float(np.mean([abs(point["contribution"]) for point in points]))
            group = self.groups.get(column, "other")
            groups[group] = groups.get(group, 0.0) + importance
            features.append({"feature": column, "group": group, "importance": importance, "points": points})

        return {
            **info, "scope": "period", "sample_rows": len(positions),
            "sample_method": "evenly_spaced_sessions",
            "features": sorted(features, key=lambda item: item["importance"], reverse=True),
            "groups": sorted([{"group": group, "importance": value} for group, value in groups.items()],key=lambda item: item["importance"], reverse=True)
        }


class ExplanationStore:
    def __init__(self, *, max_contexts=2, ttl_seconds=1800):
        self.max_contexts = max_contexts
        self.ttl_seconds = ttl_seconds
        self.contexts = OrderedDict()
        self.lock = Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shap")
        self.pending = 0

    def _prune(self):
        for token, context in list(self.contexts.items()):
            if monotonic() - context.created_at >= self.ttl_seconds:
                del self.contexts[token]

    def register(self, model, scaler, metadata, config, predictions, ticker, **context_options):
        context = ExplanationContext(model, scaler, metadata, config, predictions, ticker, **context_options)
        token = uuid4().hex
        with self.lock:
            self._prune()
            while len(self.contexts) >= self.max_contexts:
                self.contexts.popitem(last=False)
            self.contexts[token] = context
        return token

    def contains(self, token, ticker):
        with self.lock:
            self._prune()
            context = self.contexts.get(token)
            return context is not None and context.ticker == ticker

    def request(self, token, ticker, date=None):
        with self.lock:
            self._prune()
            context = self.contexts.get(token)
            if context is None or context.ticker != ticker:
                raise LookupError("Dane SHAP wygasły. Ponownie wybierz świecę lub uruchom symulację.")
            if date is not None and (not isinstance(date, str) or date not in context.dates):
                raise ValueError("Brak prognozy dla wskazanej sesji.")
            key = date or "period"
            job = context.jobs.get(key)
            if job is None:
                if self.pending >= 4:
                    raise RuntimeError("Trwa obliczanie innych wyjaśnień. Spróbuj za chwilę.")
                job = {"status": "pending", "completed": 0, "total": 1 if date else min(SUMMARY_ROWS, len(context.features))}
                context.jobs[key] = job
                self.pending += 1
                self.executor.submit(self._run, context, date, job)
            return dict(job)

    def _run(self, context, date, job):
        def progress(completed, total):
            with self.lock:
                job.update(completed=completed, total=total)
        try:
            result = context.explain(date, progress) if date else context.summarize(progress)
            with self.lock:
                job.update(status="completed", result=result)
        except Exception:
            import logging
            logging.getLogger(__name__).exception("SHAP computation failed")
            with self.lock:
                job.update(status="failed", error="Nie udało się obliczyć SHAP. Szczegóły zapisano w logu serwera.")
        finally:
            with self.lock:
                self.pending -= 1
