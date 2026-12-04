import json
from datetime import date
from pathlib import Path

from services.data.feature_schema import get_feature_columns
from services.prediction.model_store_service import (
    GLOBAL_MODEL_DIR, LIGHTGBM_MODEL_DIR, TORCH_MODEL_DIR,
    get_model_config, validate_model_id, validate_feature_policies,
    validate_torch_metadata
)


MODEL_DIRECTORIES = {
    "random_forest": GLOBAL_MODEL_DIR,
    "mlp": TORCH_MODEL_DIR,
    "lightgbm": LIGHTGBM_MODEL_DIR
}
MODEL_PREFIXES = {
    "random_forest": "global_forest_",
    "mlp": "mlp_",
    "lightgbm": "global_lightgbm_"
}


def read_catalog_metadata(model_id, directory):
    validate_model_id(model_id)
    directory = Path(directory)
    nested = model_id.startswith("mlp_")
    path = directory / model_id / "metadata.json" if nested else directory / f"{model_id}.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or not isinstance(metadata.get("created_at", ""), str):
        raise ValueError("Invalid saved model metadata")
    config = get_model_config(metadata)
    if metadata.get("model_id") != model_id or config.scope != "global":
        raise ValueError("Incompatible saved model metadata")
    if metadata.get("format_version") != 1:
        raise ValueError("Unsupported saved model format")
    validate_feature_policies(metadata, config)
    if metadata.get("feature_columns") != get_feature_columns(config.feature_groups):
        raise ValueError("Incompatible saved model features")
    cutoff = date.fromisoformat(metadata["training_cutoff"]).isoformat()
    if model_id.startswith("mlp_"):
        validate_torch_metadata(metadata)
        for filename in ("weights.pt", "scaler.joblib"):
            if not (directory / model_id / filename).is_file():
                raise FileNotFoundError("Missing MLP model artifact")
        family = "mlp"
    else:
        family = "random_forest" if model_id.startswith("global_forest_") else "lightgbm"
        if config.algorithm != family or not (directory / f"{model_id}.joblib").is_file():
            raise ValueError("Missing or incompatible tree model")
    available_from = cutoff
    return {**metadata, "config": config.to_dict(), "family": family, "available_from": available_from}


def get_saved_model_directory(model_id, model_dirs=None):
    validate_model_id(model_id)
    directories = MODEL_DIRECTORIES if model_dirs is None else model_dirs
    family = next(name for name, prefix in MODEL_PREFIXES.items() if model_id.startswith(prefix))
    directory = Path(directories[family])
    read_catalog_metadata(model_id, directory)
    return directory


def list_saved_models(model_dirs=None):
    directories = MODEL_DIRECTORIES if model_dirs is None else model_dirs
    models = []
    for family, prefix in MODEL_PREFIXES.items():
        directory = Path(directories[family])
        pattern = f"{prefix}*/metadata.json" if family == "mlp" else f"{prefix}*.json"
        for path in directory.glob(pattern):
            model_id = path.parent.name if family == "mlp" else path.stem
            try:
                models.append(read_catalog_metadata(model_id, directory))
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return sorted(models, key=lambda item: (item.get("created_at", ""), item["model_id"]), reverse=True)
