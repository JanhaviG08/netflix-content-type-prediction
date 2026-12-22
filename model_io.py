"""Saving and loading trained model artifacts with joblib."""
from __future__ import annotations

import datetime as dt
import logging
import pickle
from pathlib import Path

import joblib
import sklearn

logger = logging.getLogger(__name__)

REQUIRED_KEYS = {"pipeline", "model_name", "experiment_id", "feature_columns"}


class ModelLoadError(RuntimeError):
    """Raised when a saved model is missing, corrupt or incompatible."""


def save_model_artifact(pipeline, path: str | Path, metadata: dict) -> Path:
    """Save the fitted pipeline together with its metadata in ONE file.

    The pipeline already contains the preprocessing steps, so loading the file
    gives you everything needed to predict on raw (engineered) features.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    artifact = dict(metadata)
    artifact["pipeline"] = pipeline
    artifact["sklearn_version"] = sklearn.__version__
    artifact["saved_at"] = dt.datetime.now().isoformat(timespec="seconds")
    missing = REQUIRED_KEYS - artifact.keys()
    if missing:
        raise ValueError(f"Metadata is missing required key(s): {sorted(missing)}")
    joblib.dump(artifact, path, compress=3)
    return path


def load_model_artifact(path: str | Path) -> dict:
    """Load an artifact written by :func:`save_model_artifact`."""
    path = Path(path)
    if not path.exists():
        raise ModelLoadError(
            f"Model file '{path.name}' was not found. Train the models first with: python train.py")
    try:
        artifact = joblib.load(path)
    except (OSError, EOFError, ValueError, KeyError, IndexError, TypeError, AttributeError,
            ImportError, pickle.UnpicklingError) as exc:
        raise ModelLoadError(
            f"Could not load '{path.name}' ({exc}). It may be corrupt or created with a different "
            "scikit-learn version - re-run: python train.py") from exc
    if not isinstance(artifact, dict) or not REQUIRED_KEYS <= artifact.keys():
        raise ModelLoadError(f"'{path.name}' is not a valid model artifact. Re-run: python train.py")
    saved_ver = artifact.get("sklearn_version")
    if saved_ver and saved_ver != sklearn.__version__:
        logger.warning("Model saved with scikit-learn %s but %s is installed.", saved_ver, sklearn.__version__)
    return artifact
