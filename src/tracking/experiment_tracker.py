"""Explicit MLflow runs with isolated IDs, suitable for concurrent workers."""
import logging
import math
import re
from pathlib import Path
from time import time

from src.tracking.mlflow_config import configure_mlflow

log = logging.getLogger(__name__)
_SECRET = re.compile(r"(?i)(api.?key|password|secret|credential|authorization|token)")


def _safe_values(values):
    result = {}
    for key, value in values.items():
        if not isinstance(key, str) or _SECRET.search(key):
            continue
        if value is None or isinstance(value, (bool, int, float, str)):
            result[key] = str(value)[:500] if value is not None else "null"
    return result


def _experiment_id(client, name):
    experiment = client.get_experiment_by_name(name)
    if experiment is not None:
        if experiment.lifecycle_stage == "deleted":
            raise ValueError("Experiment is deleted")
        return experiment.experiment_id
    try:
        return client.create_experiment(name)
    except Exception:
        # Another worker may have created the experiment concurrently.
        experiment = client.get_experiment_by_name(name)
        if experiment is None or experiment.lifecycle_stage == "deleted":
            raise
        return experiment.experiment_id


class ExperimentTracker:
    """Log completed experiment summaries. A failure returns None and warns.

    Caller supplies only sanitized parameters, tags and artifact files.
    No fluent active run is shared across threads.
    """
    def __init__(self, settings, *, client=None):
        self.settings = settings
        self._client = client

    def log_run(self, experiment: str, run_name: str, *, params: dict,
                metrics: dict, artifacts: list[Path], tags: dict | None = None) -> str | None:
        run_id = None
        client = self._client
        try:
            if client is None:
                configure_mlflow(self.settings)
                from mlflow import MlflowClient
                client = MlflowClient(tracking_uri=str(self.settings.mlflow_tracking_uri))
            experiment_id = _experiment_id(client, experiment)
            run = client.create_run(experiment_id, tags={**_safe_values(tags or {}), "mlflow.runName": run_name})
            run_id = run.info.run_id
            for key, value in _safe_values(params).items():
                client.log_param(run_id, key, value)
            for key, value in metrics.items():
                if (isinstance(key, str) and type(value) in (int, float)
                        and math.isfinite(value)):
                    client.log_metric(run_id, key, float(value), timestamp=int(time() * 1000))
            for file in artifacts:
                path = Path(file)
                if not path.is_file():
                    raise FileNotFoundError("Artifact not found")
                client.log_artifact(run_id, str(path))
            client.set_terminated(run_id, status="FINISHED")
            return run_id
        except Exception:
            if run_id and client:
                try:
                    client.set_terminated(run_id, status="FAILED")
                except Exception:
                    pass
            log.warning("MLflow run could not be completed")
            return None
