"""Configure one MLflow tracking URI per process."""
from threading import Lock

_lock = Lock()
_uri = None


def configure_mlflow(settings) -> None:
    """Configure the SDK without creating a run or contacting the server."""
    global _uri
    uri = str(settings.mlflow_tracking_uri)
    if not uri or uri == "None":
        raise ValueError("mlflow_tracking_uri is required")
    with _lock:
        if _uri is not None and _uri != uri:
            raise ValueError("MLflow tracking URI already configured for this process")
        import mlflow
        mlflow.set_tracking_uri(uri)
        _uri = uri
