"""Supervise API and MLflow in one container."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    from src.config import get_settings

    storage = Path(get_settings().storage_dir).resolve()
    storage.mkdir(parents=True, exist_ok=True)
    artifacts = storage / "mlflow_artifacts"
    artifacts.mkdir(exist_ok=True)
    commands = [
        [sys.executable, "-m", "mlflow", "server", "--host", "0.0.0.0", "--port", "5000",
         "--backend-store-uri", "sqlite:///" + (storage / "mlflow.db").as_posix(),
         "--serve-artifacts", "--artifacts-destination", artifacts.as_uri(),
         "--default-artifact-root", "mlflow-artifacts:/"],
        [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0",
         "--port", "8000", "--workers", "1"],
    ]
    stopping = False
    children = []

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    code = 0
    try:
        for command in commands:
            if stopping:
                break
            children.append(subprocess.Popen(command, start_new_session=True))
        while not stopping:
            for child in children:
                if child.poll() is not None:
                    print(f"Critical process exited: pid={child.pid}, code={child.returncode}", flush=True)
                    code = 1
                    stopping = True
                    break
            if not stopping:
                time.sleep(0.5)
    except OSError as exc:
        print(f"Cannot start service: {exc}", file=sys.stderr, flush=True)
        code = 1
    finally:
        # Signal entire process groups, including MLflow worker processes.
        for child in children:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 15
        for child in children:
            try:
                child.wait(timeout=max(0.01, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
    return code


if __name__ == "__main__":
    sys.exit(main())
