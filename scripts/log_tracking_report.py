"""Log selected numeric fields from a local JSON report to MLflow."""
import argparse
import json
from pathlib import Path

from src.config import get_settings
from src.tracking.experiment_tracker import ExperimentTracker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--metric", action="append", required=True,
                        help="Dotted path to a numeric field; repeat as needed")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    metrics = {}
    for field in args.metric:
        value = report
        for part in field.split("."):
            value = value[part]
        if value is not None and type(value) not in (int, float):
            parser.error(f"Not a numeric field: {field}")
        metrics[field] = value
    run_id = ExperimentTracker(get_settings()).log_run(
        args.experiment, args.run_name, params={"split": report.get("split")},
        metrics=metrics, artifacts=[])
    if run_id is None:
        raise SystemExit("MLflow logging failed")
    print("MLflow run:", run_id)


if __name__ == "__main__":
    main()
