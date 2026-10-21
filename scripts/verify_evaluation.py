"""Rebuild features and repeat saved/corrected held-out predictions without refitting.

Checks saved results with immutable inputs and a second model prediction pass.
"""
import argparse
import gc
import json
from pathlib import Path

import joblib
import numpy as np

import evaluate_models as audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=audit.ROOT / "reports")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    directory = args.report_dir
    destination = directory / "reproducibility_check.json"
    if destination.exists():
        parser.error(f"Refusing to overwrite {destination}")
    manifest = json.loads((directory / "audit_manifest.json").read_text())
    paths = [Path(p) for p in manifest["input_sha256"]]
    for path in paths:
        if audit.sha256(path) != manifest["input_sha256"][str(path)]:
            raise ValueError(f"Input differs from evaluated file: {path}")
    cleaned, artifact_path, weekly_path, monthly_path = paths
    artifact = joblib.load(artifact_path)
    aggregates, _ = audit.aggregate_cleaned(cleaned)
    results = {}
    comparison = {}
    for tf in audit.SPECS:
        dc = audit.SPECS[tf][0]
        expected = json.loads((directory / f"{tf}_metrics.json").read_text())
        results[tf] = expected
        comparison[tf] = {}
        for protocol in expected:
            print(f"Repeat {tf}/{protocol} held-out predictions", flush=True)
            if protocol == "saved_artifact_diagnostic":
                frame = audit.load_feature_data(weekly_path if tf == "weekly" else monthly_path, dc)
                section = artifact[tf]
            else:
                frame = audit.corrected_panel(aggregates[tf], tf)
                section = joblib.load(directory / "local_artifacts" / f"{tf}_corrected.pkl")
            train, test = audit.time_based_train_test_split(frame, dc)
            chronology = audit.assert_chronology(train, test, dc, tf)
            predictions, _ = audit.model_predictions(section, test, section["feature_columns"], artifact["weights"], args.threads)
            predictions.update(audit.baselines(test, train, tf))
            max_delta = 0.
            for name, p in predictions.items():
                label = audit.REGRESSORS.get(name, name)
                measured = audit.regression_metrics(test.Quantity, p)
                for metric in audit.METRICS:
                    previous = expected[protocol]["test"][label][metric]
                    if previous is not None:
                        max_delta = max(max_delta, abs(previous - measured[metric]))
                        if not np.isclose(previous, measured[metric], rtol=1e-10, atol=1e-10):
                            raise ValueError(f"Repeated prediction mismatch: {tf}/{protocol}/{label}/{metric}")
            comparison[tf][protocol] = {"test_rows": len(test), "models_and_baselines_verified": len(predictions),
                                         "chronology_validation": chronology,
                                         "maximum_metric_absolute_delta": max_delta}
            del frame, train, test, section, predictions
            gc.collect()
        del aggregates[tf]
    csv_validation = audit.validate_outputs(directory, results)
    result = {"status": "passed", "method": "second feature reconstruction and held-out prediction pass from saved model files; no second training fit",
              "input_hashes_match": True, "evaluator_current_sha256": audit.sha256(Path(audit.__file__)),
              "verification_script_sha256": audit.sha256(Path(__file__)), "repeated_predictions": comparison,
              "csv_validation": csv_validation}
    audit.dump(destination, result)
    print(f"Reproducibility verified: {destination}", flush=True)


if __name__ == "__main__":
    main()
