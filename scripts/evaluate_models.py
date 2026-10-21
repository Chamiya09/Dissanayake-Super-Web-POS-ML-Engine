"""Local offline audit. Never writes production data/models or changes API behavior.

Run with the existing Python 3.11 virtual environment; see reports/model_evaluation_report.md.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, r2_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "team_pipeline"))
from member4_data_preparation import load_feature_data, time_based_train_test_split
from member5_modeling import build_models

SPECS = {
    "weekly": ("Week_Ending_Sunday", "W-SUN", 4, "week", "weeks"),
    "monthly": ("Month_Start", "MS", 3, "month", "months"),
}
REGRESSORS = {"xgb_regressor": "XGBoost", "lgbm_regressor": "LightGBM",
              "rf_regressor": "Random Forest"}
PRICES = ["UnitPrice", "BuyingPrice", "SellingPrice"]
METRICS = ["R2", "MAE", "MSE", "RMSE", "MAPE", "sMAPE", "WAPE", "Mean_Bias_Error"]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def api_findings(feature_paths=None):
    """Probe real API helpers without starting or changing the service."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("audit_api_main", ROOT / "app/main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    findings = {}
    for tf in SPECS:
        path = feature_paths[tf] if feature_paths else ROOT / f"data/processed/final_{tf}_features.csv"
        frame = pd.read_csv(path, nrows=1)
        findings[tf] = {
            "product_column_detection": module._detect_column(frame, module.PRODUCT_ID_CANDIDATE_COLUMNS),
            "date_column_detection": module._detect_column(frame, module.DATE_CANDIDATE_COLUMNS),
        }
    findings.update({"api_log_target_effective": module.MODEL_USES_LOG_TARGET,
                     "health_endpoint_literal_response": module.model_health(),
                     "raw_quantity_5_after_expm1": float(np.expm1(5)),
                     "raw_quantity_14_expm1_exceeds_fallback_threshold": bool(np.expm1(14) > module.MAX_REASONABLE_DEMAND),
                     "alternate_xgboost_artifact_exists": (ROOT / "models/xgboost_champion.pkl").exists(),
                     "probe_method": "Imported actual app.main helpers without starting server; no API or model state changed."})
    return findings


def assert_chronology(train, test, dc, tf):
    if train[dc].max() >= test[dc].min():
        raise ValueError("Train/test label chronology violated")
    training_observed_through = (train[dc].max() + pd.Timedelta(days=1) if tf == "weekly"
                                 else train[dc].max() + pd.offsets.MonthBegin(1))
    first_forecast_start = test[dc].min() - pd.Timedelta(days=6) if tf == "weekly" else test[dc].min()
    if training_observed_through > first_forecast_start:
        raise ValueError("Training target period is incomplete at first test forecast origin")
    return {"training_data_available_at": str(training_observed_through),
            "first_test_forecast_period_start": str(first_forecast_start),
            "training_targets_complete_before_test_forecast": True}


def regression_metrics(actual, predicted, epsilon=1e-8):
    y, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if y.shape != p.shape or not len(y) or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Metrics require aligned, nonempty, finite vectors")
    error = p - y
    valid = np.abs(y) > epsilon
    denom = np.abs(y) + np.abs(p)
    symmetric = np.divide(2 * np.abs(error), denom, out=np.zeros_like(y), where=denom > 0)
    mse = float(np.mean(error ** 2))
    return {
        "samples": len(y), "R2": float(r2_score(y, p)) if len(y) > 1 and np.var(y) > 0 else None,
        "MAE": float(np.mean(np.abs(error))), "MSE": mse, "RMSE": float(np.sqrt(mse)),
        "MAPE": float(np.mean(np.abs(error[valid] / y[valid])) * 100) if valid.any() else None,
        "sMAPE": float(np.mean(symmetric) * 100),
        "WAPE": float(np.abs(error).sum() / np.abs(y).sum() * 100) if np.abs(y).sum() else None,
        "Mean_Bias_Error": float(np.mean(error)),
        "MAPE_excluded_samples": int((~valid).sum()), "MAPE_epsilon": epsilon,
    }


def classification_metrics(y, p, train_classes):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=int)
    return {
        "samples": len(y), "positive_class": "Quantity > 0", "train_classes": list(map(int, train_classes)),
        "accuracy": float(accuracy_score(y, p)),
        "precision": float(precision_score(y, p, zero_division=0)),
        "recall": float(recall_score(y, p, zero_division=0)),
        "F1": float(f1_score(y, p, zero_division=0)),
        "macro_F1": float(f1_score(y, p, labels=[0, 1], average="macro", zero_division=0)),
        "confusion_matrix_labels": [0, 1], "confusion_matrix": confusion_matrix(y, p, labels=[0, 1]).tolist(),
        "negative_support": int((y == 0).sum()), "positive_support": int((y == 1).sum()),
        "positive_prevalence": float(np.mean(y == 1)),
        "majority_baseline_accuracy": float(max(np.mean(y == 0), np.mean(y == 1))),
        "zero_division_policy": "undefined precision/recall/F1 set to 0",
        "valid_two_class_evaluation": bool(len(np.unique(y)) == 2 and len(train_classes) == 2),
    }


def aggregate_cleaned(path):
    """Chunk the existing cleaned file, retaining no customer/transaction identifiers."""
    pieces = {tf: [] for tf in SPECS}
    info = {"path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            "rows": 0, "date_min": None, "date_max": None, "negative_quantity_rows": 0,
            "fractional_quantity_rows": 0, "product_metadata_changes": 0}
    metadata = {}
    usecols = ["Date", "ProductID", "ProductName", "Category", "Quantity", *PRICES, "Total_LKR"]
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=200_000):
        chunk["Date"] = pd.to_datetime(chunk["Date"], errors="raise")
        if chunk[usecols].isna().any().any():
            raise ValueError("Cleaned data contains nulls; do not silently discard observations")
        info["rows"] += len(chunk)
        lo, hi = str(chunk.Date.min().date()), str(chunk.Date.max().date())
        info["date_min"] = min(info["date_min"] or lo, lo)
        info["date_max"] = max(info["date_max"] or hi, hi)
        info["negative_quantity_rows"] += int(chunk.Quantity.lt(0).sum())
        info["fractional_quantity_rows"] += int(chunk.Quantity.mod(1).ne(0).sum())
        for pid, name, category in chunk[["ProductID", "ProductName", "Category"]].drop_duplicates().itertuples(index=False, name=None):
            previous = metadata.setdefault(pid, (name, category))
            if previous != (name, category):
                raise ValueError(f"Product metadata changes for {pid}; aggregation requires review")
        for tf, (_, _, _, _, _) in SPECS.items():
            chunk["period"] = (chunk.Date.dt.to_period("W-SUN").dt.end_time.dt.normalize()
                               if tf == "weekly" else chunk.Date.dt.to_period("M").dt.start_time)
            part = chunk.groupby(["ProductID", "period"], observed=True).agg(
                Quantity=("Quantity", "sum"), Total_LKR=("Total_LKR", "sum"),
                UnitPrice=("UnitPrice", "sum"), BuyingPrice=("BuyingPrice", "sum"),
                SellingPrice=("SellingPrice", "sum"), transactions=("Quantity", "size"))
            pieces[tf].append(part)
        print(f"Read {info['rows']:,} cleaned sales rows", flush=True)
    info["products"] = len(metadata)
    if info["negative_quantity_rows"]:
        raise ValueError("Negative sales require explicit returns policy")
    aggregates = {}
    for tf in SPECS:
        a = pd.concat(pieces.pop(tf)).groupby(level=[0, 1], observed=True).sum()
        a[PRICES] = a[PRICES].div(a.transactions, axis=0)
        aggregates[tf] = a.drop(columns="transactions").reset_index().sort_values(["ProductID", "period"]).reset_index(drop=True)
    return aggregates, info


def flags(frame, dc, tf):
    frame["Is_Avurudu_Month"] = (frame[dc].dt.month == 4).astype("int8")
    frame["Is_Vesak_Month"] = (frame[dc].dt.month == 5).astype("int8")
    frame["Is_Christmas_Month"] = (frame[dc].dt.month == 12).astype("int8")
    if tf == "weekly":
        frame["Is_Payday_Week"] = (frame[dc].dt.day >= frame[dc].dt.days_in_month - 6).astype("int8")


def rebuild_legacy(aggregated, tf):
    dc, _, window, unit, plural = SPECS[tf]
    d = aggregated.rename(columns={"period": dc}).copy()
    g = d.groupby("ProductID", sort=False).Quantity
    d[f"lag_1_{unit}"] = g.shift(1)
    d[f"lag_2_{plural}"] = g.shift(2)
    # Deliberately reproduce the original global rolling bug for provenance checking.
    d[f"rolling_mean_{window}_{plural}"] = g.shift(1).rolling(window, min_periods=window).mean()
    d["price_difference"] = d.SellingPrice - d.BuyingPrice
    flags(d, dc, tf)
    d = d.dropna().copy()
    d["log_quantity"] = np.log1p(d.Quantity.clip(lower=0))
    return d


def validate_legacy(aggregate, existing, tf, features):
    dc = SPECS[tf][0]
    rebuilt = rebuild_legacy(aggregate, tf)
    check = existing.merge(rebuilt, on=["ProductID", dc], suffixes=("_stored", "_rebuilt"), validate="one_to_one")
    if len(check) != len(existing) or len(rebuilt) != len(existing):
        raise ValueError(f"{tf}: stored features do not match cleaned data row keys")
    discrepancies = {}
    for col in ["Quantity", *features]:
        x, y = check[col + "_stored"].to_numpy(), check[col + "_rebuilt"].to_numpy()
        discrepancies[col] = float(np.max(np.abs(x - y)))
        if not np.allclose(x, y, rtol=2e-5, atol=2e-4):
            raise ValueError(f"{tf}: feature {col} cannot be reproduced from cleaned data")
    return {"matched_rows": len(check), "all_features_match_with_float32_tolerance": True,
            "max_absolute_difference_by_column": discrepancies}


def corrected_panel(aggregate, tf):
    """Zero recorded sales on absent dates; cohort enters only after first observed sale.

    Test targets are never used as input for their own period. Rolling-origin evaluation
    may use an earlier completed test period as history. No all-2025 batch forecast claim.
    """
    dc, freq, window, unit, plural = SPECS[tf]
    last = aggregate.period.max()
    panels = []
    for pid, group in aggregate.groupby("ProductID", sort=False, observed=True):
        group = group.set_index("period").drop(columns="ProductID")
        calendar = pd.date_range(group.index.min(), last, freq=freq)
        p = group.reindex(calendar)
        p["Quantity"] = p.Quantity.fillna(0)
        # Prices in each forecast row come exclusively from previous completed periods.
        p[PRICES] = p[PRICES].ffill().shift(1)
        history = p.Quantity.shift(1)
        p[f"lag_1_{unit}"] = history
        p[f"lag_2_{plural}"] = p.Quantity.shift(2)
        p[f"rolling_mean_{window}_{plural}"] = history.rolling(window, min_periods=window).mean()
        p["price_difference"] = p.SellingPrice - p.BuyingPrice
        p = p.drop(columns="Total_LKR").dropna()
        p = p.astype("float32")
        p["ProductID"] = pid
        p.index.name = dc
        panels.append(p.reset_index())
    d = pd.concat(panels, ignore_index=True)
    del panels
    flags(d, dc, tf)
    numeric = d.select_dtypes(include="number").columns
    d[numeric] = d[numeric].astype("float32")
    return d


def fit_corrected(train, features, threads):
    clf, xgb, lgbm, rf = build_models(random_state=42)
    models = {"classifier": clf, "xgb_regressor": xgb, "lgbm_regressor": lgbm, "rf_regressor": rf}
    X = train[features]
    y = train.Quantity.to_numpy(dtype="float32")
    clf.set_params(n_jobs=threads)
    print(f"Fit corrected classifier on {len(train):,} rows", flush=True)
    clf.fit(X, (y > 0).astype("int8"))
    positive = y > 0
    X_positive, y_positive = X.loc[positive], y[positive]
    for name in REGRESSORS:
        model = models[name]
        model.set_params(n_jobs=threads)
        print(f"Fit corrected {name} on {len(y_positive):,} positive rows", flush=True)
        model.fit(X_positive, y_positive)
    models["feature_columns"] = features
    models["target_scale"] = "raw Quantity"
    return models


def model_predictions(section, frame, features, weights, threads, batch_size=40_000):
    """Predict in bounded batches. Individual regressors remain unrounded/ungated."""
    result = {name: np.empty(len(frame), dtype=float) for name in REGRESSORS}
    demand = np.empty(len(frame), dtype="int8")
    for name in ["classifier", *REGRESSORS]:
        section[name].set_params(n_jobs=threads)
        if list(section[name].feature_names_in_) != features:
            raise ValueError(f"Feature names/order mismatch for {name}")
    for start in range(0, len(frame), batch_size):
        stop = min(start + batch_size, len(frame))
        X = frame.iloc[start:stop][features]
        demand[start:stop] = section["classifier"].predict(X)
        for name in REGRESSORS:
            result[name][start:stop] = section[name].predict(X)
    blended = sum(weights[name.split("_")[0]] * result[name] for name in REGRESSORS)
    result["Weighted Ensemble (ungated)"] = np.rint(np.clip(blended, 0, None))
    result["Final Two-stage Ensemble"] = np.rint(np.clip(blended, 0, None) * (demand == 1))
    return result, demand


def baselines(frame, train, tf):
    unit = SPECS[tf][3]
    historical = train.groupby("ProductID", observed=True).Quantity.mean()
    return {"Previous-period baseline": frame[f"lag_1_{unit}"].to_numpy(dtype=float),
            "Training-mean baseline": frame.ProductID.map(historical).fillna(float(train.Quantity.mean())).to_numpy(dtype=float)}


def score_split(frame, train, predictions, tf, protocol, split, out, write_rows):
    dc = SPECS[tf][0]
    y = frame.Quantity.to_numpy(dtype=float)
    metrics = {}
    for name, pred in predictions.items():
        label = REGRESSORS.get(name, name)
        metrics[label] = regression_metrics(y, pred)
        if write_rows:
            errors = pred - y
            rows = pd.DataFrame({"protocol": protocol, "forecast_type": tf, "model": label,
                                 "forecast_period": frame[dc].dt.strftime("%Y-%m-%d").to_numpy(),
                                 "product_id": frame.ProductID.to_numpy(), "actual_demand": y,
                                 "predicted_demand": pred, "absolute_error": np.abs(errors), "squared_error": errors ** 2})
            path = out / "actual_vs_predicted.csv"
            rows.to_csv(path, mode="a", header=not path.exists(), index=False, float_format="%.12g")
    return metrics


def plot_results(frame, predictions, tf, protocol, out):
    dc = SPECS[tf][0]
    y = frame.Quantity.to_numpy(dtype=float)
    p = predictions["Final Two-stage Ensemble"]
    label = f"{protocol} / {tf}"
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.hexbin(y, p, gridsize=55, mincnt=1, bins="log")
    hi = max(y.max(), p.max())
    ax.plot([0, hi], [0, hi], "r--", linewidth=1)
    ax.set(xlabel="Actual quantity", ylabel="Predicted quantity", title=f"Actual vs predicted: {label}")
    fig.tight_layout(); fig.savefig(out / f"{protocol}_{tf}_actual_vs_predicted.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(p - y, bins=90)
    ax.set(xlabel="Prediction minus actual quantity", ylabel="Product-period count", title=f"Error distribution: {label}")
    fig.tight_layout(); fig.savefig(out / f"{protocol}_{tf}_error_distribution.png", dpi=150); plt.close(fig)
    # Aggregate each period independently; weekly/monthly are never pooled.
    graph = pd.DataFrame({"period": frame[dc].to_numpy(), "actual": y, "predicted": p,
                          "baseline": predictions["Previous-period baseline"]}).groupby("period").sum()
    fig, ax = plt.subplots(figsize=(12, 4))
    graph.plot(ax=ax)
    ax.set(ylabel="Total recorded sales quantity", title=f"{tf.capitalize()} forecast performance: {protocol}")
    fig.tight_layout(); fig.savefig(out / f"{protocol}_{tf}_forecast_performance.png", dpi=150); plt.close(fig)


def markdown_table(rows, columns):
    def cell(v):
        if v is None:
            return "N/A"
        return f"{v:.6f}" if isinstance(v, float) else str(v)
    return "\n".join(["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"] +
                     ["| " + " | ".join(cell(row.get(col)) for col in columns) + " |" for row in rows])


def create_report(out, manifest, results, classification, comparison):
    dataset = manifest["dataset"]
    lines = ["# ML Model Evaluation & Performance Audit", "", "Audit date: 2026-10-21 (Asia/Colombo).",
             "", "## A. Project summary", "",
             "Audited the local ML Engine checkout, commit `" + manifest["git_commit"] + "`. "
             "The supplied [GitHub repository](https://github.com/Chamiya09/Dissanayake-Super-Web-POS-ML-Engine) "
             "has a different current README; all numbers here derive from the local hashed files, not website claims.", "",
             "Implemented in each horizon: LightGBM demand classifier, XGBoost regressor "
             "(`reg:absoluteerror`, 1,000 trees), LightGBM regressor (`regression_l1`, 1,000 trees), "
             "Random Forest regressor (100 trees, depth 10). The original final pipeline gates the "
             "45% XGBoost + 45% LightGBM + 10% Random Forest mixture with the classifier, clips at zero "
             "and rounds to whole quantity. Regressors train only on positive quantities, on the raw target; "
             "`log_quantity` is generated but excluded from features and is not the training target.", "",
             "Structure: `scripts/team_pipeline/` contains cleaning, EDA, features, splitting, modeling and evaluation; "
             "`app/main.py` is the documented API; `app/api/main.py` is an alternate API; "
             "`app/services/predictor.py` and `app/api/routes/predict.py` include an unused placeholder service.", "",
             "## B. Dataset information", "",
             "The original `DISSANAYAKA_POS_DATASET_2018-2025.csv` was not found anywhere in the workspace "
             "(including ignored files). Expected path: `data/raw/DISSANAYAKA_POS_DATASET_2018-2025.csv`. "
             "No unrelated or synthetic data was used. Evaluation uses the existing real cleaned extract "
             "`data/processed/cleaned_pos_data.csv`; raw-source fidelity and original record exclusions cannot be independently verified.", "",
             f"Cleaned extract: **{dataset['rows']:,} rows**, **{dataset['products']:,} products**, "
             f"**{dataset['date_min']} through {dataset['date_max']}**. "
             f"Negative-quantity rows: {dataset['negative_quantity_rows']}; fractional-quantity rows: {dataset['fractional_quantity_rows']}.", "",
             "Target: sum of `Quantity` per product per Sunday-ending week or calendar month. MAE/RMSE/bias "
             "are in recorded quantity units per product-period; MSE is in squared quantity units. Source cleaning "
             "casts quantities to integers and rounds price/revenue to LKR 10. Product quantity units may differ "
             "between products; pooled metrics are micro averages, not per-product macro averages, revenue or business impact.", "",
             "Original numeric features: prices, same-period `Total_LKR`, quantity lags, rolling mean, price difference "
             "and calendar flags. Product ID, name and category are excluded. See `audit_manifest.json` for schemas, "
             "row counts, date ranges, input hashes and reproduction checks.", "",
             "## C. Evaluation methodology", "",
             "1. **saved_artifact_diagnostic**: use the existing artifacts and matching stored features, on labels in "
             "2019–2024 for training diagnostics and 2025 for test diagnostics. This reproduces the original contaminated "
             "evaluation and is **not valid evidence of future forecast accuracy**. The stored feature tables are "
             "independently reconstructed from cleaned records, with float32 tolerance. Artifact training windows "
             "come from metadata/source; historical fit membership cannot be proven from a pickle alone.", "",
             "2. **corrected_calendar**: evaluation-only retraining with the same model constructors, objectives, tree "
             "counts, seed 42 and weights. All original production files stay unchanged. Restore every calendar period "
             "after a product's first observed sale; absent periods mean **zero recorded sales**, assuming the extract "
             "is complete and products remain in scope. This does not prove zero latent demand: stockouts, closure, "
             "discontinuation and product availability are unknown. Do not infer product existence before its first sale. "
             "Require four prior weeks or three prior months. Drop `Total_LKR`; prices are forward-filled then shifted "
             "one full period, so every price input was observed before the target period. Lags and rolling statistics "
             "use complete calendars and are computed separately within each product. No preprocessing is fitted on test data.", "",
             "Train labels: 2019-01-01 inclusive to 2025-01-01 exclusive; test labels: 2025-01-01 inclusive "
             "to 2026-01-01 exclusive. The complete training period ends before the first test forecast origin. "
             "Weekly labels are Sundays, so the first 2025 label includes Dec 30–31, 2024, and the final "
             "Dec 29–31, 2025 transactions fall in the 2026-01-04 label and are excluded. Monthly labels are month starts. "
             "There is no random split or overlapping product-period key. The corrected evaluation is one period ahead "
             "with observed history updated after each completed period; it is not a single forecast of all 2025 from January. "
             "Models stay fixed through the test year. Earlier 2018 history may initialize lags; no 2018 target rows are fitted.", "",
             "Individual regressor scores use raw, unrounded predictions on the same rows, without demand gating. "
             "The weighted ungated ensemble and final gated ensemble are clipped/rounded according to the pipeline. "
             "Baselines use previous completed period sales or each product's fixed 2019–2024 training mean; "
             "unseen products use the global training mean. Comparisons are valid within a protocol and horizon only: "
             "restoring zero periods changes the population.", "",
             "Metrics: R² = 1 − SSE/SST (undefined constant targets => null); MAE = mean absolute error; "
             "MSE = mean squared error; RMSE = sqrt(MSE). MAPE (%) averages |prediction−actual|/|actual| "
             "only where |actual| > 1e−8, with exclusions reported. All-zero MAPE is undefined, not zero. "
             "sMAPE (%) = mean(200|prediction−actual|/(|actual|+|prediction|)), both-zero terms contribute zero. "
             "WAPE (%) = 100 sum|error|/sum|actual| (undefined at zero total). Mean bias = mean(prediction−actual). "
             "Use WAPE and MAE alongside MAPE for the zero-heavy corrected panel.", ""]
    for section, tf in [("D", "weekly"), ("E", "monthly")]:
        lines += [f"## {section}. {tf.capitalize()} model results", ""]
        for protocol in results[tf]:
            entry = results[tf][protocol]
            rows = [{"Model": name, **m} for name, m in entry["test"].items()]
            lines += [f"### {protocol}", "", markdown_table(rows, ["Model", "samples", *METRICS]), "",
                      f"Train rows: {entry['train_rows']:,}; test rows: {entry['test_rows']:,}. "
                      f"Test labels: {entry['test_label_min']} to {entry['test_label_max']}.", ""]
            e = entry["test"]["Final Two-stage Ensemble"]
            b = entry["test"]["Previous-period baseline"]
            gain_mae = (1 - e["MAE"] / b["MAE"]) * 100 if b["MAE"] else None
            gain_rmse = (1 - e["RMSE"] / b["RMSE"]) * 100 if b["RMSE"] else None
            lines += [f"Final ensemble MAPE excludes {e['MAPE_excluded_samples']:,} test rows. "
                      f"Relative to previous-period baseline, MAE reduction = {gain_mae:.3f}%, "
                      f"RMSE reduction = {gain_rmse:.3f}% (negative means worse).", ""]
    lines += ["## F. Classification results", "",
              "Positive class means recorded sales > 0. Matrices are [[TN, FP], [FN, TP]]. "
              "Precision/recall/F1 use the positive class; undefined divisions return zero. "
              "Accuracy must be assessed against prevalence and majority-class baseline, not used as a regression metric.", ""]
    classrows = []
    for tf, entries in classification.items():
        for protocol, m in entries.items():
            classrows.append({"Horizon": tf, "Protocol": protocol, **m})
    lines += [markdown_table(classrows, ["Horizon", "Protocol", "accuracy", "precision", "recall", "F1", "macro_F1", "positive_prevalence", "majority_baseline_accuracy", "confusion_matrix"]), "",
              "Both original classifiers have only class [1] and their original test sets have no negatives. "
              "Perfect positive-class metrics there measure a trivial all-positive task; no no-demand detection "
              "has been demonstrated. The corrected models use both observed sales and restored zero-sales periods.", ""]
    for tf, entries in classification.items():
        if "corrected_calendar" in entries:
            m = entries["corrected_calendar"]
            lines += [f"{tf.capitalize()} corrected classifier detects {m['recall'] * 100:.3f}% of positive sales "
                      f"periods (recall), with {m['precision'] * 100:.3f}% positive precision. "
                      "Low recall causes zero forecasts for many periods with sales and contributes to underprediction.", ""]
    lines += ["## G. Model comparison", ""]
    for tf, entries in results.items():
        for protocol, entry in entries.items():
            test = entry["test"]
            candidates = [*REGRESSORS.values(), "Final Two-stage Ensemble"]
            mae_winner = min(candidates, key=lambda n: test[n]["MAE"])
            rmse_winner = min(candidates, key=lambda n: test[n]["RMSE"])
            all_mae = min(test, key=lambda n: test[n]["MAE"])
            all_rmse = min(test, key=lambda n: test[n]["RMSE"])
            lines += [f"- {tf} / {protocol}: best individual/final model by MAE: **{mae_winner}**; "
                      f"by RMSE: **{rmse_winner}**. Including baselines and ungated diagnostic: "
                      f"MAE winner **{all_mae}**, RMSE winner **{all_rmse}**."]
    lines += ["", "Model selection above is a descriptive comparison on the held-out year; deploying the winner "
              "or tuning on these results requires a new validation/test period. `model_comparison.csv` includes "
              "all train and test scores, the sample count, protocol and horizon. No weekly/monthly pooled score is reported.", "",
              "## H. Potential problems", "",
              "- **Target leakage**: same-period `Total_LKR` is aggregated from the very sales being predicted. "
              "It is unavailable before that period and encodes quantity. Same-period realized average prices are "
              "also not guaranteed known in advance. High saved-artifact scores cannot establish forecasting skill.",
              "- **Incomplete calendars**: original `shift(1)` refers to previous observed sales period, not necessarily "
              "the previous calendar period. Periods with no transactions are absent, eliminating the negative class. "
              "Original rolling expressions shift within product and then roll globally. At present the NaN at each "
              "product boundary prevents retained cross-product windows (because min_periods equals the window); "
              "the expression is fragile, not evidence of retained cross-product leakage. Corrected rolling is strictly per product.",
              "- **API transformation mismatch**: `app/main.py` and `.env.example` default `MODEL_USES_LOG_TARGET=true`, "
              "but training uses raw Quantity. The 1,000,000 upper bound/overflow fallback masks large erroneous expm1 "
              "values; smaller raw predictions can still be grossly inflated. Proposed fix: set false for this artifact "
              "and store/validate target scale in future artifact metadata. No production setting was changed.",
              "- **API date schema mismatch**: `DATE_CANDIDATE_COLUMNS` omits actual `Week_Ending_Sunday`, "
              "so weekly latest-row selection depends on file order. Product lookup works because the detector "
              "matches `ProductId` to `ProductID` without case sensitivity. Monthly `Month_Start` is also recognized. "
              "Proposed fix: recognize the weekly date column and require explicit forecast period validation.",
              "- **API forecast semantics**: latest stored completed-period feature row is reused without building "
              "the next period's lags/calendar/prices. This is a historical row prediction, not verified future inference. "
              "The API computes classifier output but does not gate regression with it, unlike training evaluation. "
              "`MODEL_PATH` is documented but `app/main.py` hardcodes its artifact path. No explicit dotenv loader is used.",
              "- **Hardcoded health metrics**: `/api/model-health` returns weekly R² 0.982, monthly R² 0.975, "
              "weekly MAPE 0.72 and monthly MAPE 0.86 with status Excellent. These are literals, not measured metrics. "
              "Do not use them on a portfolio. `/health` is only a liveness response.",
              "- **Other inference paths**: `app/api/main.py` expects absent `models/xgboost_champion.pkl`, "
              "which is a different artifact/schema. `PredictorService.predict()` returns the literal 1.0 and its "
              "route module is not included in the documented main app. These cannot be evaluated as learned forecasts.",
              "- **Preprocessing limitations**: original cleaning truncates fractional quantities, rounds transaction "
              "revenue/prices and excludes records with missing required fields. The raw source is missing, so lost "
              "records, returns, source authenticity and stock availability cannot be checked. Reconstructing the "
              "stored features verifies consistency with the cleaned extract only.", "",
              "### Training versus test (overfitting diagnostics)", ""]
    gaps = []
    for tf, entries in results.items():
        for protocol, entry in entries.items():
            for model in [*REGRESSORS.values(), "Final Two-stage Ensemble"]:
                a, b = entry["train"][model], entry["test"][model]
                gaps.append({"Horizon": tf, "Protocol": protocol, "Model": model, "Train R2": a["R2"],
                             "Test R2": b["R2"], "Train MAE": a["MAE"], "Test MAE": b["MAE"]})
    lines += [markdown_table(gaps, ["Horizon", "Protocol", "Model", "Train R2", "Test R2", "Train MAE", "Test MAE"]), "",
              "Train scores are in-sample diagnostics. A small train/test gap does not rule out leakage or "
              "selection bias. Pooled R² may be dominated by demand differences between products; these values "
              "do not establish robust performance for every product, demand segment or future period.", "",
              "## I. Conclusions", "",
              "The saved models can predict compatible historical feature rows, but their original evaluation "
              "contains unavailable revenue and excludes zero-sales periods. The corrected experiment measures "
              "a separate, explicitly documented one-period-ahead recorded-sales task. Assess its MAE/RMSE/WAPE "
              "and baseline comparison in sections D/E. The measured offline results do not validate the current "
              "production API, business impact, stockout reduction or deployment success.", "",
              "## J. Portfolio-ready metrics", ""]
    conclusion = []
    for tf, entries in results.items():
        if "corrected_calendar" in entries:
            entry = entries["corrected_calendar"]
            test = entry["test"]
            e, b = test["Final Two-stage Ensemble"], test["Training-mean baseline"]
            mae_gain = 100 * (1 - e["MAE"] / b["MAE"])
            rmse_change = 100 * (e["RMSE"] / b["RMSE"] - 1)
            conclusion += [f"{tf.capitalize()} corrected final ensemble: MAE is {mae_gain:.3f}% lower than "
                           f"the training-mean baseline, but RMSE is {rmse_change:.3f}% higher. "
                           f"Mean bias is {e['Mean_Bias_Error']:.6f} quantity units per product-period. "
                           "The ensemble improves typical absolute error but does not beat the simple mean on "
                           "squared-error performance. The small in-sample/test gap does not show large aggregate "
                           "overfitting, but it cannot rule out product-level weaknesses or future distribution changes.", ""]
    marker = lines.index("## J. Portfolio-ready metrics")
    lines[marker:marker] = conclusion
    for tf, entries in results.items():
        if "corrected_calendar" in entries:
            m = entries["corrected_calendar"]["test"]["Final Two-stage Ensemble"]
            lines += [f"- **{tf.capitalize()}**: 'In an offline 2025 chronological evaluation, an evaluation-only "
                      f"retrained two-stage ensemble achieved R² {m['R2']:.6f}, MAE {m['MAE']:.6f}, "
                      f"RMSE {m['RMSE']:.6f} recorded quantity units per product-period and WAPE {m['WAPE']:.6f}% "
                      f"on {m['samples']:,} product-periods. Missing calendar periods were treated as zero recorded "
                      "sales; models trained on 2019–2024 and forecasts used only prior completed-period information.'"]
    lines += ["", "Always label these as offline corrected-experiment results, not deployed-model metrics. "
              "Do not display saved-artifact diagnostics, hardcoded health numbers, trivial original classifier "
              "accuracy or unsupported business claims as portfolio forecasting performance.", "",
              "## Reproduction and outputs", "", "From the ML Engine directory:", "", "```powershell",
              '.\\.venv\\Scripts\\python.exe scripts\\evaluate_models.py --output reports_reproduced --threads 4',
              '.\\.venv\\Scripts\\python.exe -m unittest discover -s scripts/tests -p "test_evaluate_models.py"', "```", "",
              "Repeat feature reconstruction and held-out predictions from the saved artifacts without refitting:", "",
              "```powershell", '.\\.venv\\Scripts\\python.exe scripts\\verify_evaluation.py --report-dir reports --threads 4', "```", "",
              "Default `--output reports` refuses to overwrite an existing directory. Use a fresh output directory "
              "on reruns. `--skip-corrected` produces saved diagnostics only. `--cleaned`, `--model`, "
              "`--weekly-features` and `--monthly-features` accept explicit local paths. The cleaned extract "
              "is sufficient; restoring the raw CSV is required only to audit original cleaning.", "",
              "Files: horizon metrics JSONs; classification metrics JSON; train/test model comparison CSV; "
              "product-period actual/predicted/error CSV for every test model and baseline; actual-versus-predicted, "
              "error distribution, weekly/monthly performance and comparison plots; hashed audit manifest; "
              "exact Python dependency freeze; evaluation-only corrected artifacts under `local_artifacts/`. "
              "The report and metrics contain no customer records. Row-level outputs and retrained artifacts "
              "are Git-ignored; do not upload private datasets. Nothing was committed or pushed.", "",
              "Reproducibility: input and evaluator hashes, source revision, model parameters, seed, thread count "
              "and package versions are recorded. Validation checks CSV alignment, recomputed metrics, sample "
              "compatibility, source feature reconstruction, input immutability and chronological cutoffs. "
              "A second invocation with the same environment/data should reproduce the scores within numeric tolerance; "
              "bitwise equality across different library versions/hardware is not guaranteed.", ""]
    verification = out / "reproducibility_check.json"
    if verification.exists():
        v = json.loads(verification.read_text())
        lines += ["### Executed reproducibility check", "",
                  f"Second feature construction and model-prediction pass: **{v['status']}**. "
                  "The source input hashes matched. All saved and corrected test-model/baseline metrics "
                  "matched within 1e−10 numeric tolerance. All exported CSV metrics were recalculated again. "
                  "This repeats predictions from saved models; it is not a second independent training run.", ""]
    if "post_run_reporting_update" in manifest:
        lines += ["The executed evaluator source snapshot is preserved locally at "
                  "`local_artifacts/evaluator_executed.py`; its SHA-256 is `evaluator_sha256` in the manifest. "
                  "After computation, report prose and audit checks were extended; final source hashes "
                  "are recorded under `post_run_reporting_update`. Forecast feature/model/metric calculations "
                  "were unchanged, and the second prediction pass validated all numeric results.", ""]
    (out / "model_evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")


def validate_outputs(out, expected):
    """Re-read saved predictions, check unique keys/errors and recompute every test score."""
    reader = pd.read_csv(out / "actual_vs_predicted.csv", chunksize=100_000)
    reference, seen = {}, set()
    checked, total = 0, 0
    pending, current = [], None

    def validate_group(key, pieces):
        protocol, tf, model = key
        group = pd.concat(pieces, ignore_index=True)
        if group.duplicated(["product_id", "forecast_period"]).any():
            raise ValueError("Duplicate prediction keys")
        signature = hashlib.sha256(pd.util.hash_pandas_object(
            group[["product_id", "forecast_period", "actual_demand"]], index=False).to_numpy().tobytes()).hexdigest()
        population = (protocol, tf)
        if reference.setdefault(population, signature) != signature:
            raise ValueError("Model comparisons have incompatible samples/order/actuals")
        calculated = regression_metrics(group.actual_demand, group.predicted_demand)
        error = group.predicted_demand - group.actual_demand
        if not np.allclose(group.absolute_error, np.abs(error), rtol=1e-8, atol=1e-8):
            raise ValueError("Saved absolute errors do not align")
        if not np.allclose(group.squared_error, error ** 2, rtol=1e-8, atol=1e-8):
            raise ValueError("Saved squared errors do not align")
        for metric in METRICS:
            original = expected[tf][protocol]["test"][model][metric]
            if original is not None and not np.isclose(original, calculated[metric], rtol=1e-8, atol=1e-8):
                raise ValueError(f"CSV metric mismatch: {tf}/{protocol}/{model}/{metric}")

    for chunk in reader:
        total += len(chunk)
        for key, group in chunk.groupby(["protocol", "forecast_type", "model"], sort=False):
            if current is not None and current != key:
                validate_group(current, pending)
                seen.add(current)
                checked += 1
                pending = []
            if key in seen:
                raise ValueError("Prediction model groups must be contiguous")
            current = key
            pending.append(group)
    if current is not None:
        validate_group(current, pending)
        checked += 1
    return {"prediction_rows": total, "test_model_groups_recomputed": checked,
            "unique_keys": True, "same_samples_within_each_comparison": True, "metrics_recomputed_from_saved_csv": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cleaned", type=Path, default=ROOT / "data/processed/cleaned_pos_data.csv")
    parser.add_argument("--model", type=Path, default=ROOT / "models/dissanayaka_master_model.pkl")
    parser.add_argument("--weekly-features", type=Path, default=ROOT / "data/processed/final_weekly_features.csv")
    parser.add_argument("--monthly-features", type=Path, default=ROOT / "data/processed/final_monthly_features.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "reports")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--skip-corrected", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    inputs = [args.cleaned, args.model, args.weekly_features, args.monthly_features]
    for path in inputs:
        if not path.is_file():
            parser.error(f"Required local input missing: {path}")
    if args.output.exists():
        parser.error(f"Refusing to overwrite existing outputs: {args.output}. Choose a fresh --output directory.")
    args.output.mkdir(parents=True)
    # Keep row-level sales outputs and evaluation-only models local, even with custom --output.
    (args.output / ".gitignore").write_text("actual_vs_predicted.csv\nlocal_artifacts/\n", encoding="utf-8")
    out = args.output
    plots = out / "plots"; plots.mkdir()
    artifact = joblib.load(args.model)
    weights = artifact["weights"]
    if not np.isclose(sum(weights.values()), 1) or any(v < 0 for v in weights.values()):
        raise ValueError("Artifact weights must be nonnegative and sum to one")
    manifest = {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "python": platform.python_version(), "platform": platform.platform(), "threads": args.threads,
                "random_seed": 42, "command": subprocess.list2cmdline(sys.argv),
                "packages": {name: importlib.metadata.version(name) for name in
                             ["numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "joblib", "matplotlib"]},
                "input_sha256": {str(p): sha256(p) for p in inputs},
                "evaluator_sha256": sha256(Path(__file__)), "horizons": {}}
    dump(out / "api_audit_findings.json", api_findings({"weekly": args.weekly_features, "monthly": args.monthly_features}))
    (out / "evaluation_environment.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    aggregates, manifest["dataset"] = aggregate_cleaned(args.cleaned)
    results, classification, comparisons = {}, {}, []
    for tf in SPECS:
        print(f"Evaluate {tf}", flush=True)
        dc = SPECS[tf][0]
        path = args.weekly_features if tf == "weekly" else args.monthly_features
        stored = load_feature_data(path, dc)
        features = artifact[tf]["feature_columns"]
        provenance = validate_legacy(aggregates[tf], stored, tf, features)
        manifest["horizons"][tf] = {"stored_feature_rows": len(stored), "stored_feature_date_min": str(stored[dc].min()),
                                    "stored_feature_date_max": str(stored[dc].max()), "source_reconstruction": provenance,
                                    "saved_features": features, "model_classes": {n: type(artifact[tf][n]).__name__ for n in ["classifier", *REGRESSORS]},
                                    "saved_model_parameters": {n: {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in artifact[tf][n].get_params().items()} for n in ["classifier", *REGRESSORS]}}
        results[tf], classification[tf] = {}, {}
        protocols = ["saved_artifact_diagnostic"] + ([] if args.skip_corrected else ["corrected_calendar"])
        for protocol in protocols:
            if protocol == "saved_artifact_diagnostic":
                frame, section = stored, artifact[tf]
            else:
                del stored
                gc.collect()
                print(f"Construct complete {tf} calendar", flush=True)
                frame = corrected_panel(aggregates[tf], tf)
            train, test = time_based_train_test_split(frame, dc)
            if frame.duplicated(["ProductID", dc]).any():
                raise ValueError("Duplicate product-periods")
            chronology = assert_chronology(train, test, dc, tf)
            if protocol == "corrected_calendar":
                features = [c for c in frame if c not in [dc, "ProductID", "Quantity"]]
                section = fit_corrected(train, features, args.threads)
                local = out / "local_artifacts"; local.mkdir(exist_ok=True)
                joblib.dump({**section, "weights": weights, "train_window": "2019-2024", "test_window": "2025",
                             "protocol": protocol, "zero_period_assumption": "complete sales extract; products in scope after first observed sale"}, local / f"{tf}_corrected.pkl")
                manifest["horizons"][tf]["corrected_features"] = features
                manifest["horizons"][tf]["corrected_panel_rows"] = len(frame)
                manifest["horizons"][tf]["corrected_model_parameters"] = {
                    n: {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in section[n].get_params().items()}
                    for n in ["classifier", *REGRESSORS]}
            entry = {"train_rows": len(train), "test_rows": len(test), "target": "raw Quantity per product-period",
                     "chronology_validation": chronology,
                     "test_label_min": str(test[dc].min().date()), "test_label_max": str(test[dc].max().date()),
                     "train_label_min": str(train[dc].min().date()), "train_label_max": str(train[dc].max().date())}
            for split, subset in [("train", train), ("test", test)]:
                print(f"Predict {tf}/{protocol}/{split}: {len(subset):,} rows", flush=True)
                preds, demand = model_predictions(section, subset, features, weights, args.threads)
                preds.update(baselines(subset, train, tf))
                entry[split] = score_split(subset, train, preds, tf, protocol, split, out, split == "test")
                for model, values in entry[split].items():
                    comparisons.append({"Model": model, "Forecast_Type": tf, "Protocol": protocol, "Split": split, **values})
                if split == "test":
                    classification[tf][protocol] = classification_metrics(subset.Quantity.gt(0), demand, section["classifier"].classes_)
                    plot_results(subset, preds, tf, protocol, plots)
                del preds, demand
            results[tf][protocol] = entry
            dump(out / f"{tf}_metrics.json", results[tf])
            dump(out / "classification_metrics.json", classification)
            pd.DataFrame(comparisons).to_csv(out / "model_comparison.csv", index=False)
            dump(out / "audit_manifest.json", manifest)
            print(f"Completed {tf}/{protocol}: {entry['test']['Final Two-stage Ensemble']}", flush=True)
            del train, test
            if protocol == "corrected_calendar":
                del section
            del frame
            gc.collect()
        del aggregates[tf]
    comparison = pd.DataFrame(comparisons)
    for protocol in comparison.Protocol.unique():
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for ax, tf in zip(axes, SPECS):
            data = comparison[(comparison.Protocol == protocol) & (comparison.Forecast_Type == tf) & (comparison.Split == "test")]
            ax.barh(data.Model, data.RMSE)
            ax.set(title=tf.capitalize(), xlabel="RMSE (quantity per product-period)")
        fig.suptitle(f"Model comparison: {protocol}"); fig.tight_layout()
        fig.savefig(plots / f"{protocol}_model_comparison.png", dpi=150); plt.close(fig)
    print("Validate saved prediction CSV and recalculate metrics", flush=True)
    manifest["validation"] = validate_outputs(out, results)
    manifest["validation"]["production_input_hashes_unchanged"] = all(sha256(p) == manifest["input_sha256"][str(p)] for p in inputs)
    if not manifest["validation"]["production_input_hashes_unchanged"]:
        raise ValueError("Input files changed during evaluation")
    dump(out / "audit_manifest.json", manifest)
    create_report(out, manifest, results, classification, comparison)
    print(f"Evaluation complete: {out / 'model_evaluation_report.md'}", flush=True)


if __name__ == "__main__":
    main()
