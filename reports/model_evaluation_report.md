# ML Model Evaluation & Performance Audit

Audit date: 2026-10-21 (Asia/Colombo).

## A. Project summary

Audited the local ML Engine checkout, commit `0eed15dfcf055e60b0066a976373ae0fc2a61fbd`. The supplied [GitHub repository](https://github.com/Chamiya09/Dissanayake-Super-Web-POS-ML-Engine) has a different current README; all numbers here derive from the local hashed files, not website claims.

Implemented in each horizon: LightGBM demand classifier, XGBoost regressor (`reg:absoluteerror`, 1,000 trees), LightGBM regressor (`regression_l1`, 1,000 trees), Random Forest regressor (100 trees, depth 10). The original final pipeline gates the 45% XGBoost + 45% LightGBM + 10% Random Forest mixture with the classifier, clips at zero and rounds to whole quantity. Regressors train only on positive quantities, on the raw target; `log_quantity` is generated but excluded from features and is not the training target.

Structure: `scripts/team_pipeline/` contains cleaning, EDA, features, splitting, modeling and evaluation; `app/main.py` is the documented API; `app/api/main.py` is an alternate API; `app/services/predictor.py` and `app/api/routes/predict.py` include an unused placeholder service.

## B. Dataset information

The original `DISSANAYAKA_POS_DATASET_2018-2025.csv` was not found anywhere in the workspace (including ignored files). Expected path: `data/raw/DISSANAYAKA_POS_DATASET_2018-2025.csv`. No unrelated or synthetic data was used. Evaluation uses the existing real cleaned extract `data/processed/cleaned_pos_data.csv`; raw-source fidelity and original record exclusions cannot be independently verified.

Cleaned extract: **4,678,164 rows**, **11,456 products**, **2018-01-01 through 2025-12-31**. Negative-quantity rows: 0; fractional-quantity rows: 0.

Target: sum of `Quantity` per product per Sunday-ending week or calendar month. MAE/RMSE/bias are in recorded quantity units per product-period; MSE is in squared quantity units. Source cleaning casts quantities to integers and rounds price/revenue to LKR 10. Product quantity units may differ between products; pooled metrics are micro averages, not per-product macro averages, revenue or business impact.

Original numeric features: prices, same-period `Total_LKR`, quantity lags, rolling mean, price difference and calendar flags. Product ID, name and category are excluded. See `audit_manifest.json` for schemas, row counts, date ranges, input hashes and reproduction checks.

## C. Evaluation methodology

1. **saved_artifact_diagnostic**: use the existing artifacts and matching stored features, on labels in 2019–2024 for training diagnostics and 2025 for test diagnostics. This reproduces the original contaminated evaluation and is **not valid evidence of future forecast accuracy**. The stored feature tables are independently reconstructed from cleaned records, with float32 tolerance. Artifact training windows come from metadata/source; historical fit membership cannot be proven from a pickle alone.

2. **corrected_calendar**: evaluation-only retraining with the same model constructors, objectives, tree counts, seed 42 and weights. All original production files stay unchanged. Restore every calendar period after a product's first observed sale; absent periods mean **zero recorded sales**, assuming the extract is complete and products remain in scope. This does not prove zero latent demand: stockouts, closure, discontinuation and product availability are unknown. Do not infer product existence before its first sale. Require four prior weeks or three prior months. Drop `Total_LKR`; prices are forward-filled then shifted one full period, so every price input was observed before the target period. Lags and rolling statistics use complete calendars and are computed separately within each product. No preprocessing is fitted on test data.

Train labels: 2019-01-01 inclusive to 2025-01-01 exclusive; test labels: 2025-01-01 inclusive to 2026-01-01 exclusive. The complete training period ends before the first test forecast origin. Weekly labels are Sundays, so the first 2025 label includes Dec 30–31, 2024, and the final Dec 29–31, 2025 transactions fall in the 2026-01-04 label and are excluded. Monthly labels are month starts. There is no random split or overlapping product-period key. The corrected evaluation is one period ahead with observed history updated after each completed period; it is not a single forecast of all 2025 from January. Models stay fixed through the test year. Earlier 2018 history may initialize lags; no 2018 target rows are fitted.

Individual regressor scores use raw, unrounded predictions on the same rows, without demand gating. The weighted ungated ensemble and final gated ensemble are clipped/rounded according to the pipeline. Baselines use previous completed period sales or each product's fixed 2019–2024 training mean; unseen products use the global training mean. Comparisons are valid within a protocol and horizon only: restoring zero periods changes the population.

Metrics: R² = 1 − SSE/SST (undefined constant targets => null); MAE = mean absolute error; MSE = mean squared error; RMSE = sqrt(MSE). MAPE (%) averages |prediction−actual|/|actual| only where |actual| > 1e−8, with exclusions reported. All-zero MAPE is undefined, not zero. sMAPE (%) = mean(200|prediction−actual|/(|actual|+|prediction|)), both-zero terms contribute zero. WAPE (%) = 100 sum|error|/sum|actual| (undefined at zero total). Mean bias = mean(prediction−actual). Use WAPE and MAE alongside MAPE for the zero-heavy corrected panel.

## D. Weekly model results

### saved_artifact_diagnostic

| Model | samples | R2 | MAE | MSE | RMSE | MAPE | sMAPE | WAPE | Mean_Bias_Error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 125840 | 0.994485 | 0.290899 | 0.749095 | 0.865503 | 1.972323 | 1.939328 | 2.494073 | -0.029123 |
| LightGBM | 125840 | 0.990344 | 0.414908 | 1.311454 | 1.145187 | 3.103559 | 3.011752 | 3.557282 | -0.093756 |
| Random Forest | 125840 | 0.966262 | 0.840797 | 4.582354 | 2.140643 | 6.763877 | 6.091991 | 7.208705 | 0.045821 |
| Weighted Ensemble (ungated) | 125840 | 0.993010 | 0.276550 | 0.949420 | 0.974382 | 1.547501 | 1.487693 | 2.371042 | -0.063819 |
| Final Two-stage Ensemble | 125840 | 0.993010 | 0.276550 | 0.949420 | 0.974382 | 1.547501 | 1.487693 | 2.371042 | -0.063819 |
| Previous-period baseline | 125840 | 0.523377 | 5.166028 | 64.734973 | 8.045805 | 70.499074 | 52.004644 | 44.291777 | -0.007017 |
| Training-mean baseline | 125840 | 0.762404 | 3.710325 | 32.270334 | 5.680698 | 56.793065 | 39.523232 | 31.811072 | -0.056107 |

Train rows: 752,834; test rows: 125,840. Test labels: 2025-01-05 to 2025-12-28.

Final ensemble MAPE excludes 0 test rows. Relative to previous-period baseline, MAE reduction = 94.647%, RMSE reduction = 87.890% (negative means worse).

### corrected_calendar

| Model | samples | R2 | MAE | MSE | RMSE | MAPE | sMAPE | WAPE | Mean_Bias_Error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 595712 | 0.730651 | 3.077160 | 13.833193 | 3.719300 | 58.042236 | 166.083140 | 124.891846 | 2.227266 |
| LightGBM | 595712 | 0.724513 | 3.135875 | 14.148426 | 3.761439 | 58.711265 | 166.048460 | 127.274876 | 2.293167 |
| Random Forest | 595712 | 0.752223 | 2.898436 | 12.725345 | 3.567260 | 57.541831 | 166.159156 | 117.638013 | 2.092147 |
| Weighted Ensemble (ungated) | 595712 | 0.723879 | 3.140991 | 14.181004 | 3.765767 | 58.959227 | 166.038061 | 127.482523 | 2.312205 |
| Final Two-stage Ensemble | 595712 | 0.846941 | 0.950783 | 7.860817 | 2.803715 | 73.923057 | 23.325179 | 38.589175 | -0.304709 |
| Previous-period baseline | 595712 | 0.706030 | 1.432864 | 15.097708 | 3.885577 | 81.645299 | 40.130313 | 58.155232 | -0.001652 |
| Training-mean baseline | 595712 | 0.853512 | 1.135314 | 7.523309 | 2.742865 | 67.911637 | 176.264958 | 46.078677 | -0.013032 |

Train rows: 3,585,285; test rows: 595,712. Test labels: 2025-01-05 to 2025-12-28.

Final ensemble MAPE excludes 469,872 test rows. Relative to previous-period baseline, MAE reduction = 33.645%, RMSE reduction = 27.843% (negative means worse).

## E. Monthly model results

### saved_artifact_diagnostic

| Model | samples | R2 | MAE | MSE | RMSE | MAPE | sMAPE | WAPE | Mean_Bias_Error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 62958 | 0.996053 | 0.748569 | 6.247841 | 2.499568 | 1.788544 | 1.775708 | 3.202434 | -0.080389 |
| LightGBM | 62958 | 0.987243 | 1.492986 | 20.196165 | 4.494014 | 3.684137 | 3.484368 | 6.387105 | -0.116968 |
| Random Forest | 62958 | 0.989038 | 1.275120 | 17.354362 | 4.165857 | 4.951648 | 4.620066 | 5.455056 | 0.004899 |
| Weighted Ensemble (ungated) | 62958 | 0.993232 | 1.020649 | 10.714985 | 3.273375 | 2.051006 | 1.972698 | 4.366409 | -0.093459 |
| Final Two-stage Ensemble | 62958 | 0.993232 | 1.020649 | 10.714985 | 3.273375 | 2.051006 | 1.972698 | 4.366409 | -0.093459 |
| Previous-period baseline | 62958 | 0.914941 | 5.900537 | 134.656088 | 11.604141 | 69.021309 | 50.943617 | 25.242926 | -0.068935 |
| Training-mean baseline | 62958 | 0.957145 | 4.220955 | 67.842844 | 8.236677 | 54.863286 | 38.913578 | 18.057553 | -0.098380 |

Train rows: 376,313; test rows: 62,958. Test labels: 2025-01-01 to 2025-12-01.

Final ensemble MAPE excludes 0 test rows. Relative to previous-period baseline, MAE reduction = 82.702%, RMSE reduction = 71.791% (negative means worse).

### corrected_calendar

| Model | samples | R2 | MAE | MSE | RMSE | MAPE | sMAPE | WAPE | Mean_Bias_Error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 137472 | 0.957969 | 3.542721 | 36.173669 | 6.014455 | 51.000536 | 125.695631 | 33.093936 | 1.438001 |
| LightGBM | 137472 | 0.958220 | 3.539793 | 35.957333 | 5.996443 | 50.979433 | 125.640681 | 33.066583 | 1.436035 |
| Random Forest | 137472 | 0.957756 | 3.633734 | 36.357385 | 6.029709 | 54.198437 | 125.950748 | 33.944126 | 1.661444 |
| Weighted Ensemble (ungated) | 137472 | 0.958211 | 3.536415 | 35.965069 | 5.997088 | 50.832894 | 125.613981 | 33.035027 | 1.442388 |
| Final Two-stage Ensemble | 137472 | 0.959932 | 2.527336 | 34.484360 | 5.872339 | 78.792883 | 69.846763 | 23.608835 | -1.201103 |
| Previous-period baseline | 137472 | 0.923483 | 3.618802 | 65.853919 | 8.115043 | 76.334195 | 93.990918 | 33.804643 | -0.036167 |
| Training-mean baseline | 137472 | 0.961458 | 2.805680 | 33.171126 | 5.759438 | 45.097655 | 137.117557 | 26.208948 | -0.045589 |

Train rows: 824,608; test rows: 137,472. Test labels: 2025-01-01 to 2025-12-01.

Final ensemble MAPE excludes 74,514 test rows. Relative to previous-period baseline, MAE reduction = 30.161%, RMSE reduction = 27.636% (negative means worse).

## F. Classification results

Positive class means recorded sales > 0. Matrices are [[TN, FP], [FN, TP]]. Precision/recall/F1 use the positive class; undefined divisions return zero. Accuracy must be assessed against prevalence and majority-class baseline, not used as a regression metric.

| Horizon | Protocol | accuracy | precision | recall | F1 | macro_F1 | positive_prevalence | majority_baseline_accuracy | confusion_matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| weekly | saved_artifact_diagnostic | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.500000 | 1.000000 | 1.000000 | [[0, 0], [0, 125840]] |
| weekly | corrected_calendar | 0.904863 | 0.986988 | 0.556977 | 0.712101 | 0.827559 | 0.211243 | 0.788757 | [[468948, 924], [55750, 70090]] |
| monthly | saved_artifact_diagnostic | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.500000 | 1.000000 | 1.000000 | [[0, 0], [0, 62958]] |
| monthly | corrected_calendar | 0.661182 | 0.997147 | 0.260920 | 0.413612 | 0.587688 | 0.457970 | 0.542030 | [[74467, 47], [46531, 16427]] |

Both original classifiers have only class [1] and their original test sets have no negatives. Perfect positive-class metrics there measure a trivial all-positive task; no no-demand detection has been demonstrated. The corrected models use both observed sales and restored zero-sales periods.

Weekly corrected classifier detects 55.698% of positive sales periods (recall), with 98.699% positive precision. Low recall causes zero forecasts for many periods with sales and contributes to underprediction.

Monthly corrected classifier detects 26.092% of positive sales periods (recall), with 99.715% positive precision. Low recall causes zero forecasts for many periods with sales and contributes to underprediction.

## G. Model comparison

- weekly / saved_artifact_diagnostic: best individual/final model by MAE: **Final Two-stage Ensemble**; by RMSE: **XGBoost**. Including baselines and ungated diagnostic: MAE winner **Weighted Ensemble (ungated)**, RMSE winner **XGBoost**.
- weekly / corrected_calendar: best individual/final model by MAE: **Final Two-stage Ensemble**; by RMSE: **Final Two-stage Ensemble**. Including baselines and ungated diagnostic: MAE winner **Final Two-stage Ensemble**, RMSE winner **Training-mean baseline**.
- monthly / saved_artifact_diagnostic: best individual/final model by MAE: **XGBoost**; by RMSE: **XGBoost**. Including baselines and ungated diagnostic: MAE winner **XGBoost**, RMSE winner **XGBoost**.
- monthly / corrected_calendar: best individual/final model by MAE: **Final Two-stage Ensemble**; by RMSE: **Final Two-stage Ensemble**. Including baselines and ungated diagnostic: MAE winner **Final Two-stage Ensemble**, RMSE winner **Training-mean baseline**.

Model selection above is a descriptive comparison on the held-out year; deploying the winner or tuning on these results requires a new validation/test period. `model_comparison.csv` includes all train and test scores, the sample count, protocol and horizon. No weekly/monthly pooled score is reported.

## H. Potential problems

- **Target leakage**: same-period `Total_LKR` is aggregated from the very sales being predicted. It is unavailable before that period and encodes quantity. Same-period realized average prices are also not guaranteed known in advance. High saved-artifact scores cannot establish forecasting skill.
- **Incomplete calendars**: original `shift(1)` refers to previous observed sales period, not necessarily the previous calendar period. Periods with no transactions are absent, eliminating the negative class. Original rolling expressions shift within product and then roll globally. At present the NaN at each product boundary prevents retained cross-product windows (because min_periods equals the window); the expression is fragile, not evidence of retained cross-product leakage. Corrected rolling is strictly per product.
- **API transformation mismatch**: `app/main.py` and `.env.example` default `MODEL_USES_LOG_TARGET=true`, but training uses raw Quantity. The 1,000,000 upper bound/overflow fallback masks large erroneous expm1 values; smaller raw predictions can still be grossly inflated. Proposed fix: set false for this artifact and store/validate target scale in future artifact metadata. No production setting was changed.
- **API date schema mismatch**: `DATE_CANDIDATE_COLUMNS` omits actual `Week_Ending_Sunday`, so weekly latest-row selection depends on file order. Product lookup works because the detector matches `ProductId` to `ProductID` without case sensitivity. Monthly `Month_Start` is also recognized. Proposed fix: recognize the weekly date column and require explicit forecast period validation.
- **API forecast semantics**: latest stored completed-period feature row is reused without building the next period's lags/calendar/prices. This is a historical row prediction, not verified future inference. The API computes classifier output but does not gate regression with it, unlike training evaluation. `MODEL_PATH` is documented but `app/main.py` hardcodes its artifact path. No explicit dotenv loader is used.
- **Hardcoded health metrics**: `/api/model-health` returns weekly R² 0.982, monthly R² 0.975, weekly MAPE 0.72 and monthly MAPE 0.86 with status Excellent. These are literals, not measured metrics. Do not use them on a portfolio. `/health` is only a liveness response.
- **Other inference paths**: `app/api/main.py` expects absent `models/xgboost_champion.pkl`, which is a different artifact/schema. `PredictorService.predict()` returns the literal 1.0 and its route module is not included in the documented main app. These cannot be evaluated as learned forecasts.
- **Preprocessing limitations**: original cleaning truncates fractional quantities, rounds transaction revenue/prices and excludes records with missing required fields. The raw source is missing, so lost records, returns, source authenticity and stock availability cannot be checked. Reconstructing the stored features verifies consistency with the cleaned extract only.

### Training versus test (overfitting diagnostics)

| Horizon | Protocol | Model | Train R2 | Test R2 | Train MAE | Test MAE |
| --- | --- | --- | --- | --- | --- | --- |
| weekly | saved_artifact_diagnostic | XGBoost | 0.994598 | 0.994485 | 0.324658 | 0.290899 |
| weekly | saved_artifact_diagnostic | LightGBM | 0.989022 | 0.990344 | 0.462155 | 0.414908 |
| weekly | saved_artifact_diagnostic | Random Forest | 0.978189 | 0.966262 | 0.688190 | 0.840797 |
| weekly | saved_artifact_diagnostic | Final Two-stage Ensemble | 0.992797 | 0.993010 | 0.318342 | 0.276550 |
| weekly | corrected_calendar | XGBoost | 0.729170 | 0.730651 | 3.079518 | 3.077160 |
| weekly | corrected_calendar | LightGBM | 0.722201 | 0.724513 | 3.138658 | 3.135875 |
| weekly | corrected_calendar | Random Forest | 0.751608 | 0.752223 | 2.894591 | 2.898436 |
| weekly | corrected_calendar | Final Two-stage Ensemble | 0.847079 | 0.846941 | 0.945007 | 0.950783 |
| monthly | saved_artifact_diagnostic | XGBoost | 0.996615 | 0.996053 | 0.736711 | 0.748569 |
| monthly | saved_artifact_diagnostic | LightGBM | 0.987236 | 0.987243 | 1.517399 | 1.492986 |
| monthly | saved_artifact_diagnostic | Random Forest | 0.990322 | 0.989038 | 1.205377 | 1.275120 |
| monthly | saved_artifact_diagnostic | Final Two-stage Ensemble | 0.993604 | 0.993232 | 1.034089 | 1.020649 |
| monthly | corrected_calendar | XGBoost | 0.958667 | 0.957969 | 3.505585 | 3.542721 |
| monthly | corrected_calendar | LightGBM | 0.957823 | 0.958220 | 3.537686 | 3.539793 |
| monthly | corrected_calendar | Random Forest | 0.958144 | 0.957756 | 3.622283 | 3.633734 |
| monthly | corrected_calendar | Final Two-stage Ensemble | 0.960145 | 0.959932 | 2.509255 | 2.527336 |

Train scores are in-sample diagnostics. A small train/test gap does not rule out leakage or selection bias. Pooled R² may be dominated by demand differences between products; these values do not establish robust performance for every product, demand segment or future period.

## I. Conclusions

The saved models can predict compatible historical feature rows, but their original evaluation contains unavailable revenue and excludes zero-sales periods. The corrected experiment measures a separate, explicitly documented one-period-ahead recorded-sales task. Assess its MAE/RMSE/WAPE and baseline comparison in sections D/E. The measured offline results do not validate the current production API, business impact, stockout reduction or deployment success.

Weekly corrected final ensemble: MAE is 16.254% lower than the training-mean baseline, but RMSE is 2.218% higher. Mean bias is -0.304709 quantity units per product-period. The ensemble improves typical absolute error but does not beat the simple mean on squared-error performance. The small in-sample/test gap does not show large aggregate overfitting, but it cannot rule out product-level weaknesses or future distribution changes.

Monthly corrected final ensemble: MAE is 9.921% lower than the training-mean baseline, but RMSE is 1.960% higher. Mean bias is -1.201103 quantity units per product-period. The ensemble improves typical absolute error but does not beat the simple mean on squared-error performance. The small in-sample/test gap does not show large aggregate overfitting, but it cannot rule out product-level weaknesses or future distribution changes.

## J. Portfolio-ready metrics

- **Weekly**: 'In an offline 2025 chronological evaluation, an evaluation-only retrained two-stage ensemble achieved R² 0.846941, MAE 0.950783, RMSE 2.803715 recorded quantity units per product-period and WAPE 38.589175% on 595,712 product-periods. Missing calendar periods were treated as zero recorded sales; models trained on 2019–2024 and forecasts used only prior completed-period information.'
- **Monthly**: 'In an offline 2025 chronological evaluation, an evaluation-only retrained two-stage ensemble achieved R² 0.959932, MAE 2.527336, RMSE 5.872339 recorded quantity units per product-period and WAPE 23.608835% on 137,472 product-periods. Missing calendar periods were treated as zero recorded sales; models trained on 2019–2024 and forecasts used only prior completed-period information.'

Always label these as offline corrected-experiment results, not deployed-model metrics. Do not display saved-artifact diagnostics, hardcoded health numbers, trivial original classifier accuracy or unsupported business claims as portfolio forecasting performance.

## Reproduction and outputs

From the ML Engine directory:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_models.py --output reports_reproduced --threads 4
.\.venv\Scripts\python.exe -m unittest discover -s scripts/tests -p "test_evaluate_models.py"
```

Repeat feature reconstruction and held-out predictions from the saved artifacts without refitting:

```powershell
.\.venv\Scripts\python.exe scripts\verify_evaluation.py --report-dir reports --threads 4
```

Default `--output reports` refuses to overwrite an existing directory. Use a fresh output directory on reruns. `--skip-corrected` produces saved diagnostics only. `--cleaned`, `--model`, `--weekly-features` and `--monthly-features` accept explicit local paths. The cleaned extract is sufficient; restoring the raw CSV is required only to audit original cleaning.

Files: horizon metrics JSONs; classification metrics JSON; train/test model comparison CSV; product-period actual/predicted/error CSV for every test model and baseline; actual-versus-predicted, error distribution, weekly/monthly performance and comparison plots; hashed audit manifest; exact Python dependency freeze; evaluation-only corrected artifacts under `local_artifacts/`. The report and metrics contain no customer records. Row-level outputs and retrained artifacts are Git-ignored; do not upload private datasets. Nothing was committed or pushed.

Reproducibility: input and evaluator hashes, source revision, model parameters, seed, thread count and package versions are recorded. Validation checks CSV alignment, recomputed metrics, sample compatibility, source feature reconstruction, input immutability and chronological cutoffs. A second invocation with the same environment/data should reproduce the scores within numeric tolerance; bitwise equality across different library versions/hardware is not guaranteed.

### Executed reproducibility check

Second feature construction and model-prediction pass: **passed**. The source input hashes matched. All saved and corrected test-model/baseline metrics matched within 1e−10 numeric tolerance. All exported CSV metrics were recalculated again. This repeats predictions from saved models; it is not a second independent training run.

The executed evaluator source snapshot is preserved locally at `local_artifacts/evaluator_executed.py`; its SHA-256 is `evaluator_sha256` in the manifest. After computation, report prose and audit checks were extended; final source hashes are recorded under `post_run_reporting_update`. Forecast feature/model/metric calculations were unchanged, and the second prediction pass validated all numeric results.
