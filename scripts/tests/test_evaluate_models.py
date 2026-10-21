"""Evaluation correctness checks; small fixtures are not performance measurements."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("evaluate_models", Path(__file__).resolve().parents[1] / "evaluate_models.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def sample(periods, quantities, products=None):
    n = len(periods)
    return pd.DataFrame({"period": pd.to_datetime(periods), "ProductID": products or ["P1"] * n,
                         "Quantity": quantities, "UnitPrice": np.arange(n) + 10.,
                         "BuyingPrice": np.arange(n) + 7., "SellingPrice": np.arange(n) + 12.,
                         "Total_LKR": np.array(quantities) * 10.})


class AuditTests(unittest.TestCase):
    def test_metric_definitions_and_zero_handling(self):
        m = audit.regression_metrics([0, 2, 4], [1, 3, 2])
        self.assertAlmostEqual(m["MAE"], 4 / 3)
        self.assertAlmostEqual(m["MSE"], 2)
        self.assertAlmostEqual(m["RMSE"], np.sqrt(2))
        self.assertAlmostEqual(m["R2"], .25)
        self.assertAlmostEqual(m["MAPE"], 50)
        self.assertAlmostEqual(m["WAPE"], 100 * 4 / 6)
        self.assertEqual(m["MAPE_excluded_samples"], 1)
        z = audit.regression_metrics([0, 0], [0, 0])
        self.assertIsNone(z["MAPE"])
        self.assertIsNone(z["WAPE"])
        self.assertIsNone(z["R2"])
        self.assertEqual(z["sMAPE"], 0)
        self.assertIsNone(audit.regression_metrics([1e-10], [1])["MAPE"])

    def test_alignment_and_nonfinite_rejected(self):
        for actual, pred in [([1, 2], [1]), ([1], [np.nan]), ([], [])]:
            with self.assertRaises(ValueError):
                audit.regression_metrics(actual, pred)

    def test_monthly_missing_periods_are_zero_and_lags_calendar_based(self):
        a = sample(["2024-01-01", "2024-04-01", "2024-05-01"], [8, 3, 9])
        panel = audit.corrected_panel(a, "monthly").set_index("Month_Start")
        april = panel.loc[pd.Timestamp("2024-04-01")]
        self.assertEqual(april.lag_1_month, 0)
        self.assertEqual(april.lag_2_months, 0)
        self.assertAlmostEqual(april.rolling_mean_3_months, 8 / 3, places=5)
        self.assertEqual(april.UnitPrice, 10)  # January price, not April realized price.

    def test_current_and_future_targets_cannot_change_current_inputs(self):
        periods = pd.date_range("2024-01-07", periods=9, freq="W-SUN")
        a = sample(periods, list(range(1, 10)))
        original = audit.corrected_panel(a, "weekly")
        changed = a.copy()
        changed.loc[changed.period >= periods[6], ["Quantity", "Total_LKR", *audit.PRICES]] = 999999
        modified = audit.corrected_panel(changed, "weekly")
        row_a = original[original.Week_Ending_Sunday == periods[6]].drop(columns="Quantity")
        row_b = modified[modified.Week_Ending_Sunday == periods[6]].drop(columns="Quantity")
        pd.testing.assert_frame_equal(row_a, row_b)

    def test_product_histories_do_not_mix(self):
        dates = pd.date_range("2024-01-01", periods=5, freq="MS")
        a = pd.concat([sample(dates, [2] * 5, ["P1"] * 5), sample(dates, [100] * 5, ["P2"] * 5)])
        panel = audit.corrected_panel(a, "monthly")
        self.assertTrue(panel[panel.ProductID == "P1"].rolling_mean_3_months.eq(2).all())
        self.assertTrue(panel[panel.ProductID == "P2"].rolling_mean_3_months.eq(100).all())

    def test_single_class_report_does_not_claim_detection_skill(self):
        m = audit.classification_metrics([1, 1], [1, 1], [1])
        self.assertEqual(m["accuracy"], 1)
        self.assertEqual(m["negative_support"], 0)
        self.assertFalse(m["valid_two_class_evaluation"])
        self.assertEqual(m["confusion_matrix"], [[0, 0], [0, 2]])

    def test_chronological_split_keeps_periods_disjoint(self):
        a = pd.DataFrame({"date": pd.to_datetime(["2018-12-01", "2019-01-01", "2024-12-01", "2025-01-01", "2026-01-01"])})
        train, test = audit.time_based_train_test_split(a, "date")
        self.assertEqual(len(train), 2)
        self.assertEqual(len(test), 1)
        self.assertLess(train.date.max(), test.date.min())

    def test_training_target_complete_before_first_test_origin(self):
        for tf, previous, following in [("weekly", "2024-12-29", "2025-01-05"),
                                         ("monthly", "2024-12-01", "2025-01-01")]:
            train = pd.DataFrame({"date": pd.to_datetime([previous])})
            test = pd.DataFrame({"date": pd.to_datetime([following])})
            checked = audit.assert_chronology(train, test, "date", tf)
            self.assertTrue(checked["training_targets_complete_before_test_forecast"])
        with self.assertRaises(ValueError):
            audit.assert_chronology(pd.DataFrame({"date": pd.to_datetime(["2025-01-01"])}),
                                   pd.DataFrame({"date": pd.to_datetime(["2025-01-05"])}), "date", "weekly")


if __name__ == "__main__":
    unittest.main()
