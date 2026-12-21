"""Exercise the deployed entry point and synthetic-data workflow on Python 3.12."""
import io
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
import sys

import pandas as pd
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ANALYTE_ORDER = ('RBC', 'WBC_4', 'PLT_3', 'HCT_2', 'HGB', 'MCV_3', 'RDW_3', 'MCH', 'MCHC', 'NEUT_4', 'LYMPH_4', 'MONO_4', 'EOS_4', 'BASO_4', 'MXD_2')


def finish_job(app):
    job = app.session_state["regression_2_job"]
    job.thread.join(timeout=80)
    if job.thread.is_alive():
        raise AssertionError("Analysis did not finish within 80 seconds")
    app.run()


class AppWorkflowTests(unittest.TestCase):
    def test_fisher_only_interface_and_analysis(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
        app.checkbox[0].check().run()
        self.assertTrue(any("V4 · Fisher-z only" in c.value for c in app.caption))
        self.assertTrue(any(c.value == "Pearson’s R 95% CI: Fisher-z" for c in app.caption))
        for collection in (app.checkbox, app.number_input, app.radio):
            self.assertFalse(any("bootstrap" in widget.label.lower() for widget in collection))
        next(b for b in app.button if b.label == "Run Regression 2").click().run()
        finish_job(app)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        metrics = app.session_state["regression_2_output"]["result"]["tables"]["Regression Results"]
        self.assertTrue(metrics.bootstrap_requested.eq(0).all())
        self.assertTrue(metrics.bootstrap_successful.eq(0).all())
        self.assertTrue(metrics.correlation_ci_method.eq("Fisher-z").all())
        self.assertTrue(metrics.huber_slope_ci95_low.isna().all())
        self.assertTrue(metrics.huber_intercept_ci95_low.isna().all())

    def test_requested_order_missing_columns_and_extra_analytes(self):
        frame = pd.DataFrame({
            "Donor": list("ABCD"), "Extra_ref": range(4), "MXD_ref": range(4),
            "PLT_ref": range(4), "MXD": range(4), "PLT_3_C": range(4),
            "Extra": range(4), "PLT_3": range(4), "WBC_2_C": range(4), "WBC_ref": range(4),
        })
        with patch("regression_core.read_upload", return_value={"CSV": frame}):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
            app.checkbox[0].check().run()

            def checklist():
                return {c.label[8:]: c for c in app.checkbox
                        if c.label.startswith("Include ") and not c.label.startswith("Include group:")}

            boxes = checklist()
            self.assertEqual(list(boxes), list(ANALYTE_ORDER) + ["MXD", "PLT_3_C", "Extra", "WBC_2_C"])
            self.assertEqual([name for name, box in boxes.items() if box.value], ["PLT_3"])
            self.assertIsNone(next(s for s in app.selectbox if s.label == "Measured (Y)").value)
            self.assertEqual([s.value for s in app.selectbox if s.label == "Reference (X)"][2], "PLT_ref")
            boxes["PLT_3"].uncheck()
            boxes["WBC_2_C"].check().run()
            app.run()
            self.assertEqual([name for name, box in checklist().items() if box.value], ["WBC_2_C"])

    def test_order_exclusion_and_plain_tables_in_app(self):
        data = {"Donor": [f"D{i}" for i in range(8)], "WBC_2_C": range(8), "WBC_ref": range(8),
                "PLT_3_C": range(8), "PLT_ref": range(8), "MXD": range(8), "MXD_ref": range(8)}
        for name in reversed(ANALYTE_ORDER):
            data[name] = [1.2 * i + 0.4 + (i % 2) * 0.01 for i in range(1, 9)]
            data[name + "_ref"] = list(range(1, 9))
        frame = pd.DataFrame(data)
        with patch("regression_core.read_upload", return_value={"CSV": frame}):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=90).run()
            app.checkbox[0].check().run()
            analytes = [c for c in app.checkbox if c.label.startswith("Include ") and not c.label.startswith("Include group:")]
            self.assertEqual([c.label for c in analytes],
                             [f"Include {name}" for name in (*ANALYTE_ORDER, "WBC_2_C", "PLT_3_C", "MXD")])
            self.assertEqual([c.label for c in analytes if c.value], [f"Include {name}" for name in ANALYTE_ORDER])
            for checkbox in analytes:
                if checkbox.label not in ("Include RBC", "Include PLT_3", "Include MXD_2"):
                    checkbox.uncheck()
            next(b for b in app.button if b.label == "Run Regression 2").click().run()
            finish_job(app)
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.error), 0)
            metrics = app.session_state["regression_2_output"]["result"]["tables"]["Regression Results"]
            self.assertEqual(metrics.analyte.tolist(), ["RBC", "PLT_3", "MXD_2"])
            self.assertEqual(len(app.get("arrow_data_frame")), 0)
            self.assertTrue(any('r2-table-wrap' in element.value for element in app.markdown))
            next(c for c in app.checkbox if c.label == "Include PLT_3").uncheck().run()
            self.assertTrue(any("Settings or input changed" in item.value for item in app.info))
            self.assertTrue(any(item.value == "Regression results" for item in app.subheader))
            self.assertEqual(len(app.get("download_button")), 3)

    def test_manual_mapping_missing_analyte_and_custom_group(self):
        frame = pd.DataFrame({"Donor": ["A", "B", "C", "D"], "X": [1, 2, 3, 4], "Y": [2.1, 4.2, 6.1, 8.3]})
        with patch("regression_core.read_upload", return_value={"CSV": frame}):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=90).run()
            app.checkbox[0].check().run()
            next(c for c in app.checkbox if c.label == "Include RBC").check()
            next(s for s in app.selectbox if s.label == "Measured (Y)").select("Y")
            next(s for s in app.selectbox if s.label == "Reference (X)").select("X")
            next(n for n in app.number_input if n.label == "Additional custom groups").set_value(1).run()
            next(c for c in app.checkbox if c.label == "Include group: All").uncheck()
            next(c for c in app.checkbox if c.label == "Include group: Custom group 1").check()
            [s for s in app.multiselect if s.label == "Specimen types"][-1].set_value(["All"])
            next(b for b in app.button if b.label == "Run Regression 2").click().run()
            finish_job(app)
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.error), 0)
            metrics = app.session_state["regression_2_output"]["result"]["tables"]["Regression Results"]
            self.assertEqual(metrics.analyte.tolist(), ["Y"])
            self.assertEqual(metrics.analysis_group.tolist(), ["Custom group 1"])

    def test_synthetic_analysis_and_downloads(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                               default_timeout=90).run()
        self.assertEqual(len(app.exception), 0)
        app.checkbox[0].check().run()
        self.assertEqual(len(app.exception), 0)
        next(b for b in app.button if b.label == "Run Regression 2").click().run()
        finish_job(app)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        saved = app.session_state["regression_2_output"]
        metrics = saved["result"]["tables"]["Regression Results"]
        self.assertFalse(metrics.empty)
        self.assertTrue(metrics["huber_slope"].notna().all())
        workbook = pd.read_excel(io.BytesIO(saved["workbook"]), sheet_name=None)
        self.assertIn("Regression Results", workbook)
        self.assertIn("Bias Results", workbook)
        self.assertTrue(metrics.bias.notna().all())
        self.assertTrue(any("Bias — retained paired readings" in item.value for item in app.subheader))
        self.assertTrue(any("Absolute bias (%)" in item.value for item in app.markdown))
        next(b for b in app.button if b.label.startswith("Prepare all plots")).click().run()
        self.assertEqual(len(app.exception), 0)
        with zipfile.ZipFile(io.BytesIO(app.session_state["regression_2_plots"])) as plots:
            self.assertTrue(any(name.endswith(".png") for name in plots.namelist()))
            self.assertTrue(any(name.endswith(".pdf") for name in plots.namelist()))
        next(c for c in app.checkbox if c.label == "Show normal-range markers on plots").uncheck().run()
        self.assertTrue(any("Settings or input changed" in item.value for item in app.info))


if __name__ == "__main__":
    unittest.main()
