from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from hipno.reporting import audit_paper_cohort_counts as audit


def _write_eval_split(root: Path, split: str, subject: int, source: str) -> None:
    folder = root / split
    folder.mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "subject_id": [subject],
            "record_id": [f"case_{subject}"],
            "clean_window_order": [0],
            "abp_mae": [1.0],
            "tau_valid_raw": [True],
            "tau_valid_eval": [True],
            "tau_obs": [0.8],
            "tau_pred": [0.9],
            "tau_obs_log": [-0.2231],
            "log_tau_pred": [-0.1054],
        }
    )
    frame.to_csv(folder / "window_metrics.csv", index=False)
    with_co = frame.assign(
        co_valid_raw=True,
        co_valid_eval=True,
        co_ref_l_min=5.0,
        co_label_source=source,
    )
    with_co.to_csv(folder / "window_metrics_with_co.csv", index=False)
    (folder / "summary.json").write_text(
        json.dumps({"n_input_windows": 1, "n_windows": 1}), encoding="utf-8"
    )


class PaperCohortAuditTest(unittest.TestCase):
    def test_strict_audit_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self._run_end_to_end(Path(directory))

    def _run_end_to_end(self, tmp_path: Path) -> None:
        qc = tmp_path / "qc_windows.csv"
        selected = tmp_path / "selected_windows.csv"
        meta = tmp_path / "meta"
        eval_dir = tmp_path / "eval"
        co_dir = tmp_path / "co"
        out = tmp_path / "out"
        meta.mkdir()
        co_dir.mkdir()

        selected_frame = pd.DataFrame(
            {
                "subject_id": [1, 2, 3],
                "record_id": ["case_1", "case_2", "case_3"],
                "split": ["training", "validation", "testing"],
                "source_manifest_row": [0, 1, 2],
                "window_index": [0, 0, 0],
                "co_valid": [True, True, True],
                "co_label_source": ["EV1000/CO", "Vigileo/CO", "CardioQ/CO|EV1000/CO"],
            }
        )
        selected_frame.to_csv(selected, index=False)
        pd.DataFrame(
            {
                "subject_id": [1, 2, 3, 4],
                "record_id": ["case_1", "case_2", "case_3", "case_4"],
                "source_manifest_row": [0, 1, 2, 3],
                "window_index": [0, 0, 0, 0],
                "waveform_qc_pass": [True, True, True, False],
                "qc_valid": [True, True, True, False],
                "co_valid": [True, True, True, True],
                "co_label_source": [
                    "EV1000/CO",
                    "Vigileo/CO",
                    "CardioQ/CO|EV1000/CO",
                    "Vigilance/CO",
                ],
            }
        ).to_csv(qc, index=False)

        definitions = (
            ("training", "training_meta.csv", 1, "EV1000/CO", "train"),
            ("validation", "validation_meta.csv", 2, "Vigileo/CO", "validation"),
            ("test", "testing_meta.csv", 3, "CardioQ/CO|EV1000/CO", "test"),
        )
        for split, meta_name, subject, source, co_name in definitions:
            pd.DataFrame(
                {
                    "subject_id": [subject],
                    "record_id": [f"case_{subject}"],
                    "n_selected_windows": [1],
                }
            ).to_csv(meta / meta_name, index=False)
            _write_eval_split(eval_dir, split, subject, source)
            calibrated = pd.read_csv(eval_dir / split / "window_metrics_with_co.csv")
            calibrated.to_csv(co_dir / f"{co_name}_calibrated_window_predictions.csv", index=False)

        argv = [
            "audit_paper_cohort_counts.py",
            "--qc-windows",
            str(qc),
            "--selected-windows",
            str(selected),
            "--meta-dir",
            str(meta),
            "--eval-dir",
            str(eval_dir),
            "--co-dir",
            str(co_dir),
            "--out-dir",
            str(out),
            "--chunk-size",
            "2",
        ]
        with mock.patch.object(sys, "argv", argv):
            self.assertEqual(audit.main(), 0)

        counts = pd.read_csv(out / "paper_cohort_counts.csv")
        test_tau = counts[
            (counts["task"] == "Tau validation")
            & (counts["stage"] == "tau_valid_eval")
            & (counts["split"] == "test")
        ].iloc[0]
        self.assertEqual(int(test_tau["n_windows"]), 1)
        self.assertEqual(int(test_tau["n_patients"]), 1)

        devices = pd.read_csv(out / "co_device_counts.csv")
        final_test = devices[(devices["stage"] == "co_calibrated") & (devices["split"] == "test")]
        self.assertEqual(int(final_test.loc[final_test["device"] == "CardioQ", "n_windows"].iloc[0]), 1)
        self.assertEqual(int(final_test.loc[final_test["device"] == "EV1000", "n_windows"].iloc[0]), 1)
        self.assertEqual(
            int(final_test.loc[final_test["device"] == "ALL_DEVICE_UNION", "n_windows"].iloc[0]), 1
        )
        self.assertTrue(json.loads((out / "audit_manifest.json").read_text())["all_checks_passed"])


if __name__ == "__main__":
    unittest.main()
