import numpy as np
import pandas as pd

from hipno.calibration.co_calibration import (
    BASE_FEATURES,
    CO_REF_COL,
    DEVICE_AWARE_MODELS,
    EHR_FEATURES,
    MODEL_FEATURES,
    MODEL_ORDER,
    PATIENT_HUBER_MODELS,
    MATCHED_HR_METHOD_ID,
    SHARED_COHORT_FEATURES,
    _add_transformed_features,
    _co_valid_mask,
    _one_hot_device,
    _require_matched_hr_provenance,
    _require_shared_calibration_cohort,
    agreement_metrics,
    fit_patient_huber,
    fit_ridge,
    select_patient_huber_by_group_cv,
)


def _matched_hr_audit_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "hr_method_id": [MATCHED_HR_METHOD_ID, MATCHED_HR_METHOD_ID],
            "hr_ecg_raw_bpm": [150.0, 142.0],
            "hr_ecg_bpm": [75.0, 71.0],
            "n_ecg_peaks_raw": [24, 22],
            "n_ecg_peaks_matched": [12, 11],
            "n_abp_peaks_for_hr": [12, 11],
            "ecg_abp_hr_match_fraction": [1.0, 1.0],
            "ecg_abp_lag_mean_sec": [0.22, 0.24],
            "ecg_abp_lag_cv": [0.08, 0.10],
            "ecg_abp_lag_valid": [True, True],
        }
    )


def test_abcde_rejects_legacy_raw_peak_hr_without_matched_provenance() -> None:
    legacy = pd.DataFrame({"hr_ecg_bpm": [150.0, 142.0]})
    try:
        _require_matched_hr_provenance({"train": legacy})
    except ValueError as exc:
        assert "hr_method_id" in str(exc)
    else:
        raise AssertionError("Legacy raw-peak HR was accepted for Models A--E.")


def test_abcde_accepts_qualified_matched_hr_and_reports_ratio() -> None:
    audit = _require_matched_hr_provenance({"train": _matched_hr_audit_frame()})
    assert audit["train"]["hr_method_id"] == MATCHED_HR_METHOD_ID
    assert audit["train"]["n_windows"] == 2
    assert float(audit["train"]["raw_to_matched_hr_median_ratio"]) == 2.0


def test_declared_valid_co_requires_a_finite_reference() -> None:
    frame = pd.DataFrame(
        {
            CO_REF_COL: [np.nan, 5.0],
            "co_valid_eval": [True, True],
        }
    )
    try:
        _co_valid_mask(frame, min_co=1.0, max_co=15.0)
    except ValueError:
        return
    raise AssertionError("A declared-valid non-finite CO reference was silently excluded.")


def test_agreement_metrics_reject_nonfinite_pairs_instead_of_dropping_them() -> None:
    try:
        agreement_metrics(
            np.asarray([4.0, np.nan]),
            np.asarray([4.1, 5.0]),
        )
    except ValueError:
        return
    raise AssertionError("Non-finite CO pairs were silently discarded.")


def test_model_definitions_exactly_match_manuscript_abcde() -> None:
    assert MODEL_ORDER == ("A", "B", "C", "D", "E")
    assert MODEL_FEATURES == {
        "A": BASE_FEATURES,
        "B": BASE_FEATURES + EHR_FEATURES,
        "C": BASE_FEATURES + EHR_FEATURES,
        "D": BASE_FEATURES + EHR_FEATURES + ("log_U_mean",),
        "E": BASE_FEATURES + EHR_FEATURES + ("log_U_mean",),
    }
    assert DEVICE_AWARE_MODELS == {"C", "D", "E"}
    assert PATIENT_HUBER_MODELS == {"E"}


def test_ridge_recovers_log_linear_co_relation() -> None:
    n_subjects = 40
    subject = np.repeat(np.arange(n_subjects), 4)
    x1 = np.repeat(np.linspace(-1.0, 1.0, n_subjects), 4)
    x2 = np.tile(np.linspace(-0.3, 0.3, 4), n_subjects)
    frame = pd.DataFrame(
        {
            "subject_id": subject,
            "x1": x1,
            "x2": x2,
            CO_REF_COL: np.exp(1.4 + 0.5 * x1 - 0.25 * x2),
        }
    )

    model = fit_ridge(frame, ["x1", "x2"], alpha=0.0)
    np.testing.assert_allclose(model.predict(frame), frame[CO_REF_COL], rtol=1e-10, atol=1e-10)


def test_ridge_retains_zero_variance_feature_with_zero_coefficient() -> None:
    n_subjects = 20
    x = np.linspace(-1.0, 1.0, n_subjects)
    frame = pd.DataFrame(
        {
            "subject_id": np.arange(n_subjects),
            "varying_feature": x,
            "required_constant_feature": np.ones(n_subjects),
            CO_REF_COL: np.exp(1.4 + 0.5 * x),
        }
    )
    model = fit_ridge(
        frame,
        ["varying_feature", "required_constant_feature"],
        alpha=0.01,
    )
    assert model.features == ["varying_feature", "required_constant_feature"]
    assert model.inactive_features == ("required_constant_feature",)
    assert model.scale_[1] == 1.0
    assert abs(float(model.coef_[1])) < 1e-12
    assert np.isfinite(model.predict(frame)).all()


def test_patient_huber_fits_patient_median_target_with_outlier() -> None:
    n_subjects = 40
    subject = np.repeat(np.arange(n_subjects), 4)
    x_subject = np.linspace(-1.0, 1.0, n_subjects)
    x = np.repeat(x_subject, 4)
    co = np.exp(1.2 + 0.6 * x)
    co[subject == n_subjects - 1] *= 50.0
    frame = pd.DataFrame({"subject_id": subject, "x": x, CO_REF_COL: co})

    model = fit_patient_huber(frame, ["x"], alpha=0.01, epsilon=1.35)
    clean = frame[frame["subject_id"] < n_subjects - 1]
    log_error = np.abs(np.log(model.predict(clean)) - np.log(clean[CO_REF_COL].to_numpy(float)))

    assert model.n_fit_subjects == n_subjects
    assert model.n_iterations > 0
    assert float(np.median(log_error)) < 0.02


def test_patient_huber_retains_zero_variance_feature_with_zero_coefficient() -> None:
    n_subjects = 20
    x = np.linspace(-1.0, 1.0, n_subjects)
    frame = pd.DataFrame(
        {
            "subject_id": np.arange(n_subjects),
            "varying_feature": x,
            "required_constant_feature": np.ones(n_subjects),
            CO_REF_COL: np.exp(1.2 + 0.4 * x),
        }
    )
    model = fit_patient_huber(
        frame,
        ["varying_feature", "required_constant_feature"],
        alpha=0.01,
        epsilon=1.35,
    )
    assert model.features == ["varying_feature", "required_constant_feature"]
    assert model.inactive_features == ("required_constant_feature",)
    assert model.scale_[1] == 1.0
    assert abs(float(model.coef_[1])) < 1e-12
    assert np.isfinite(model.predict(frame)).all()


def test_patient_huber_group_cv_handles_rare_indicator_lost_by_patient_median() -> None:
    n_subjects = 100
    subject = np.repeat(np.arange(n_subjects), 3)
    patient_x = np.linspace(-1.0, 1.0, n_subjects)
    x = np.repeat(patient_x, 3)
    rare_indicator = np.tile([1.0, 0.0, 0.0], n_subjects)
    patient_effect = 0.03 * np.sin(np.arange(n_subjects))
    co = np.exp(1.2 + 0.4 * x + np.repeat(patient_effect, 3))
    frame = pd.DataFrame(
        {
            "subject_id": subject,
            "varying_feature": x,
            "rare_device_indicator": rare_indicator,
            CO_REF_COL: co,
        }
    )

    alpha, epsilon, rows = select_patient_huber_by_group_cv(
        frame,
        ["varying_feature", "rare_device_indicator"],
        alphas=[0.01],
        epsilons=[1.35],
        n_folds=5,
    )

    assert alpha == 0.01
    assert epsilon == 1.35
    assert len(rows) == 1
    assert np.isfinite(rows[0]["cv_patient_mae"])


def test_feature_transform_uses_only_canonical_manuscript_inputs() -> None:
    frame = pd.DataFrame(
        {
            "pred_map": [80.0, 100.0],
            "pred_pp": [40.0, 50.0],
            "hr_ecg_bpm": [60.0, 75.0],
            "tau_pred": [0.8, 1.0],
            "U_mean": [70.0, 90.0],
            "age_years": [50.0, 70.0],
            "sex_male": [0.0, 1.0],
            "bsa_m2": [1.7, 2.0],
        }
    )
    transformed = _add_transformed_features(frame)
    np.testing.assert_allclose(
        transformed[[*BASE_FEATURES, "log_U_mean", "log_bsa_m2"]].to_numpy(float),
        np.log(frame[["pred_map", "pred_pp", "hr_ecg_bpm", "tau_pred", "U_mean", "bsa_m2"]]),
    )


def test_shared_abcde_cohort_rejects_nonfinite_required_input_without_filtering() -> None:
    valid = pd.DataFrame(
        {
            "subject_id": [1, 2],
            CO_REF_COL: [4.5, 5.5],
            "co_label_source": ["device_a", "device_b"],
            **{
                feature: [float(index + 1), float(index + 2)]
                for index, feature in enumerate(SHARED_COHORT_FEATURES)
            },
        }
    )
    prediction_sets = {
        "train": valid.copy(),
        "validation": valid.copy(),
        "test": valid.copy(),
    }
    prediction_sets["validation"].loc[1, "log_U_mean"] = np.nan
    try:
        _require_shared_calibration_cohort(prediction_sets, "co_label_source")
    except ValueError as exc:
        assert "split=validation" in str(exc)
        assert "log_U_mean" in str(exc)
        assert "rows are not discarded per model" in str(exc)
    else:
        raise AssertionError("A non-finite required input was silently removed from the shared A--E cohort.")


def test_patient_huber_rejects_nonfinite_window_instead_of_complete_case_filtering() -> None:
    frame = pd.DataFrame(
        {
            "subject_id": [1, 1, 2, 2],
            "x": [0.1, np.nan, 0.3, 0.4],
            CO_REF_COL: [4.0, 4.1, 5.0, 5.1],
        }
    )
    try:
        fit_patient_huber(frame, ["x"], alpha=0.01, epsilon=1.35)
    except ValueError as exc:
        assert "non-finite required values" in str(exc)
    else:
        raise AssertionError("Patient Huber silently complete-case filtered a training window.")


def test_device_encoding_rejects_unseen_eval_levels() -> None:
    train = pd.DataFrame({"co_label_source": ["device_a", "device_b"]})
    evaluation = {"test": pd.DataFrame({"co_label_source": ["device_c"]})}
    try:
        _one_hot_device(train, evaluation, "co_label_source")
    except ValueError as exc:
        assert "absent from training" in str(exc)
    else:
        raise AssertionError("Expected unseen device level to be rejected.")
