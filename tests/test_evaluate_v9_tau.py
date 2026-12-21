from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hipno.evaluation import evaluate_v9_tau as evaluation
from hipno.data.dataset_vitaldb4 import MaterializedVitalDBWaveformDataset


def test_direct_physics_mode_selects_both_branches_once() -> None:
    assert evaluation._requested_abp_endpoints("direct_physics") == (
        "direct",
        "physics",
    )
    for endpoint in ("blend", "direct", "physics"):
        assert evaluation._requested_abp_endpoints(endpoint) == (endpoint,)


def test_batched_abp_metrics_match_the_original_per_window_definitions() -> None:
    generator = torch.Generator().manual_seed(17)
    pred = torch.randn((5, 19), generator=generator) * 7.0 + 90.0
    true = torch.randn((5, 19), generator=generator) * 8.0 + 85.0
    mask = torch.ones((5, 19), dtype=torch.bool)
    mask[0, -3:] = False
    mask[3, :4] = False

    observed = evaluation._batched_abp_metrics(
        pred,
        true,
        mask,
        batch_idx=0,
        endpoint="direct",
    ).numpy()
    for row in range(pred.shape[0]):
        pred_valid = pred[row][mask[row]].numpy()
        true_valid = true[row][mask[row]].numpy()
        expected = np.asarray(
            (
                np.mean(np.abs(pred_valid - true_valid)),
                np.sqrt(np.mean(np.square(pred_valid - true_valid))),
                np.mean(pred_valid - true_valid),
                np.corrcoef(pred_valid, true_valid)[0, 1],
                np.max(true_valid),
                np.min(true_valid),
                np.mean(true_valid),
                np.max(true_valid) - np.min(true_valid),
                np.max(pred_valid),
                np.min(pred_valid),
                np.mean(pred_valid),
                np.max(pred_valid) - np.min(pred_valid),
            )
        )
        np.testing.assert_allclose(observed[row], expected, rtol=2e-6, atol=2e-6)


def test_batched_abp_metrics_reject_undefined_correlation_without_filtering() -> None:
    pred = torch.ones((2, 12))
    true = torch.arange(24, dtype=torch.float32).reshape(2, 12)
    mask = torch.ones_like(pred, dtype=torch.bool)
    try:
        evaluation._batched_abp_metrics(
            pred,
            true,
            mask,
            batch_idx=3,
            endpoint="physics",
        )
    except RuntimeError as exc:
        assert "undefined window Pearson" in str(exc)
        assert "not silently discarded" in str(exc)
    else:
        raise AssertionError("Undefined branch correlations were silently removed.")


def test_paired_cohort_digest_is_order_invariant_but_duplicate_keys_fail() -> None:
    frame = pd.DataFrame(
        {
            "split": ["test", "test"],
            "subject_id": [8, 7],
            "record_id": ["record-2", "record-1"],
            "clean_window_order": [4, 3],
        }
    )
    keys = evaluation._cohort_key_frame(frame, endpoint="direct")
    shuffled = evaluation._cohort_key_frame(
        frame.iloc[::-1].reset_index(drop=True),
        endpoint="physics",
    )
    assert evaluation._cohort_sha256(keys) == evaluation._cohort_sha256(shuffled)

    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    try:
        evaluation._cohort_key_frame(duplicated, endpoint="physics")
    except ValueError as exc:
        assert "duplicate cohort keys" in str(exc)
    else:
        raise AssertionError("Duplicate paired-evaluation windows were accepted.")


def test_boolean_parser_does_not_treat_false_string_as_true() -> None:
    batch = {"valid": ["true", "false", 1, 0]}
    observed = evaluation._bool1d(
        batch,
        "valid",
        4,
        torch.device("cpu"),
        required=True,
    )
    assert observed.tolist() == [True, False, True, False]

    batch["valid"] = ["true", "not-a-boolean", 1, 0]
    try:
        evaluation._bool1d(
            batch,
            "valid",
            4,
            torch.device("cpu"),
            required=True,
        )
    except ValueError:
        return
    raise AssertionError("A noncanonical boolean value was interpreted heuristically.")


def test_tau_targets_cannot_disable_their_required_matched_events() -> None:
    try:
        MaterializedVitalDBWaveformDataset(
            metadata_csv="not-read-before-contract-validation.csv",
            input_signals=["II", "PLETH"],
            output_signals=["ABP"],
            emit_tau_targets=True,
            emit_matched_events=False,
        )
    except ValueError as exc:
        assert "require emit_matched_events=True" in str(exc)
    else:
        raise AssertionError("Tau targets were allowed without their matched-event inputs.")


def test_paired_main_writes_two_exactly_matched_branch_artifacts() -> None:
    class FakeDataset(torch.utils.data.IterableDataset):
        def __init__(self, **_: object) -> None:
            super().__init__()

        def __iter__(self):
            for index in range(3):
                target = torch.linspace(70.0 + index, 110.0 + 2.0 * index, 10)
                yield {
                    "input": torch.stack((target, target / 100.0), dim=1),
                    "output": target,
                    "output_mask": torch.ones(10, dtype=torch.bool),
                    "dt": torch.tensor(0.1),
                    "subject_id": 10 + index,
                    "record_id": f"record-{index}",
                    "hadm_id": 100 + index,
                    "clean_window_order": index,
                    "start": float(index * 10),
                    "end": float(index * 10 + 9.9),
                }

        @staticmethod
        def collate_fn(batch: list[dict[str, object]]) -> dict[str, object]:
            output: dict[str, object] = {}
            for key in batch[0]:
                values = [row[key] for row in batch]
                output[key] = (
                    torch.stack(values)
                    if torch.is_tensor(values[0])
                    else values
                )
            return output

    class FakeModel(torch.nn.Module):
        def forward(self, x, *, dt_seconds, nibp_features):
            del dt_seconds, nibp_features
            direct = x[..., 0]
            physics = direct + 1.0
            batch_size, points = direct.shape
            tau = direct.new_full((batch_size, 1), 1.2)
            fields = {
                "abp_direct": direct,
                "abp_physics": physics,
                "abp_blend_alpha": direct.new_tensor(0.5),
            }
            aux = {
                "U_L": direct.new_full((batch_size, points), 90.0),
                "U_mean": direct.new_full((batch_size, 1), 90.0),
                "Uscale": direct.new_full((batch_size, 1), 0.8),
                "wk": {
                    "tau": tau,
                    "C": torch.ones_like(tau),
                    "R1": direct.new_full((batch_size, 1), 0.1),
                    "rho1": direct.new_full((batch_size, 1), 0.1),
                    "R2": tau.clone(),
                    "Pv": direct.new_full((batch_size, 1), 5.0),
                },
            }
            return ((direct + physics) / 2.0).unsqueeze(-1), fields, aux

    with tempfile.TemporaryDirectory() as temporary_dir:
        root = Path(temporary_dir)
        checkpoint = root / "checkpoint.pt"
        metadata = root / "testing_meta.csv"
        output_dir = root / "paired"
        torch.save({}, checkpoint)
        metadata.write_text("placeholder\n", encoding="utf-8")
        args = argparse.Namespace(
            ckpt=str(checkpoint),
            meta_csv=str(metadata),
            split="test",
            state="ema",
            out_dir=str(output_dir),
            batch_size=3,
            num_workers=0,
            max_steps=0,
            device="cpu",
            dt_units="seconds",
            grid_points=10,
            chunk_duration=10.0,
            nx=16,
            hidden_dim=256,
            latent_dim=64,
            encoder_temporal_stride=1,
            abp_endpoint="direct_physics",
            nibp_mode="disabled",
            require_tau_targets=0,
            amp=0,
            arrow_use_threads=0,
        )

        original_parse_args = evaluation.parse_args
        original_dataset = evaluation.MaterializedVitalDBWaveformDataset
        original_make_model = evaluation._make_model
        original_load_state = evaluation._load_checkpoint_state
        original_validate = evaluation._validate_v9a_checkpoint
        try:
            evaluation.parse_args = lambda: args
            evaluation.MaterializedVitalDBWaveformDataset = FakeDataset
            evaluation._make_model = lambda _: FakeModel()
            evaluation._load_checkpoint_state = lambda *_, **__: {}
            evaluation._validate_v9a_checkpoint = lambda *_, **__: None
            evaluation.main()

            single_output_dir = root / "single"
            args.out_dir = str(single_output_dir)
            args.abp_endpoint = "blend"
            evaluation.main()
        finally:
            evaluation.parse_args = original_parse_args
            evaluation.MaterializedVitalDBWaveformDataset = original_dataset
            evaluation._make_model = original_make_model
            evaluation._load_checkpoint_state = original_load_state
            evaluation._validate_v9a_checkpoint = original_validate

        table = pd.read_csv(output_dir / "branch_metrics.csv")
        assert table["endpoint"].tolist() == ["direct", "physics"]
        np.testing.assert_allclose(table["waveform_mae_window_mean"], [0.0, 1.0])
        np.testing.assert_allclose(table["waveform_rmse_window_mean"], [0.0, 1.0])
        np.testing.assert_allclose(table["waveform_bias_window_mean"], [0.0, 1.0])
        np.testing.assert_allclose(table["waveform_pearson_r_window_mean"], [1.0, 1.0])

        paired = json.loads((output_dir / "paired_summary.json").read_text(encoding="utf-8"))
        assert paired["single_model_forward_per_batch"] is True
        assert paired["shared_ordered_cohort"] is True
        assert paired["n_windows"] == 3
        direct = pd.read_csv(output_dir / "direct/window_metrics.csv")
        physics = pd.read_csv(output_dir / "physics/window_metrics.csv")
        pd.testing.assert_frame_equal(
            direct.loc[:, evaluation.COHORT_KEY_COLUMNS],
            physics.loc[:, evaluation.COHORT_KEY_COLUMNS],
            check_exact=True,
        )
        single_summary = json.loads(
            (single_output_dir / "summary.json").read_text(encoding="utf-8")
        )
        assert single_summary["abp_endpoint"] == "blend"
        assert single_summary["paired_inference"] is False
        assert (single_output_dir / "window_metrics.csv").is_file()
