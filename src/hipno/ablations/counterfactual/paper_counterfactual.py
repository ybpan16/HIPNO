#!/usr/bin/env python3
"""Run the fixed calibrated-CO counterfactual protocol and patient bootstrap."""

from __future__ import annotations

import argparse
from pathlib import Path

from hipno.evaluation.paper_eval_shared import (
    add_bootstrap_arguments,
    add_stage_argument,
    run_counterfactual,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--meta_csv", required=True)
    parser.add_argument("--calibrated_co_csv", required=True)
    parser.add_argument("--co_calibration_summary_json", required=True)
    parser.add_argument("--state", choices=("ema", "model"), default="ema")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument("--dt_units", choices=("seconds", "hz"), default="seconds")
    parser.add_argument("--grid_points", type=int, default=250)
    parser.add_argument("--chunk_duration", type=float, default=10.0)
    parser.add_argument("--nx", type=int, default=16)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--encoder_temporal_stride", type=int, default=1)
    parser.add_argument("--amp", type=int, choices=(0, 1), default=1)
    parser.add_argument("--arrow_use_threads", type=int, choices=(0, 1), default=0)
    parser.add_argument("--make_plots", type=int, choices=(0, 1), default=1)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--progress_every", type=int, default=25)
    add_stage_argument(parser)
    add_bootstrap_arguments(parser)
    return parser.parse_args()


def main() -> None:
    run_counterfactual(parse_args())


if __name__ == "__main__":
    main()
