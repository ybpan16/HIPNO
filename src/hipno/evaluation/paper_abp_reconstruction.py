#!/usr/bin/env python3
"""Evaluate test-set ABP reconstruction and patient-cluster bootstrap uncertainty."""

from __future__ import annotations

import argparse

from hipno.evaluation.paper_eval_shared import add_v9_inference_arguments, run_abp_reconstruction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_v9_inference_arguments(parser, default_split="test")
    return parser.parse_args()


def main() -> None:
    run_abp_reconstruction(parse_args())


if __name__ == "__main__":
    main()
