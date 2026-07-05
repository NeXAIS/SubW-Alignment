#!/usr/bin/env python3
"""Run the Weibull GRPO alpha sweep through the main training script.

Examples:
  python run_weibull_alpha.py
  python run_weibull_alpha.py --alphas 2,4,6 --max_steps 500
  python run_weibull_alpha.py --gpu 3 --alphas 8,10
"""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MAIN_SCRIPT = ROOT / "grpo_train_weibull_reward.py"
DEFAULT_OUTPUT_DIR = ROOT / "runs_e1_weibull" / "grpo_b"


def parse_wrapper_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Wrapper for grpo_train_weibull_reward.py with a configurable alpha sweep.",
        add_help=True,
    )
    parser.add_argument(
        "--alphas",
        type=str,
        default="2,4,6,8,10",
        help="Comma-separated Renyi alpha values passed to the main script.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output root passed to the main script.",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default=None,
        help="Optional physical GPU id for CUDA_VISIBLE_DEVICES. If omitted, the main script default is used.",
    )
    return parser.parse_known_args()


def main() -> None:
    args, passthrough_args = parse_wrapper_args()

    if not MAIN_SCRIPT.is_file():
        raise SystemExit(f"Main script not found: {MAIN_SCRIPT}")

    if args.gpu is not None and args.gpu.strip():
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu.strip()

    sys.argv = [
        str(MAIN_SCRIPT),
        "--alphas",
        args.alphas,
        "--output_dir",
        args.output_dir,
    ] + passthrough_args

    runpy.run_path(str(MAIN_SCRIPT), run_name="__main__")


if __name__ == "__main__":
    main()
