#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from review_benchmark.generation import run_generation
from review_benchmark.model_configs import MODEL_CONFIGS, SCENARIOS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic product reviews for one model and one generation scenario.",
    )
    parser.add_argument("--model", required=True, choices=sorted(MODEL_CONFIGS), help="Generator model alias.")
    parser.add_argument(
        "--scenario",
        required=True,
        choices=list(SCENARIOS) + ["all"],
        help="Generation scenario.",
    )
    parser.add_argument("--input-csv", default="data/human_review_sampling_pool.csv", help="Local source-review CSV used to select generation source reviews.")
    parser.add_argument("--output-dir", default="outputs/generation", help="Directory for generated CSV files.")
    parser.add_argument("--num-samples", type=int, default=1000, help="Source reviews sampled per scenario.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--max-retries", type=int, default=50, help="Maximum top-up passes per scenario; incomplete sources are regenerated until the scenario is complete.")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=0.9, help="Nucleus sampling probability.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    outputs = run_generation(
        model_alias=args.model,
        scenario=args.scenario,
        input_csv=args.input_csv,
        output_root=args.output_dir,
        num_samples=args.num_samples,
        seed=args.seed,
        max_retries=args.max_retries,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    for label, path in outputs.items():
        print(f"{label}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
