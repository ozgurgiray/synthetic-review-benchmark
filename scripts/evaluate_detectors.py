#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from review_benchmark.detection import run_detection
from review_benchmark.model_configs import DETECTION_STRATEGIES, MODEL_CONFIGS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate one detector model on synthetic and human product reviews.",
    )
    parser.add_argument("--detector", required=True, choices=sorted(MODEL_CONFIGS), help="Detector model alias.")
    parser.add_argument("--strategy", required=True, choices=list(DETECTION_STRATEGIES) + ["all"], help="Prompting strategy.")
    parser.add_argument("--human-reviews", default="data/human_review_sampling_pool.csv", help="Local source-review CSV used to sample detector-side human reviews.")
    parser.add_argument("--generation-dir", default="outputs/generation", help="Directory containing generated review folders.")
    parser.add_argument("--output-dir", default="outputs/evaluations", help="Directory for detector outputs.")
    parser.add_argument(
        "--selected-source-path",
        default=None,
        help="Optional selected_1000_source_reviews.csv path. Defaults to generation-dir/qwen/selected_1000_source_reviews.csv, matching the notebooks.",
    )
    parser.add_argument("--n-human", type=int, default=9000, help="Number of human reviews to sample.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--max-new-tokens", type=int, default=300, help="Maximum detector response length.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    outputs = run_detection(
        detector_alias=args.detector,
        strategy=args.strategy,
        human_reviews_path=args.human_reviews,
        generation_dir=args.generation_dir,
        output_root=args.output_dir,
        selected_source_path=args.selected_source_path,
        n_human=args.n_human,
        random_seed=args.seed,
        max_new_tokens=args.max_new_tokens,
    )
    for label, path in outputs.items():
        print(f"{label}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
