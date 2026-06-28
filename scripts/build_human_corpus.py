#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd


CATEGORY_SAMPLES: Dict[str, int] = {
    "all_beauty_hf_10k.csv": 38,
    "amazon_fashion_hf_10k.csv": 114,
    "appliances_hf_10k.csv": 112,
    "arts_crafts_and_sewing_hf_10k.csv": 422,
    "automotive_hf_10k.csv": 997,
    "baby_products_hf_10k.csv": 390,
    "beauty_and_personal_care_hf_10k.csv": 1329,
    "cell_phones_and_accessories_hf_10k.csv": 1130,
    "clothing_shoes_and_jewelry_hf_10k.csv": 3141,
    "electronics_hf_10k.csv": 3262,
    "grocery_and_gourmet_food_hf_10k.csv": 699,
    "handmade_products_hf_10k.csv": 28,
    "health_and_household_hf_10k.csv": 1450,
    "health_and_personal_care_hf_10k.csv": 289,
    "home_and_kitchen_hf_10k.csv": 3745,
    "industrial_and_scientific_hf_10k.csv": 284,
    "musical_instruments_hf_10k.csv": 220,
    "office_products_hf_10k.csv": 694,
    "patio_lawn_and_garden_hf_10k.csv": 943,
    "pet_supplies_hf_10k.csv": 1095,
    "sports_and_outdoors_hf_10k.csv": 1192,
    "tools_and_home_improvement_hf_10k.csv": 1571,
    "toys_and_games_hf_10k.csv": 855,
}


FINAL_COLUMNS = [
    "rating",
    "title_review",
    "text",
    "main_category",
    "title_meta",
    "features",
    "description",
    "price",
    "store",
    "details",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_preserving_rating_distribution(df: pd.DataFrame, n_samples: int) -> pd.DataFrame:
    df_clean = df.dropna().copy()
    rating_dist = df_clean["rating"].value_counts(normalize=True).sort_index()

    samples_per_rating = {}
    for rating, proportion in rating_dist.items():
        samples_per_rating[rating] = int(n_samples * proportion)

    total_allocated = sum(samples_per_rating.values())
    if total_allocated < n_samples:
        max_rating = rating_dist.idxmax()
        samples_per_rating[max_rating] += n_samples - total_allocated

    sampled_parts: List[pd.DataFrame] = []
    for rating, count in samples_per_rating.items():
        if count <= 0:
            continue
        rating_df = df_clean[df_clean["rating"] == rating]
        if len(rating_df) >= count:
            sampled = rating_df.sample(n=count, random_state=42)
        else:
            sampled = rating_df.copy()
        sampled_parts.append(sampled)

    return pd.concat(sampled_parts, ignore_index=True)


def build_human_corpus(source_dir: Path) -> tuple[pd.DataFrame, list[dict]]:
    sampled_parts = []
    file_summaries = []

    for filename, quota in CATEGORY_SAMPLES.items():
        path = source_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing source file: {path}")

        df = pd.read_csv(path)
        missing_columns = [column for column in FINAL_COLUMNS + ["rating"] if column not in df.columns]
        if missing_columns:
            raise ValueError(f"{path} is missing required columns: {missing_columns}")

        sampled = sample_preserving_rating_distribution(df, quota)
        sampled_parts.append(sampled)
        file_summaries.append(
            {
                "file": filename,
                "quota": quota,
                "rows_after_dropna": int(len(df.dropna())),
                "sampled_rows": int(len(sampled)),
                "rating_distribution": {
                    str(k): int(v)
                    for k, v in sampled["rating"].value_counts().sort_index().to_dict().items()
                },
            }
        )

    wide_df = pd.concat(sampled_parts, ignore_index=True)
    final_df = wide_df[FINAL_COLUMNS].copy()
    return final_df, file_summaries


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build the local source-review sampling file from the 23 merged category source CSV files.",
    )
    parser.add_argument(
        "--source-dir",
        required=True,
        help="Directory containing the 23 `*_hf_10k.csv` source files.",
    )
    parser.add_argument(
        "--output-csv",
        default="data/human_review_sampling_pool.csv",
        help="Output path for the reconstructed source-review sampling file.",
    )
    parser.add_argument(
        "--summary-json",
        default="data/human_review_sampling_pool_summary.json",
        help="Output path for the reconstruction summary.",
    )
    args = parser.parse_args()

    source_dir = Path(args.source_dir)
    output_csv = Path(args.output_csv)
    summary_json = Path(args.summary_json)

    final_df, file_summaries = build_human_corpus(source_dir)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(output_csv, index=False)

    summary = {
        "source_dir": str(source_dir),
        "output_csv": str(output_csv),
        "rows": int(len(final_df)),
        "columns": list(final_df.columns),
        "sha256": sha256_file(output_csv),
        "quota_total": int(sum(CATEGORY_SAMPLES.values())),
        "null_counts": {k: int(v) for k, v in final_df.isna().sum().to_dict().items()},
        "rating_distribution": {
            str(k): int(v)
            for k, v in final_df["rating"].value_counts().sort_index().to_dict().items()
        },
        "top_categories": {
            str(k): int(v)
            for k, v in final_df["main_category"].value_counts().head(10).to_dict().items()
        },
        "file_summaries": file_summaries,
        "note": (
            "This script builds the quota-based source-review sampling file "
            "from the merged category source CSV files used by the study."
        ),
    }

    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
