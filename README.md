# Scenario-Aware Synthetic Product Review Detection

Code, prompts, and dataset for benchmarking synthetic product
review generation and prompt-based detection with large language models.

Starting from authentic Amazon reviews, we generate synthetic product reviews
under three attacker scenarios with four open-source LLMs, and evaluate whether
instruction-tuned LLMs can tell synthetic reviews apart from human-written ones
in a cross-model setting.

## Dataset

`data/synthetic_reviews.csv` contains 12,000 generated reviews: four generator
models × three scenarios × 1,000 reviews per scenario.

| Column | Description |
|---|---|
| `generator` | generating model alias: `qwen`, `gemma`, `llama`, `mistral` |
| `scenario` | `scenario_1` title-only, `scenario_2` human-seeded, `scenario_3` metadata-grounded |
| `rating` | generated review rating (1-5) |
| `title_review` | generated review title |
| `text` | generated review body |
| `main_category`, `title_meta`, `features`, `description`, `price`, `store`, `details` | product metadata (used in `scenario_3`) |

## Layout

```text
data/synthetic_reviews.csv      the dataset
prompts/                        generation and detection prompts
src/review_benchmark/           benchmark implementation
scripts/                        generation, detection, corpus build
notebooks/                      Colab runners
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Some models (e.g. Llama) are gated and need `huggingface-cli login`.

## Reproduce

Generation and detection sample human reviews from a local Amazon Reviews 2023
file (`data/human_review_sampling_pool.csv`, not included). You can build it from
the 23 merged category CSVs with `scripts/build_human_corpus.py`, then:

```bash
# generate 1,000 reviews per scenario for one model
python scripts/generate_reviews.py --model qwen --scenario all \
  --input-csv data/human_review_sampling_pool.csv

# evaluate one detector under one strategy (zero_shot or few_shot)
python scripts/evaluate_detectors.py --detector gemma --strategy few_shot \
  --human-reviews data/human_review_sampling_pool.csv
```

Each detector is evaluated against synthetic reviews from the other three models.
The prompt templates are in `prompts/generation_scenarios.md` and
`prompts/detection_prompts.md`.

## Citation

If you use this dataset or code, please cite this repository:

```bibtex
@misc{synthetic_review_benchmark,
  title        = {Synthetic Review Benchmark},
  author       = {Giray, {\"O}zg{\"u}r and Lif, Baran and Osmano{\u{g}}lu, Murat},
  year         = {2026},
  howpublished = {\url{https://github.com/ozgurgiray/synthetic-review-benchmark}}
}
```

## License

Code is released under the MIT license (see `LICENSE`). The synthetic reviews are
generated from Amazon Reviews 2023 and include Amazon product metadata.
