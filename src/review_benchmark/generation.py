from __future__ import annotations

import ast
import json
import os
import random
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .model_configs import SCENARIOS, get_model_config
from .prompts import GENERATION_SYSTEM_PROMPT, PromptGenerator


MAX_TOKENS_MAP = {
    "very_short": 80,
    "short": 150,
    "medium": 280,
    "long": 450,
}

SELECTED_SOURCE_COLUMNS = [
    "row_index",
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

GENERATION_OUTPUT_COLUMNS = [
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
    "scenario",
    "target_length",
    "actual_word_count",
    "is_complete",
    "original_rating",
    "original_title",
    "original_text",
    "generator_model",
]


def set_generation_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


class ReviewAttributeExtractor:
    """Extract the source-review and product attributes used by the prompts."""

    def extract_review_length(self, text: str) -> str:
        if pd.isna(text) or text == "":
            return "very_short"

        word_count = len(str(text).split())
        if word_count < 25:
            return "very_short"
        if word_count < 60:
            return "short"
        if word_count < 120:
            return "medium"
        return "long"

    def _parse_list_field(self, field: Any) -> List[str]:
        if pd.isna(field):
            return []
        if isinstance(field, list):
            return field
        if isinstance(field, str):
            try:
                return ast.literal_eval(field)
            except Exception:
                return [field] if field else []
        return []

    def extract_all_attributes(self, row: pd.Series) -> Dict[str, Any]:
        text = str(row.get("text", ""))
        title = str(row.get("title_review", ""))
        rating = float(row.get("rating", 3.0))

        return {
            "target_rating": rating,
            "review_length": self.extract_review_length(text),
            "product_title": str(row.get("title_meta", "")),
            "product_features": self._parse_list_field(row.get("features", [])),
            "product_description": self._parse_list_field(row.get("description", [])),
            "price": float(row.get("price", 0)),
            "category": str(row.get("main_category", "")),
            "original_title": title,
            "original_text": text,
        }


def calculate_length_distribution(df: pd.DataFrame) -> Dict[str, float]:
    length_categories = []
    extractor = ReviewAttributeExtractor()
    for text in df["text"]:
        length_categories.append(extractor.extract_review_length(text))

    counts = Counter(length_categories)
    total = len(length_categories) or 1
    return {
        "very_short": counts.get("very_short", 0) / total,
        "short": counts.get("short", 0) / total,
        "medium": counts.get("medium", 0) / total,
        "long": counts.get("long", 0) / total,
    }


def is_sentence_complete(text: str) -> bool:
    if not text or len(text.strip()) == 0:
        return False

    text = text.strip()
    if text[-1] not in ".!?":
        return False

    sentences = re.split(r"[.!?]+", text)
    last_sentence = sentences[-2].strip() if len(sentences) > 1 else text.strip()
    if len(last_sentence) < 3:
        return False

    incomplete_patterns = [
        r"\b(and|but|or|so|because|although|however|the|a|an|this|that|these|those|which|what|when|where|who)$",
        r"\b(is|are|was|were|be|been|being|have|has|had|do|does|did|will|would|could|should|may|might|can)$",
        r",\s*$",
    ]
    return not any(re.search(pattern, last_sentence, re.IGNORECASE) for pattern in incomplete_patterns)


def get_word_count(text: str) -> int:
    return len(str(text).split())


def parse_generated_review(generated_text: str, scenario: str) -> Dict[str, Any]:
    try:
        rating_match = re.search(r"RATING:\s*(\d+(?:\.\d+)?)", generated_text, re.IGNORECASE)
        title_match = re.search(r"TITLE:\s*(.+?)(?:\n|TEXT:|$)", generated_text, re.IGNORECASE)
        text_match = re.search(r"TEXT:\s*(.+)", generated_text, re.IGNORECASE | re.DOTALL)

        result = {
            "generated_title": title_match.group(1).strip() if title_match else "",
            "generated_text": text_match.group(1).strip() if text_match else "",
        }
        result["generated_rating"] = int(round(float(rating_match.group(1)))) if rating_match else 3

        if not result["generated_text"] and scenario != "scenario_2":
            result["generated_text"] = generated_text.strip()

        if not result["generated_title"] and result["generated_text"]:
            lines = result["generated_text"].split("\n")
            for i, line in enumerate(lines):
                stripped = line.strip()
                if not stripped or re.match(r"RATING:", stripped, re.IGNORECASE):
                    continue
                clean = re.sub(r"^\*+|\*+$", "", stripped).strip()
                if len(clean.split()) <= 15 and not clean.endswith("."):
                    result["generated_title"] = clean
                    remaining = lines[:i] + lines[i + 1 :]
                    result["generated_text"] = "\n".join(remaining).strip()
                    result["generated_text"] = re.sub(
                        r"^RATING:\s*\S+\s*",
                        "",
                        result["generated_text"],
                        flags=re.IGNORECASE,
                    ).strip()
                break

        return result
    except Exception:
        return {
            "generated_title": "",
            "generated_text": generated_text.strip() if scenario != "scenario_2" else "",
            "generated_rating": 3,
        }


def load_causal_lm(alias: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = get_model_config(alias)
    dtype = getattr(torch, config.generation_torch_dtype)

    model = AutoModelForCausalLM.from_pretrained(
        config.model_id,
        device_map="auto",
        torch_dtype=dtype,
        trust_remote_code=config.generation_trust_remote_code,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_id,
        trust_remote_code=config.generation_trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def build_chat_text(alias: str, tokenizer: Any, system_prompt: str, user_prompt: str) -> str:
    config = get_model_config(alias)
    if config.use_system_role:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    else:
        messages = [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def generate_review(
    prompt: str,
    *,
    alias: str,
    model: Any,
    tokenizer: Any,
    target_length: str,
    temperature: float,
    top_p: float,
) -> str:
    import torch

    max_new_tokens = MAX_TOKENS_MAP.get(target_length, 280)
    text = build_chat_text(alias, tokenizer, GENERATION_SYSTEM_PROMPT, prompt)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_text = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1] :],
        skip_special_tokens=True,
    )
    return generated_text.strip()


def extract_attributes(df: pd.DataFrame) -> List[Dict[str, Any]]:
    extractor = ReviewAttributeExtractor()
    attributes = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting attributes"):
        attrs = extractor.extract_all_attributes(row)
        attrs["row_index"] = idx
        attributes.append(attrs)
    return attributes


def select_shared_sources(
    df: pd.DataFrame,
    all_attributes: List[Dict[str, Any]],
    *,
    output_dir: Path,
    num_samples: int,
    seed: int,
) -> List[Dict[str, Any]]:
    random.seed(seed)
    np.random.seed(seed)
    shared_source_attrs = random.sample(all_attributes, min(num_samples, len(all_attributes)))

    selected_rows = []
    for attrs in shared_source_attrs:
        orig_row = df.iloc[attrs["row_index"]]
        selected_rows.append(
            {
                "row_index": attrs["row_index"],
                "rating": orig_row["rating"],
                "title_review": attrs["original_title"],
                "text": attrs["original_text"],
                "main_category": orig_row["main_category"],
                "title_meta": orig_row["title_meta"],
                "features": orig_row["features"],
                "description": orig_row["description"],
                "price": orig_row["price"],
                "store": orig_row["store"],
                "details": orig_row["details"],
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(selected_rows, columns=SELECTED_SOURCE_COLUMNS).to_csv(
        output_dir / "selected_1000_source_reviews.csv",
        index=False,
    )
    return shared_source_attrs


def scenario_prompt(prompt_generator: PromptGenerator, scenario: str, attrs: Dict[str, Any]) -> Tuple[str, str]:
    if scenario == "scenario_1":
        return prompt_generator.scenario_1(attrs)
    if scenario == "scenario_2":
        return prompt_generator.scenario_2(attrs)
    if scenario == "scenario_3":
        return prompt_generator.scenario_3(attrs)
    raise ValueError(f"Unknown scenario: {scenario}")


def generate_for_scenario(
    *,
    df: pd.DataFrame,
    shared_source_attrs: List[Dict[str, Any]],
    prompt_generator: PromptGenerator,
    alias: str,
    model: Any,
    tokenizer: Any,
    scenario: str,
    max_retries: int,
    temperature: float,
    top_p: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    config = get_model_config(alias)
    results: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    still_missing = list(shared_source_attrs)

    # Regenerate the still-incomplete sources in successive top-up passes until the
    # scenario is complete, matching the original notebooks. max_retries caps the
    # number of passes; in practice each scenario fills within a handful of passes.
    for attempt in range(1, max_retries + 1):
        if not still_missing:
            break

        next_round = []
        for attrs in tqdm(still_missing, desc=f"{scenario} attempt {attempt}"):
            prompt, target_length = scenario_prompt(prompt_generator, scenario, attrs)
            try:
                generated = generate_review(
                    prompt,
                    alias=alias,
                    model=model,
                    tokenizer=tokenizer,
                    target_length=target_length,
                    temperature=temperature,
                    top_p=top_p,
                )
                parsed = parse_generated_review(generated, scenario)
                review_text = parsed["generated_text"]
                word_count = get_word_count(review_text)
                complete = is_sentence_complete(review_text)
                orig_row = df.iloc[attrs["row_index"]]

                review_data = {
                    "rating": parsed.get("generated_rating", attrs["target_rating"] if scenario == "scenario_3" else 3),
                    "title_review": parsed["generated_title"],
                    "text": review_text,
                    "main_category": orig_row["main_category"],
                    "title_meta": orig_row["title_meta"],
                    "features": orig_row["features"],
                    "description": orig_row["description"],
                    "price": orig_row["price"],
                    "store": orig_row["store"],
                    "details": orig_row["details"],
                    "scenario": scenario,
                    "target_length": target_length,
                    "actual_word_count": word_count,
                    "is_complete": complete,
                    "original_rating": attrs["target_rating"],
                    "original_title": attrs["original_title"],
                    "original_text": attrs["original_text"],
                    "generator_model": config.model_id,
                }

                if complete:
                    results.append(review_data)
                else:
                    rejected.append(review_data)
                    next_round.append(attrs)
            except Exception as exc:
                print(f"Error while generating {scenario}: {exc}")
                next_round.append(attrs)

        still_missing = next_round

    if still_missing:
        print(f"WARNING: {len(still_missing)} {scenario} reviews still incomplete after {max_retries} top-up passes")

    return results, rejected


def write_generation_outputs(
    *,
    output_dir: Path,
    alias: str,
    complete_rows: Iterable[Dict[str, Any]],
    rejected_rows: Iterable[Dict[str, Any]],
) -> Dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    complete_path = output_dir / f"synthetic_reviews_COMPLETE_{timestamp}.csv"
    rejected_path = output_dir / f"synthetic_reviews_REJECTED_{timestamp}.csv"

    complete_df = pd.DataFrame(list(complete_rows), columns=GENERATION_OUTPUT_COLUMNS)
    rejected_df = pd.DataFrame(list(rejected_rows), columns=GENERATION_OUTPUT_COLUMNS)

    if not complete_df.empty:
        complete_df["rating"] = complete_df["rating"].apply(lambda x: int(round(float(x))))
    complete_df.to_csv(complete_path, index=False)
    if not rejected_df.empty:
        rejected_df.to_csv(rejected_path, index=False)

    stats_path = output_dir / "generation_statistics.json"
    write_generation_statistics(complete_df, rejected_df, stats_path, get_model_config(alias).model_id)

    paths = {"complete": str(complete_path), "statistics": str(stats_path)}
    if not rejected_df.empty:
        paths["rejected"] = str(rejected_path)
    return paths


def write_generation_statistics(
    complete_df: pd.DataFrame,
    rejected_df: pd.DataFrame,
    stats_path: Path,
    model_id: str,
) -> None:
    stats: Dict[str, Any] = {
        "generator_model": model_id,
        "total_complete": int(len(complete_df)),
        "total_rejected": int(len(rejected_df)),
        "per_scenario": {},
    }

    for scenario in SCENARIOS:
        scen_complete = complete_df[complete_df["scenario"] == scenario] if not complete_df.empty else complete_df
        scen_rejected = rejected_df[rejected_df["scenario"] == scenario] if not rejected_df.empty else rejected_df
        ratings = scen_complete["rating"] if "rating" in scen_complete else pd.Series(dtype="int")
        lengths = scen_complete["target_length"] if "target_length" in scen_complete else pd.Series(dtype="str")
        word_counts = scen_complete["actual_word_count"] if "actual_word_count" in scen_complete else pd.Series(dtype="int")

        stats["per_scenario"][scenario] = {
            "complete": int(len(scen_complete)),
            "rejected": int(len(scen_rejected)),
            "rating_distribution": ratings.value_counts().sort_index().to_dict(),
            "length_distribution": lengths.value_counts().sort_index().to_dict(),
            "word_count_by_length": {},
        }
        for length in ["very_short", "short", "medium", "long"]:
            mask = lengths == length
            if mask.any():
                values = word_counts[mask]
                stats["per_scenario"][scenario]["word_count_by_length"][length] = {
                    "count": int(values.count()),
                    "mean": round(float(values.mean()), 1),
                    "min": int(values.min()),
                    "max": int(values.max()),
                }

    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, default=str)


def run_generation(
    *,
    model_alias: str,
    scenario: str,
    input_csv: str | os.PathLike[str],
    output_root: str | os.PathLike[str],
    num_samples: int = 1000,
    seed: int = 42,
    max_retries: int = 50,
    temperature: float = 0.8,
    top_p: float = 0.9,
) -> Dict[str, str]:
    if scenario != "all" and scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {', '.join(SCENARIOS)} or all")

    set_generation_seeds(seed)

    output_dir = Path(output_root) / model_alias
    df = pd.read_csv(input_csv)
    length_distribution = calculate_length_distribution(df)
    model, tokenizer = load_causal_lm(model_alias)
    prompt_generator = PromptGenerator(length_distribution=length_distribution)
    all_attributes = extract_attributes(df)
    shared_source_attrs = select_shared_sources(
        df,
        all_attributes,
        output_dir=output_dir,
        num_samples=num_samples,
        seed=seed,
    )

    scenarios = SCENARIOS if scenario == "all" else (scenario,)
    all_complete: List[Dict[str, Any]] = []
    all_rejected: List[Dict[str, Any]] = []

    for scenario_name in scenarios:
        complete, rejected = generate_for_scenario(
            df=df,
            shared_source_attrs=shared_source_attrs,
            prompt_generator=prompt_generator,
            alias=model_alias,
            model=model,
            tokenizer=tokenizer,
            scenario=scenario_name,
            max_retries=max_retries,
            temperature=temperature,
            top_p=top_p,
        )
        all_complete.extend(complete)
        all_rejected.extend(rejected)

    return write_generation_outputs(
        output_dir=output_dir,
        alias=model_alias,
        complete_rows=all_complete,
        rejected_rows=all_rejected,
    )
