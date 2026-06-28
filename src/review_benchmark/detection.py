from __future__ import annotations

import glob
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pandas as pd
from tqdm.auto import tqdm

from .metrics import build_metrics_export
from .model_configs import DETECTION_STRATEGIES, MODEL_CONFIGS, get_model_config
from .prompts import DETECTION_PROMPT_BUILDERS


def load_evaluation_data(
    *,
    detector_id: str,
    human_reviews_path: str | os.PathLike[str],
    generation_dir: str | os.PathLike[str],
    selected_source_path: str | os.PathLike[str] | None = None,
    n_human: int = 9000,
    random_seed: int = 42,
) -> pd.DataFrame:
    generation_dir = Path(generation_dir)
    if selected_source_path is None:
        selected_source_path = generation_dir / "qwen" / "selected_1000_source_reviews.csv"

    selected_df = pd.read_csv(selected_source_path)
    excluded_texts = set(selected_df["text"].dropna().astype(str))

    human_df = pd.read_csv(human_reviews_path)
    human_df["text_str"] = human_df["text"].astype(str)
    human_available = human_df[~human_df["text_str"].isin(excluded_texts)].drop(columns=["text_str"])

    n_human = min(len(human_available), n_human)
    human_sample = human_available.sample(n=n_human, random_state=random_seed).copy()
    human_sample["origin"] = "human"
    human_sample["source_model"] = "human"
    human_sample["scenario"] = "none"

    llm_dfs: List[pd.DataFrame] = []
    for generator_id in sorted(MODEL_CONFIGS):
        if generator_id == detector_id:
            continue

        model_dir = generation_dir / generator_id
        csv_files = sorted(glob.glob(str(model_dir / "synthetic_reviews_COMPLETE_*.csv")))
        if not csv_files:
            print(f"WARNING: No COMPLETE CSV found for {generator_id} in {model_dir}")
            continue

        df = pd.read_csv(csv_files[-1])
        df["origin"] = "ai"
        df["source_model"] = generator_id
        llm_dfs.append(df)
        print(f"Loaded {len(df)} synthetic reviews from {generator_id}: {Path(csv_files[-1]).name}")

    if not llm_dfs:
        print("ERROR: No LLM reviews loaded!")
        return human_sample

    all_llm = pd.concat(llm_dfs, ignore_index=True)
    combined_df = pd.concat([human_sample, all_llm], ignore_index=True)
    return combined_df.sample(frac=1, random_state=random_seed).reset_index(drop=True)


def load_causal_lm(alias: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = get_model_config(alias)
    dtype = getattr(torch, config.detection_torch_dtype)

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_id,
        trust_remote_code=config.detection_trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        config.model_id,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=config.detection_trust_remote_code,
    )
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


def query_model(
    *,
    alias: str,
    system_prompt: str,
    user_prompt: str,
    model: Any,
    tokenizer: Any,
    device: str,
    max_new_tokens: int,
) -> str:
    import torch

    text = build_chat_text(alias, tokenizer, system_prompt, user_prompt)
    model_inputs = tokenizer([text], return_tensors="pt").to(device)

    with torch.no_grad():
        generate_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
        }
        if get_model_config(alias).detection_uses_eos_pad_token_id:
            generate_kwargs["pad_token_id"] = tokenizer.eos_token_id

        generated_ids = model.generate(**model_inputs, **generate_kwargs)

    generated_ids = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()


def extract_prediction(response: str, strategy: str) -> str:
    response_lower = response.strip().lower()

    if strategy == "zero_shot":
        clean_resp = re.sub(r"[^\w\s]", "", response_lower)
        words = clean_resp.split()
        if "yes" in words:
            return "yes"
        if "no" in words:
            return "no"

    if strategy == "few_shot":
        if "verdict:" in response_lower:
            final_segment = response_lower.split("verdict:")[-1]
            if "ai-generated" in final_segment:
                return "yes"
            if "human-written" in final_segment:
                return "no"

    return "uncertain"


def evaluate_rows(
    *,
    eval_df: pd.DataFrame,
    detector_alias: str,
    strategies: Iterable[str],
    output_path: Path,
    max_new_tokens: int,
) -> pd.DataFrame:
    import torch

    model, tokenizer = load_causal_lm(detector_alias)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    existing_results: List[Dict[str, Any]] = []
    if output_path.exists():
        existing_results = pd.read_csv(output_path).to_dict("records")
        print(f"Resuming from {len(existing_results)} previously evaluated reviews")

    results = existing_results
    start_idx = len(existing_results)
    for index in tqdm(range(start_idx, len(eval_df)), desc="Evaluating"):
        row = eval_df.iloc[index]
        review_title = str(row.get("title_review", row.get("title", "")))
        review_text = str(row["text"])
        result_row = row.to_dict()

        for strategy in strategies:
            system_prompt, user_prompt = DETECTION_PROMPT_BUILDERS[strategy](review_title, review_text)
            try:
                response = query_model(
                    alias=detector_alias,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    max_new_tokens=max_new_tokens,
                )
                result_row[f"{strategy}_response"] = response
                result_row[f"{strategy}_prediction"] = extract_prediction(response, strategy)
            except Exception as exc:
                print(f"Error processing row {index} with {strategy}: {exc}")
                result_row[f"{strategy}_response"] = "ERROR"
                result_row[f"{strategy}_prediction"] = "error"

        results.append(result_row)
        if len(results) % 100 == 0:
            pd.DataFrame(results).to_csv(output_path, index=False)

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_path, index=False)
    return results_df


def run_detection(
    *,
    detector_alias: str,
    strategy: str,
    human_reviews_path: str | os.PathLike[str],
    generation_dir: str | os.PathLike[str],
    output_root: str | os.PathLike[str],
    selected_source_path: str | os.PathLike[str] | None = None,
    n_human: int = 9000,
    random_seed: int = 42,
    max_new_tokens: int = 300,
) -> Dict[str, str]:
    if strategy != "all" and strategy not in DETECTION_STRATEGIES:
        raise ValueError(f"strategy must be one of {', '.join(DETECTION_STRATEGIES)} or all")

    strategies = DETECTION_STRATEGIES if strategy == "all" else (strategy,)
    config = get_model_config(detector_alias)
    output_dir = Path(output_root) / detector_alias
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"{detector_alias}_evaluation_results_{timestamp}.csv"
    metrics_path = output_dir / f"{detector_alias}_results_{timestamp}.json"

    eval_df = load_evaluation_data(
        detector_id=detector_alias,
        human_reviews_path=human_reviews_path,
        generation_dir=generation_dir,
        selected_source_path=selected_source_path,
        n_human=n_human,
        random_seed=random_seed,
    )
    results_df = evaluate_rows(
        eval_df=eval_df,
        detector_alias=detector_alias,
        strategies=strategies,
        output_path=output_path,
        max_new_tokens=max_new_tokens,
    )
    metrics_export = build_metrics_export(
        results_df,
        detector_model=config.model_id,
        detector_id=detector_alias,
        strategies=strategies,
    )

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_export, f, indent=2, default=str)

    return {"results": str(output_path), "metrics": str(metrics_path)}
