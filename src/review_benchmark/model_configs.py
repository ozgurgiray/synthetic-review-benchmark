from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ModelConfig:
    alias: str
    model_id: str
    generation_torch_dtype: str = "float16"
    detection_torch_dtype: str = "float16"
    use_system_role: bool = True
    generation_trust_remote_code: bool = False
    detection_trust_remote_code: bool = True
    detection_uses_eos_pad_token_id: bool = False


MODEL_CONFIGS: Dict[str, ModelConfig] = {
    "qwen": ModelConfig(
        alias="qwen",
        model_id="Qwen/Qwen2.5-7B-Instruct",
        generation_torch_dtype="float16",
        detection_torch_dtype="float16",
        use_system_role=True,
        generation_trust_remote_code=False,
        detection_trust_remote_code=True,
        detection_uses_eos_pad_token_id=False,
    ),
    "gemma": ModelConfig(
        alias="gemma",
        model_id="google/gemma-2-9b-it",
        generation_torch_dtype="float16",
        detection_torch_dtype="float16",
        use_system_role=False,
        generation_trust_remote_code=False,
        detection_trust_remote_code=True,
        detection_uses_eos_pad_token_id=False,
    ),
    "llama": ModelConfig(
        alias="llama",
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        generation_torch_dtype="bfloat16",
        detection_torch_dtype="float16",
        use_system_role=True,
        generation_trust_remote_code=False,
        detection_trust_remote_code=True,
        detection_uses_eos_pad_token_id=True,
    ),
    "mistral": ModelConfig(
        alias="mistral",
        model_id="mistralai/Mistral-7B-Instruct-v0.3",
        generation_torch_dtype="bfloat16",
        detection_torch_dtype="float16",
        use_system_role=True,
        generation_trust_remote_code=True,
        detection_trust_remote_code=True,
        detection_uses_eos_pad_token_id=True,
    ),
}


SCENARIOS = ("scenario_1", "scenario_2", "scenario_3")
DETECTION_STRATEGIES = ("zero_shot", "few_shot")


def get_model_config(alias: str) -> ModelConfig:
    try:
        return MODEL_CONFIGS[alias]
    except KeyError as exc:
        valid = ", ".join(sorted(MODEL_CONFIGS))
        raise ValueError(f"Unknown model alias '{alias}'. Valid aliases: {valid}") from exc
