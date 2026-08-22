"""Canonical local-model registry shared by QA and action launchers."""

from __future__ import annotations

from copy import deepcopy


MODEL_SPECS = {
    "qwen": {
        "model_path": "models/Qwen3-VL-8B-Instruct",
        "model_label": "qwen3_vl_8b_instruct",
        "qa_script": "qwen3_test.py",
    },
    "qwen-thinking": {
        "model_path": "models/Qwen3-VL-8B-Thinking",
        "model_label": "qwen3_vl_8b_thinking",
        "qa_script": "qwen3_vl_8b_thinking_test.py",
    },
    "qwen3.5-thinking": {
        "model_path": "models/Qwen3.5-9B",
        "model_label": "qwen3_5_9b_thinking",
        "qa_script": "qwen3_5.py",
    },
    "qwen3.5-nothink": {
        "model_path": "models/Qwen3.5-9B",
        "model_label": "qwen3_5_9b_nothink",
        "qa_script": "qwen3_5.py",
        "extra_args": ["--disable-thinking"],
    },
    "qwen3.5-2b-nothink": {
        "model_path": "models/Qwen3.5-2B",
        "model_label": "qwen3_5_2b_nothink",
        "qa_script": "qwen3_5.py",
        "extra_args": ["--disable-thinking"],
    },
    "qwen3.5-4b-nothink": {
        "model_path": "models/Qwen3.5-4B",
        "model_label": "qwen3_5_4b_nothink",
        "qa_script": "qwen3_5.py",
        "extra_args": ["--disable-thinking"],
    },
    "qwen3.5-27b-nothink": {
        "model_path": "models/Qwen3.5-27B",
        "model_label": "qwen3_5_27b_nothink",
        "qa_script": "qwen3_5.py",
        "extra_args": ["--disable-thinking"],
    },
    "kimi": {
        "model_path": "models/Kimi-VL-A3B-Instruct",
        "model_label": "kimi_vl_a3b_instruct_vllm",
        "qa_script": "Kimi-VL-A3B-Instruct_test.py",
    },
    "kimi-thinking": {
        "model_path": "models/Kimi-VL-A3B-Thinking-2506",
        "model_label": "kimi_vl_a3b_thinking_2506_vllm",
        "qa_script": "Kimi-VL-A3B-Thinking-2506_test.py",
    },
    "internvl": {
        "model_path": "models/InternVL3_5-8B-Instruct",
        "model_label": "internvl3_5_8b_instruct",
        "qa_script": "internvl3_5_test.py",
    },
    "internvl3.5-2b": {
        "model_path": "models/InternVL3_5-2B-Instruct",
        "model_label": "internvl3_5_2b_instruct",
        "qa_script": "internvl3_5_test.py",
    },
    "internvl3.5-14b": {
        "model_path": "models/InternVL3_5-14B-Instruct",
        "model_label": "internvl3_5_14b_instruct",
        "qa_script": "internvl3_5_test.py",
    },
    "gemma3": {
        "model_path": "models/Gemma3-12B",
        "model_label": "gemma3_12b_transformers",
        "qa_script": "basic_vlm_call.py",
    },
    "glm-thinking": {
        "model_path": "models/GLM-4.6V-Flash",
        "model_label": "glm46v_flash_thinking_transformers",
        "qa_script": "basic_vlm_call.py",
        "extra_args": ["--thinking", "enabled"],
    },
    "glm-nothink": {
        "model_path": "models/GLM-4.6V-Flash",
        "model_label": "glm46v_flash_nothink_transformers",
        "qa_script": "basic_vlm_call.py",
        "extra_args": ["--thinking", "disabled"],
    },
}


def local_models() -> dict[str, dict]:
    """Return independent copies of the canonical local-model configurations."""
    models = {}
    for name, specification in MODEL_SPECS.items():
        config = deepcopy(specification)
        config["script"] = config.pop("qa_script")
        config.setdefault("extra_args", [])
        models[name] = config
    return models
