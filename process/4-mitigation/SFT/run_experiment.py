#!/usr/bin/env python3
"""Generate an MS-SWIFT SFT config and optionally launch training."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any


SFT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = SFT_ROOT.parents[2]
DEFAULT_TRAIN = SFT_ROOT / "data/final/sft_train_hybrid_dualview_1523.jsonl"
DEFAULT_VALIDATION = SFT_ROOT / "data/final/sft_validation_hybrid_dualview_107.jsonl"

MODEL_PRESETS = {
    "internvl3_5_2b": PROJECT_ROOT / "models/InternVL3_5-2B-Instruct",
    "internvl3_5_8b": PROJECT_ROOT / "models/InternVL3_5-8B-Instruct",
    "internvl3_5_14b": PROJECT_ROOT / "models/InternVL3_5-14B-Instruct",
    "gemma3_12b": PROJECT_ROOT / "models/Gemma3-12B",
    "qwen3_5_9b": PROJECT_ROOT / "models/Qwen3.5-9B",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a reproducible MS-SWIFT config or run full-parameter SFT.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("stage", nargs="?", choices=("config", "train"))
    parser.add_argument("--experiment", help="Stable output directory name.")
    parser.add_argument(
        "--model",
        help="Model preset from --list-models, or a local checkpoint path.",
    )
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--val-dataset", type=Path, default=DEFAULT_VALIDATION)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "outputs/sft",
        help="Parent directory for model weights.",
    )
    parser.add_argument(
        "--work-root",
        type=Path,
        default=PROJECT_ROOT / "work/sft",
        help="Generated configs and training logs.",
    )

    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--effective-batch-size", type=int, default=32)
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--llm-lr", type=float, default=5e-6)
    parser.add_argument("--aligner-lr", type=float, default=5e-6)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--max-pixels", type=int, default=1_568_000)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--freeze-vit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--freeze-aligner", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--freeze-llm", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--deepspeed",
        default="zero2",
        help="MS-SWIFT preset such as zero2, or a DeepSpeed JSON path.",
    )
    parser.add_argument(
        "--eval-strategy",
        choices=("steps", "epoch", "no"),
        default="steps",
    )
    parser.add_argument("--eval-steps", type=int, default=5)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--save-total-limit", type=int, default=1)
    parser.add_argument("--save-only-model", action="store_true")
    parser.add_argument("--dataset-num-proc", type=int, default=8)
    parser.add_argument("--dataloader-workers", type=int, default=8)

    parser.add_argument("--swift", default="swift", help="MS-SWIFT executable.")
    parser.add_argument("--offline", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true", help="Print without launching training.")
    return parser.parse_args()


def sanitize_name(value: str) -> str:
    name = "".join(char.lower() if char.isalnum() else "_" for char in value.strip())
    while "__" in name:
        name = name.replace("__", "_")
    name = name.strip("_")
    if not name:
        raise ValueError("--experiment must contain at least one letter or digit")
    return name


def resolve_path(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def resolve_model(value: str) -> Path:
    return resolve_path(MODEL_PRESETS.get(value, Path(value)))


def resolve_deepspeed(value: str) -> str:
    if value in {"zero1", "zero2", "zero3"}:
        return value
    return str(resolve_path(Path(value)))


def yaml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.12g}"
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, str):
        return json.dumps(value)
    return str(value)


def gpu_ids(value: str) -> list[str]:
    ids = [item.strip() for item in value.split(",") if item.strip()]
    if not ids:
        raise ValueError("--gpus must contain at least one device ID")
    if len(set(ids)) != len(ids):
        raise ValueError("--gpus contains duplicate device IDs")
    return ids


def gradient_accumulation(args: argparse.Namespace, gpu_count: int) -> int:
    denominator = gpu_count * args.per_device_batch_size
    if denominator <= 0 or args.effective_batch_size % denominator:
        raise ValueError(
            "--effective-batch-size must be divisible by "
            "GPU count × --per-device-batch-size"
        )
    return args.effective_batch_size // denominator


def experiment_paths(args: argparse.Namespace) -> dict[str, Path]:
    name = sanitize_name(args.experiment)
    work_dir = resolve_path(args.work_root) / name
    return {
        "work": work_dir,
        "config": work_dir / "train.yaml",
        "log": work_dir / "train.log",
        "output": resolve_path(args.output_root) / name,
    }


def build_config(
    args: argparse.Namespace,
    model: Path,
    paths: dict[str, Path],
    gpu_count: int,
) -> Path:
    dataset = resolve_path(args.dataset)
    validation = resolve_path(args.val_dataset)
    evaluate = args.eval_strategy != "no"
    values: list[tuple[str, Any]] = [
        ("model", model),
        ("dataset", dataset),
    ]
    if evaluate:
        values.append(("val_dataset", validation))
    values += [
        ("output_dir", paths["output"]),
        ("tuner_type", "full"),
        ("freeze_llm", args.freeze_llm),
        ("freeze_vit", args.freeze_vit),
        ("freeze_aligner", args.freeze_aligner),
        ("torch_dtype", "bfloat16"),
        ("attn_impl", "flash_attn"),
        ("deepspeed", resolve_deepspeed(args.deepspeed)),
        ("max_pixels", args.max_pixels),
        ("max_length", args.max_length),
        ("truncation_strategy", "delete"),
        ("packing", False),
        ("lazy_tokenize", True),
        ("max_steps", args.max_steps),
        ("per_device_train_batch_size", args.per_device_batch_size),
        ("gradient_accumulation_steps", gradient_accumulation(args, gpu_count)),
        ("learning_rate", args.llm_lr),
        ("aligner_lr", args.aligner_lr),
        ("lr_scheduler_type", "cosine"),
        ("warmup_ratio", args.warmup_ratio),
        ("weight_decay", args.weight_decay),
        ("max_grad_norm", 1.0),
        ("gradient_checkpointing", True),
        ("vit_gradient_checkpointing", False),
        ("eval_strategy", args.eval_strategy),
        ("save_strategy", "steps"),
    ]
    if evaluate:
        values += [
            ("per_device_eval_batch_size", 1),
            ("eval_steps", args.eval_steps),
        ]
    values += [
        ("save_steps", args.save_steps),
        ("save_total_limit", args.save_total_limit),
        ("save_only_model", args.save_only_model),
        ("load_best_model_at_end", evaluate and not args.save_only_model),
    ]
    if evaluate:
        values += [
            ("metric_for_best_model", "eval_loss"),
            ("greater_is_better", False),
        ]
    values += [
        ("logging_steps", 5),
        ("report_to", "tensorboard"),
        ("dataset_num_proc", args.dataset_num_proc),
        ("dataloader_num_workers", args.dataloader_workers),
        ("dataloader_pin_memory", True),
        ("train_dataloader_shuffle", True),
        ("seed", args.seed),
        ("data_seed", args.seed),
        ("check_model", False),
    ]
    paths["config"].parent.mkdir(parents=True, exist_ok=True)
    paths["config"].write_text(
        "\n".join(f"{key}: {yaml_scalar(value)}" for key, value in values) + "\n",
        encoding="utf-8",
    )
    return paths["config"]


def require_training_inputs(
    model: Path,
    dataset: Path,
    validation: Path,
    evaluate: bool,
) -> None:
    required = [("model", model), ("dataset", dataset)]
    if evaluate:
        required.append(("validation dataset", validation))
    missing = [f"{label}: {path}" for label, path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing training input(s):\n  " + "\n  ".join(missing))


def render_command(command: list[str], env: dict[str, str]) -> str:
    prefix = " ".join(f"{key}={shlex.quote(value)}" for key, value in env.items())
    return f"{prefix} {shlex.join(command)}"


def train(
    args: argparse.Namespace,
    paths: dict[str, Path],
    model: Path,
    gpu_count: int,
) -> None:
    dataset = resolve_path(args.dataset)
    validation = resolve_path(args.val_dataset)
    if not args.dry_run:
        require_training_inputs(
            model,
            dataset,
            validation,
            args.eval_strategy != "no",
        )
    environment = {
        "CUDA_VISIBLE_DEVICES": args.gpus,
        "NPROC_PER_NODE": str(gpu_count),
    }
    if args.offline:
        environment.update(
            {
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
            }
        )
    command = [args.swift, "sft", str(paths["config"])]
    print(f"$ {render_command(command, environment)}", flush=True)
    if args.dry_run:
        return

    paths["log"].parent.mkdir(parents=True, exist_ok=True)
    runtime_environment = os.environ.copy()
    runtime_environment.update(environment)
    with paths["log"].open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=runtime_environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log.write(line)
        return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


def main() -> int:
    args = parse_args()
    if args.list_models:
        for name, path in MODEL_PRESETS.items():
            print(f"{name:18} {path.relative_to(PROJECT_ROOT)}")
        return 0
    if not args.stage:
        raise ValueError("stage is required: config or train")
    if not args.experiment:
        raise ValueError("--experiment is required")
    if not args.model:
        raise ValueError("--model is required")

    model = resolve_model(args.model)
    devices = gpu_ids(args.gpus)
    paths = experiment_paths(args)
    config = build_config(args, model, paths, len(devices))
    print(f"Config: {config}")
    print(f"Weights: {paths['output']}")
    if args.stage == "train":
        train(args, paths, model, len(devices))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)

