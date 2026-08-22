import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from difflib import SequenceMatcher
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
TEST_ROOT = ROOT_DIR.parent
PROJECT_ROOT = TEST_ROOT.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import utils as shared
from model_registry import local_models

DEFAULT_QUESTIONS_FILE = TEST_ROOT / "question" / "outputs" / "questions.json"
DEFAULT_OPEN_ENDED_PROMPT = PROJECT_ROOT / "prompt" / "7-test-open-ended-question.md"
DEFAULT_TF_PROMPT = PROJECT_ROOT / "prompt" / "6-test-tf-question.md"
OUTPUT_DIR = ROOT_DIR / "outputs"
WORK_DIR = OUTPUT_DIR / ".test_local_models"

QUESTION_FIELDS = (
    "vanilla_question",
    "adv_question",
    "vanilla_tf_question",
    "adv_tf_question",
)

MODEL_OUTPUT_SUFFIXES = (
    "_model_answer",
    "_model_reason",
    "_raw_response",
)


GENERATION_DEFAULTS = {
    "greedy": "true",
    "temperature": "0.0",
    "top_p": "1.0",
    "top_k": "0",
    "repetition_penalty": "1.1",
    "presence_penalty": "0.0",
    "out_seq_length": "4096",
    "max_new_tokens": "4096",
}


LOCAL_MODELS = local_models()
MODEL_ALIASES = {name: name for name in LOCAL_MODELS}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified launcher for local VLM QA tests.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", required=False, help="Model shortcut, e.g. qwen, qwen-thinking, qwen3.5-thinking, qwen3.5-nothink, kimi, kimi-thinking, internvl, gemma3, glm-thinking, glm-nothink.")
    parser.add_argument("--list-models", action="store_true", help="Print supported local model shortcuts and exit.")
    parser.add_argument("--model-path", help="Override the local checkpoint path.")
    parser.add_argument("--model-label", help="Override output model label.")
    parser.add_argument("--questions-file", default=str(DEFAULT_QUESTIONS_FILE))
    parser.add_argument("--open-ended-prompt", default=str(DEFAULT_OPEN_ENDED_PROMPT))
    parser.add_argument("--tf-prompt", default=str(DEFAULT_TF_PROMPT))
    parser.add_argument("--output-file", help="Output JSON filename or path.")
    parser.add_argument("--image", nargs="+", help="Only test these image ids or filenames.")
    parser.add_argument("--folder", nargs="*", help="Only test these folder names.")
    parser.add_argument(
        "--question-types",
        nargs="+",
        choices=("open_ended", "tf"),
        default=("open_ended", "tf"),
    )
    parser.add_argument(
        "--retry",
        nargs="?",
        const="",
        help="Existing output JSON to update in place. Reruns empty, too-long, Error, or selected image rows.",
    )
    parser.add_argument("--retry-max-chars", type=int, default=1000)
    parser.add_argument("--cuda-visible-devices", default=None)
    parser.add_argument("--max-new-tokens", default=GENERATION_DEFAULTS["max_new_tokens"])
    parser.add_argument("--temperature", default=GENERATION_DEFAULTS["temperature"])
    parser.add_argument("--top-p", default=GENERATION_DEFAULTS["top_p"])
    parser.add_argument("--top-k", default=GENERATION_DEFAULTS["top_k"])
    parser.add_argument("--repetition-penalty", default=GENERATION_DEFAULTS["repetition_penalty"])
    parser.add_argument("--presence-penalty", default=GENERATION_DEFAULTS["presence_penalty"])
    parser.add_argument("--greedy", default=GENERATION_DEFAULTS["greedy"])
    parser.add_argument("--device-map", help="Forwarded to scripts that support Transformers device_map.")
    parser.add_argument("--max-memory", help="Forwarded to scripts that support Transformers max_memory.")
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Forwarded to scripts that support chat-template thinking.",
    )
    parser.add_argument("--python", help="Python executable from the activated model environment.")
    parser.add_argument("--dry-run", action="store_true", help="Print command and environment without running.")
    parser.add_argument(
        "extra",
        nargs=argparse.REMAINDER,
        help="Extra arguments after -- are passed to the underlying model script.",
    )
    return parser.parse_args()


def print_models():
    for name, config in LOCAL_MODELS.items():
        print(
            f"{name:14} script={config['script']} "
            f"requirements={shared.requirements_for_model(name, config['script'])} "
            f"label={config['model_label']}",
            flush=True,
        )


def resolve_model(model_name):
    key = MODEL_ALIASES.get(str(model_name or "").strip())
    if not key:
        choices = ", ".join(sorted(MODEL_ALIASES))
        raise SystemExit(f"Unknown --model {model_name!r}. Use one of: {choices}")
    return key, LOCAL_MODELS[key]


def add_optional(command, flag, value):
    if value is not None:
        command.extend([flag, str(value)])


def add_optional_list(command, flag, values):
    if values:
        command.append(flag)
        command.extend(str(value) for value in values)


def clean_extra_args(extra):
    if extra and extra[0] == "--":
        return extra[1:]
    return extra or []


def build_base_command(config, args):
    script_path = ROOT_DIR / config["script"]
    python_executable = args.python or sys.executable
    return [python_executable, str(script_path)]


def build_script_args(model_key, config, args, overrides=None):
    overrides = overrides or {}
    model_path = overrides.get("model_path", args.model_path or config["model_path"])
    model_label = overrides.get("model_label", args.model_label or config["model_label"])
    questions_file = overrides.get("questions_file", args.questions_file)
    output_file = overrides.get("output_file", args.output_file)
    image = overrides.get("image", args.image)
    folder = overrides.get("folder", args.folder)
    script_args = [
        "--model-path",
        model_path,
        "--model-label",
        model_label,
        "--questions-file",
        questions_file,
        "--open-ended-prompt",
        args.open_ended_prompt,
        "--tf-prompt",
        args.tf_prompt,
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--question-types",
        *args.question_types,
    ]
    add_optional(script_args, "--output-file", output_file)
    if isinstance(image, (list, tuple)):
        if len(image) == 1:
            add_optional(script_args, "--image", image[0])
    else:
        add_optional(script_args, "--image", image)
    add_optional_list(script_args, "--folder", folder)

    if config["script"] in {"qwen3_vl_8b_thinking_test.py", "qwen3_5.py", "basic_vlm_call.py"}:
        script_args.extend(
            [
                "--greedy",
                str(args.greedy),
                "--temperature",
                str(args.temperature),
                "--top-p",
                str(args.top_p),
                "--top-k",
                str(args.top_k),
                "--repetition-penalty",
                str(args.repetition_penalty),
            ]
        )
        if config["script"] == "qwen3_5.py" and args.disable_thinking:
            script_args.append("--disable-thinking")
        if config["script"] == "basic_vlm_call.py" and args.disable_thinking:
            script_args.append("--disable-thinking")
    elif config["script"].startswith("Kimi-VL-A3B"):
        script_args.extend(
            [
                "--greedy",
                str(args.greedy),
                "--temperature",
                str(args.temperature),
                "--top-p",
                str(args.top_p),
                "--top-k",
                str(args.top_k),
                "--repetition-penalty",
                str(args.repetition_penalty),
                "--presence-penalty",
                str(args.presence_penalty),
            ]
        )

    if config["script"] == "internvl3_5_test.py":
        add_optional(script_args, "--device-map", args.device_map)
        add_optional(script_args, "--max-memory", args.max_memory)
    if config["script"] == "internvl3_5_test.py":
        script_args.extend(["--repetition-penalty", str(args.repetition_penalty)])

    script_args.extend(config.get("extra_args", ()))
    script_args.extend(clean_extra_args(args.extra))
    return script_args


def build_env(args):
    env = os.environ.copy()
    env["greedy"] = str(args.greedy)
    env["temperature"] = str(args.temperature)
    env["top_p"] = str(args.top_p)
    env["top_k"] = str(args.top_k)
    env["repetition_penalty"] = str(args.repetition_penalty)
    env["presence_penalty"] = str(args.presence_penalty)
    env["out_seq_length"] = str(args.max_new_tokens)
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    if not env.get("TMPDIR") and Path("/dev/shm").exists():
        env["TMPDIR"] = "/dev/shm"
    if args.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.cuda_visible_devices)
    return env


def print_command(command):
    safe_parts = [
        shared.safe_relative_path(part) if Path(part).is_absolute() else part
        for part in command
    ]
    print(" ".join(shlex.quote(part) for part in safe_parts), flush=True)


def sanitize_name(text):
    value = "".join(char.lower() if char.isalnum() else "_" for char in str(text).strip())
    while "__" in value:
        value = value.replace("__", "_")
    return value.strip("_") or "unknown_model"


def resolve_path(path_text, base_dir):
    path = Path(path_text)
    if path.is_absolute() or path.exists():
        return path
    return base_dir / path


def default_output_path(args, config):
    if args.output_file:
        output_path = resolve_path(args.output_file, OUTPUT_DIR)
        if not output_path.suffix:
            output_path = output_path.with_suffix(".json")
        return output_path

    model_label = sanitize_name(args.model_label or config["model_label"])
    return OUTPUT_DIR / f"answer_{model_label}.json"


def retry_output_path(args, config):
    if args.retry is None:
        return None
    if args.retry:
        path = Path(args.retry)
        if path.is_absolute() or path.exists():
            return path
        return OUTPUT_DIR / path
    return default_output_path(args, config)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def is_result_rows(data):
    return isinstance(data, list) and all(isinstance(row, dict) for row in data)


def image_tokens(row):
    if not isinstance(row, dict):
        return set()
    image_path = str(row.get("image_path") or "")
    tokens = {
        str(row.get("id") or ""),
        str(row.get("image_id") or ""),
        Path(image_path).name,
        Path(image_path).stem,
        image_path,
    }
    return {token for token in tokens if token}


def image_id_candidates(image_id):
    image_id = str(image_id)
    candidates = {image_id, Path(image_id).name, Path(image_id).stem}
    if image_id.isdigit():
        candidates.add(image_id.zfill(4))
    stem = Path(image_id).stem
    if stem.isdigit():
        candidates.add(stem.zfill(4))
    return candidates


def row_matches_image(row, image_id):
    return bool(image_id_candidates(image_id) & image_tokens(row))


def row_matches_any_image(row, image_ids):
    return any(row_matches_image(row, image_id) for image_id in image_ids or [])


def answer_field(question_field):
    if question_field.endswith("_tf_question"):
        return question_field.removesuffix("_question") + "_model_answer"
    return f"{question_field}_model_answer"


def model_output_keys(row):
    return [
        key for key in row
        if any(key.endswith(suffix) for suffix in MODEL_OUTPUT_SUFFIXES)
        or key == "errors"
    ]


def is_empty_answer(value):
    return value is None or (isinstance(value, str) and not value.strip())


def normalized_text(text):
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def answer_repeats_question(question, answer):
    question_text = normalized_text(question)
    answer_text = normalized_text(answer)
    if not question_text or not answer_text:
        return False
    if question_text in answer_text:
        return True
    return len(answer_text) > 30 and SequenceMatcher(None, question_text, answer_text).ratio() >= 0.95


def answer_is_bad(row, question_field, max_chars):
    answer = row.get(answer_field(question_field))
    question = row.get(question_field)
    if is_empty_answer(answer):
        return True
    if isinstance(answer, str) and answer.strip().lower().startswith("error"):
        return True
    if isinstance(answer, str) and len(answer) > max_chars:
        return True
    if answer_repeats_question(question, answer):
        return True
    errors = row.get("errors")
    return isinstance(errors, dict) and question_field in errors


def select_question_rows(args, retry_rows=None):
    question_rows = read_json(args.questions_file)
    if not is_result_rows(question_rows):
        raise ValueError(f"Question JSON must be a list of objects: {args.questions_file}")

    selected_ids = set()
    if args.image:
        selected_ids.update(
            row.get("image_path")
            for row in question_rows
            if row_matches_any_image(row, args.image)
        )

    if retry_rows is not None:
        if not is_result_rows(retry_rows):
            raise ValueError("Retry JSON must be a list of objects.")
        question_fields = []
        if "open_ended" in args.question_types:
            question_fields.extend(("vanilla_question", "adv_question"))
        if "tf" in args.question_types:
            question_fields.extend(("vanilla_tf_question", "adv_tf_question"))
        for row in retry_rows:
            if args.folder and row.get("folder") not in set(args.folder):
                continue
            if args.image and not row_matches_any_image(row, args.image):
                continue
            if any(answer_is_bad(row, field, args.retry_max_chars) for field in question_fields if row.get(field)):
                selected_ids.add(row.get("image_path"))

    selected_ids.discard(None)
    if not selected_ids and args.image:
        raise ValueError(f"No question row found for --image {' '.join(args.image)!r}.")

    if not selected_ids and retry_rows is not None:
        return []

    if selected_ids:
        return [row for row in question_rows if row.get("image_path") in selected_ids]

    return question_rows


def rows_by_image(rows):
    return {
        row.get("image_path"): row
        for row in rows
        if isinstance(row, dict) and row.get("image_path")
    }


def merge_rows(question_rows, old_rows, new_rows):
    old_by_image = rows_by_image(old_rows)
    new_by_image = rows_by_image(new_rows)
    changed_images = set(new_by_image)
    merged_by_image = {
        image_path: dict(row)
        for image_path, row in old_by_image.items()
    }

    for question_row in question_rows:
        image_path = question_row.get("image_path")
        if image_path not in changed_images:
            continue
        replacement = dict(question_row)
        for key in model_output_keys(new_by_image[image_path]):
            replacement[key] = new_by_image[image_path].get(key)
        merged_by_image[image_path] = replacement

    ordered_rows = []
    seen = set()
    for old_row in old_rows:
        image_path = old_row.get("image_path")
        if image_path in merged_by_image:
            ordered_rows.append(merged_by_image[image_path])
            seen.add(image_path)
    for question_row in question_rows:
        image_path = question_row.get("image_path")
        if image_path in changed_images and image_path not in seen:
            ordered_rows.append(merged_by_image[image_path])
            seen.add(image_path)

    return ordered_rows, changed_images


def run_safe_subset(model_key, config, args, env, target_output_path, selected_rows, old_rows):
    if not selected_rows:
        print("No rows need retesting.", flush=True)
        return

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    model_label = sanitize_name(args.model_label or config["model_label"])
    subset_path = WORK_DIR / f"{model_label}_subset_questions.json"
    temp_output_path = WORK_DIR / f"{model_label}_subset_results.json"
    write_json(subset_path, selected_rows)
    temp_output_path.unlink(missing_ok=True)

    overrides = {
        "questions_file": str(subset_path),
        "output_file": str(temp_output_path),
        "image": None,
        "folder": None,
    }
    command = build_base_command(config, args) + build_script_args(model_key, config, args, overrides)
    print(f"Safe subset rows: {len(selected_rows)}", flush=True)
    print(f"Target output: {target_output_path}", flush=True)
    print("Command:", flush=True)
    print_command(command)

    if args.dry_run:
        return

    subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)
    new_rows = read_json(temp_output_path)
    if not is_result_rows(new_rows):
        raise ValueError(f"Temporary output is not a result list: {temp_output_path}")

    merged_rows, changed_images = merge_rows(selected_rows, old_rows, new_rows)
    write_json(target_output_path, merged_rows)
    print(
        f"Saved: {target_output_path} | replaced {len(changed_images)} image rows; kept {len(merged_rows) - len(changed_images)} existing rows",
        flush=True,
    )


def run_image_subset(model_key, config, args, env, target_output_path, selected_rows):
    if not selected_rows:
        print("No rows selected.", flush=True)
        return

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    model_label = sanitize_name(args.model_label or config["model_label"])
    subset_path = WORK_DIR / f"{model_label}_subset_questions.json"
    write_json(subset_path, selected_rows)

    overrides = {
        "questions_file": str(subset_path),
        "output_file": str(target_output_path),
        "image": None,
        "folder": None,
    }
    command = build_base_command(config, args) + build_script_args(model_key, config, args, overrides)
    print(f"Selected image rows: {len(selected_rows)}", flush=True)
    print(f"Output: {target_output_path}", flush=True)
    print("Command:", flush=True)
    print_command(command)

    if args.dry_run:
        return

    subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)


def main():
    args = parse_args()
    if args.list_models:
        print_models()
        return
    if not args.model:
        raise SystemExit("Missing --model. Use --list-models to see shortcuts.")

    model_key, config = resolve_model(args.model)
    env = build_env(args)
    target_retry_path = retry_output_path(args, config)
    safe_single_output_path = default_output_path(args, config) if args.image and args.retry is None else None

    if args.retry is not None:
        if not target_retry_path.exists():
            raise SystemExit(f"Retry file does not exist: {target_retry_path}")
        old_rows = read_json(target_retry_path)
        selected_rows = select_question_rows(args, old_rows)
        print(f"Model shortcut: {model_key}", flush=True)
        print(f"Script: {config['script']}", flush=True)
        print(f"CUDA_VISIBLE_DEVICES: {env.get('CUDA_VISIBLE_DEVICES', '(script default)')}", flush=True)
        print(
            f"Retry conditions: empty answer, Error answer, answer length > {args.retry_max_chars}, repeated question",
            flush=True,
        )
        run_safe_subset(model_key, config, args, env, target_retry_path, selected_rows, old_rows)
        return

    if args.image and safe_single_output_path.exists():
        old_rows = read_json(safe_single_output_path)
        if not is_result_rows(old_rows):
            raise ValueError(f"Existing output is not a result list: {safe_single_output_path}")
        selected_rows = select_question_rows(args)
        print(f"Model shortcut: {model_key}", flush=True)
        print(f"Script: {config['script']}", flush=True)
        print(f"CUDA_VISIBLE_DEVICES: {env.get('CUDA_VISIBLE_DEVICES', '(script default)')}", flush=True)
        print("Image safe merge mode: existing output will be updated in place.", flush=True)
        run_safe_subset(model_key, config, args, env, safe_single_output_path, selected_rows, old_rows)
        return

    if args.image:
        selected_rows = select_question_rows(args)
        print(f"Model shortcut: {model_key}", flush=True)
        print(f"Script: {config['script']}", flush=True)
        print(f"CUDA_VISIBLE_DEVICES: {env.get('CUDA_VISIBLE_DEVICES', '(script default)')}", flush=True)
        print("Image subset mode: selected images will be written to the requested output file.", flush=True)
        run_image_subset(model_key, config, args, env, default_output_path(args, config), selected_rows)
        return

    command = build_base_command(config, args) + build_script_args(model_key, config, args)

    print(f"Model shortcut: {model_key}", flush=True)
    print(f"Script: {config['script']}", flush=True)
    print(f"CUDA_VISIBLE_DEVICES: {env.get('CUDA_VISIBLE_DEVICES', '(script default)')}", flush=True)
    print("Generation:", flush=True)
    for key in ("greedy", "temperature", "top_p", "top_k", "repetition_penalty", "presence_penalty", "out_seq_length"):
        print(f"  {key}={env[key]}", flush=True)
    print("Command:", flush=True)
    print_command(command)

    if args.dry_run:
        return

    subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)


if __name__ == "__main__":
    main()

