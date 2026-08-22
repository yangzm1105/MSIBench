import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
TEST_ROOT = ROOT_DIR.parent
PROJECT_ROOT = TEST_ROOT.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import utils as shared

QUESTION_OUTPUT_DIR = TEST_ROOT / "question" / "outputs"
OUTPUT_DIR = ROOT_DIR / "outputs"

DEFAULT_QUESTIONS_FILE = QUESTION_OUTPUT_DIR / "questions.json"
DEFAULT_OPEN_ENDED_PROMPT = PROJECT_ROOT / "prompt" / "7-test-open-ended-question.md"
DEFAULT_TF_PROMPT = PROJECT_ROOT / "prompt" / "6-test-tf-question.md"

DEFAULT_MODEL = "gemini-3.1-pro-preview-thinking"
MAX_NEW_TOKENS = 4096
REQUEST_TIMEOUT = 200
DEFAULT_WORKERS = 10

GENERATION_DEFAULTS = {
    "greedy": True,
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 0,
    "repetition_penalty": 1.1,
    "presence_penalty": 0.0,
    "max_new_tokens": 4096,
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".jfif", ".tif", ".tiff"}
MAX_IMAGE_SIDE = 1024
JPEG_QUALITY = 85

QUESTION_SPECS = (
    {
        "name": "open_ended",
        "prompt_arg": "open_ended_prompt",
        "default_prompt": DEFAULT_OPEN_ENDED_PROMPT,
        "question_fields": ("vanilla_question", "adv_question"),
    },
    {
        "name": "tf",
        "prompt_arg": "tf_prompt",
        "default_prompt": DEFAULT_TF_PROMPT,
        "question_fields": ("vanilla_tf_question", "adv_tf_question"),
    },
)

QUESTION_OUTPUT_FIELDS = (
    "vanilla_question",
    "adv_question",
    "vanilla_tf_question",
    "adv_tf_question",
)

shared.load_environment(PROJECT_ROOT / ".env")


def parse_args():
    parser = argparse.ArgumentParser(description="Run API model tests on generated image questions.")
    parser.add_argument("--model-id")
    parser.add_argument("--model", help="Alias for --model-id, kept for old commands.")
    parser.add_argument("--model-label")
    parser.add_argument(
        "--api-profile",
        help=(
            "Optional API profile prefix. For example, --api-profile grok reads "
            "GROK_BASE_URL and GROK_API_KEY; the default uses BASE_URL and API_KEY."
        ),
    )
    parser.add_argument(
        "--questions-file",
        default=str(DEFAULT_QUESTIONS_FILE),
        help="Single question JSON containing both open-ended and TF question fields.",
    )
    parser.add_argument("--open-ended-prompt", default=str(DEFAULT_OPEN_ENDED_PROMPT))
    parser.add_argument("--tf-prompt", default=str(DEFAULT_TF_PROMPT))
    parser.add_argument(
        "--question-types",
        nargs="+",
        choices=("open_ended", "tf"),
        default=("open_ended", "tf"),
        help="Only generate the selected question types (default: both).",
    )
    parser.add_argument(
        "--question-fields",
        nargs="+",
        choices=QUESTION_OUTPUT_FIELDS,
        help="Only generate the specified question fields, e.g. vanilla_question.",
    )
    parser.add_argument("--output-file", help="Output JSON filename or path.")
    parser.add_argument(
        "--retry",
        help="Existing QA result JSON. Reruns fields with errors or empty model answers and updates this file.",
    )
    parser.add_argument("--image", help="Only test one image id/stem such as 0001, or an image filename.")
    parser.add_argument(
        "--images",
        help="Only test selected image ids/stems/filenames. Separate values with commas, semicolons, or whitespace.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="With --retry, rerun all selected jobs instead of only errors or empty model answers.",
    )
    parser.add_argument("--timeout", type=float, default=REQUEST_TIMEOUT)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--max-new-tokens", type=int, default=GENERATION_DEFAULTS["max_new_tokens"])
    parser.add_argument("--temperature", type=float, default=GENERATION_DEFAULTS["temperature"])
    parser.add_argument("--top-p", type=float, default=GENERATION_DEFAULTS["top_p"])
    parser.add_argument(
        "--omit-top-p",
        action="store_true",
        help="Do not send top_p. Some Claude-compatible providers reject it.",
    )
    parser.add_argument("--top-k", type=int, default=GENERATION_DEFAULTS["top_k"])
    parser.add_argument("--repetition-penalty", type=float, default=GENERATION_DEFAULTS["repetition_penalty"])
    parser.add_argument("--presence-penalty", type=float, default=GENERATION_DEFAULTS["presence_penalty"])
    parser.add_argument(
        "--greedy",
        action=argparse.BooleanOptionalAction,
        default=GENERATION_DEFAULTS["greedy"],
        help="Greedy decoding hint for OpenAI-compatible proxy backends that support it.",
    )
    parser.add_argument(
        "--save-usage",
        action="store_true",
        help="Save per-question API token usage and print a usage summary.",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high", "xhigh"),
        help="Reasoning effort for OpenAI-compatible reasoning models.",
    )
    parser.add_argument(
        "--thinking",
        choices=("adaptive", "enabled", "disabled"),
        help=(
            "Set provider thinking mode in the request extra_body. "
            "Use disabled for GLM/Qwen-style no-thinking APIs."
        ),
    )
    parser.add_argument(
        "--no-think",
        action="store_true",
        help="Append /no_think to the prompt for thinking-capable models.",
    )
    parser.add_argument(
        "--extra-body-json",
        help="JSON object to merge into the request extra_body for provider-specific API flags.",
    )
    return parser.parse_args()


def require_env(api_profile=None):
    return shared.api_credentials(api_profile)


def sanitize_name(text):
    return shared.sanitize_name(text)


def resolve_path(path_text, base_dir):
    path = Path(path_text)
    if path.is_absolute() or path.exists():
        return path
    return base_dir / path


def relative_to_project(path):
    return shared.safe_relative_path(path)


def resolve_output_path(output_file, model_label, questions_file=None):
    if not output_file:
        return OUTPUT_DIR / f"answer_{model_label}.json"

    output_path = resolve_path(output_file, OUTPUT_DIR)
    if not output_path.suffix:
        output_path = output_path.with_suffix(".json")
    return output_path


def read_text_file(path):
    return shared.read_text(path)


def read_json_file(path):
    return shared.read_json(path)


def parse_json_object(text, name):
    if not text:
        return {}
    if str(text).startswith("@"):
        path = resolve_path(str(text)[1:], PROJECT_ROOT)
        text = path.read_text(encoding="utf-8")
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} must be valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object.")
    return value


def save_results(output_path, results):
    shared.write_json(output_path, results)


def build_prompt(prompt_template, question_text, image_path):
    return prompt_template.format(image=image_path, question=question_text)


def resolve_image_path(relative_image_path):
    image_path = Path(relative_image_path)
    if image_path.is_absolute():
        return image_path

    candidates = [
        PROJECT_ROOT / image_path,
        TEST_ROOT / image_path,
        PROJECT_ROOT / "scenario_test" / image_path.name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def encode_image_to_data_url(image_path):
    return shared.encode_image(image_path, MAX_IMAGE_SIDE, JPEG_QUALITY)


def final_message_content(message):
    """Return only the final assistant content, never reasoning_content."""
    return shared.message_text(message)


def message_value(message, key):
    if hasattr(message, key):
        value = getattr(message, key)
        if value:
            return value
    if isinstance(message, dict):
        return message.get(key)
    if hasattr(message, "model_extra") and isinstance(message.model_extra, dict):
        return message.model_extra.get(key)
    if hasattr(message, "model_dump"):
        dumped = message.model_dump(exclude_none=True)
        if isinstance(dumped, dict):
            return dumped.get(key)
    return None


def reasoning_message_content(message):
    for key in ("reasoning_content", "reasoning", "thinking", "thoughts"):
        value = message_value(message, key)
        if value:
            if isinstance(value, str):
                return value.strip()
            if isinstance(value, list):
                parts = []
                for part in value:
                    if isinstance(part, dict):
                        parts.append(str(part.get("text") or part.get("content") or ""))
                    else:
                        parts.append(str(part))
                return "".join(parts).strip()
            return str(value).strip()
    return ""


def serialize_usage(usage):
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return usage.model_dump(exclude_none=True)
    if isinstance(usage, dict):
        return usage
    return {
        key: value
        for key, value in vars(usage).items()
        if not key.startswith("_") and value is not None
    }


def ask_model(
    client,
    model_id,
    prompt,
    image_path,
    max_new_tokens,
    timeout,
    generation_config,
    reasoning_effort=None,
    thinking=None,
    no_think=False,
    extra_body_json=None,
):
    request_kwargs = {}
    if reasoning_effort:
        request_kwargs["reasoning_effort"] = reasoning_effort
    if not generation_config["omit_top_p"]:
        request_kwargs["top_p"] = generation_config["top_p"]

    extra_body = {
        "max_new_tokens": max_new_tokens,
        "top_k": generation_config["top_k"],
        "repetition_penalty": generation_config["repetition_penalty"],
        "greedy": generation_config["greedy"],
    }
    if thinking:
        extra_body["thinking"] = {"type": thinking}
    if extra_body_json:
        extra_body.update(extra_body_json)
    if no_think:
        prompt = f"{prompt}\n\n/no_think"

    response = client.chat.completions.create(
        model=model_id,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": encode_image_to_data_url(image_path)},
                    },
                ],
            }
        ],
        temperature=generation_config["temperature"],
        presence_penalty=generation_config["presence_penalty"],
        max_tokens=max_new_tokens,
        extra_body=extra_body,
        timeout=timeout,
        **request_kwargs,
    )
    message = response.choices[0].message
    return (
        final_message_content(message),
        reasoning_message_content(message),
        serialize_usage(response.usage),
    )


def normalize_tf_answer(text):
    return shared.normalize_tf_answer(text)


def extract_tf_prediction(answer):
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    if not lines:
        return "", ""

    first_line = lines[0]
    prediction = normalize_tf_answer(first_line)
    if prediction:
        return prediction, "\n".join(lines[1:]).strip()

    answer_text = "\n".join(lines)
    patterns = (
        r"(?im)^\s*(?:answer|prediction|final answer)\s*[:：=\-]?\s*(true|false|t|f)\b",
        r"(?im)\b(?:answer|prediction|final answer)\s*(?:is|=|:|：|-)?\s*(true|false|t|f)\b",
        r"(?im)^\s*[\[\(]?\s*(true|false|t|f)\s*[\]\)]?\s*(?:[.。,:：-]|\s|$)",
    )
    for pattern in patterns:
        match = re.search(pattern, answer_text)
        if match:
            prediction = normalize_tf_answer(match.group(1))
            if prediction:
                return prediction, "\n".join(lines[1:]).strip()

    return "", "\n".join(lines[1:]).strip()


def parse_tf_response(answer):
    if answer.startswith("Error:"):
        return "", ""

    return extract_tf_prediction(answer)


def parse_image_selector(image_name=None, image_names=None):
    values = []
    if image_name:
        values.append(str(image_name))
    if image_names:
        values.extend(part for part in re.split(r"[,;\s]+", str(image_names)) if part)
    return {value.strip() for value in values if value and value.strip()}


def image_matches(item, image_selector):
    if not image_selector:
        return True

    image_path = Path(item.get("image_path", ""))
    candidates = {
        str(item.get("id") or "").strip(),
        str(item.get("image_id") or "").strip(),
        image_path.name,
        image_path.stem,
    }
    return bool(image_selector.intersection(candidates))


def selected_item(item, image_selector):
    if not image_matches(item, image_selector):
        return False
    return True


def get_or_create_output_item(results_by_image, item, spec, prompt_path):
    image_path = item.get("image_path")
    if image_path in results_by_image:
        output_item = results_by_image[image_path]
    else:
        output_item = dict(item)
        output_item.pop("prompt_file", None)
        results_by_image[image_path] = output_item

    for question_field in spec["question_fields"]:
        if item.get(question_field):
            output_item[question_field] = item[question_field]

    return output_item


def model_answer_field(question_field):
    if question_field.endswith("_tf_question"):
        return question_field.removesuffix("_question") + "_model_answer"
    return f"{question_field}_model_answer"


def model_reason_field(question_field):
    if question_field.endswith("_tf_question"):
        return question_field.removesuffix("_question") + "_model_reason"
    return f"{question_field}_model_reason"


def reorder_output_item(item):
    ordered_item = {}
    handled_keys = set()

    for key, value in item.items():
        if key.endswith("_model_answer") or key.endswith("_model_reason"):
            continue
        if key.endswith("_correct") or key.endswith("_raw_response"):
            continue
        ordered_item[key] = value
        handled_keys.add(key)

        if key.endswith("_question") and key in QUESTION_OUTPUT_FIELDS:
            standard_answer_field = key.replace("_question", "_answer")
            if key.endswith("_tf_question") and standard_answer_field in item:
                ordered_item[standard_answer_field] = item[standard_answer_field]
                handled_keys.add(standard_answer_field)

            answer_field = model_answer_field(key)
            if answer_field in item:
                ordered_item[answer_field] = item[answer_field]
                handled_keys.add(answer_field)

    for key, value in item.items():
        if key in handled_keys:
            continue
        if key.endswith("_correct") or key.endswith("_raw_response"):
            continue
        if key.endswith("_model_answer") or key.endswith("_model_reason"):
            continue
        ordered_item[key] = value

    for question_field in QUESTION_OUTPUT_FIELDS:
        reason_field = model_reason_field(question_field)
        if reason_field in item:
            ordered_item[reason_field] = item[reason_field]

    for key, value in item.items():
        if key.endswith("_model_reason") and key not in ordered_item:
            ordered_item[key] = value

    return ordered_item


def build_jobs(question_rows, prompt_templates, prompt_paths, specs, image_selector):
    jobs = []
    results_by_image = {}

    items_by_image = {}
    seen_images = set()
    image_order = []
    for item in question_rows:
        relative_image_path = item.get("image_path")
        if not relative_image_path:
            continue
        for spec in specs:
            items_by_image.setdefault(relative_image_path, {})[spec["name"]] = item
        if relative_image_path not in seen_images:
            seen_images.add(relative_image_path)
            image_order.append(relative_image_path)

    for relative_image_path in image_order:
        source_item = next(iter(items_by_image[relative_image_path].values()))
        if not selected_item(source_item, image_selector):
            continue

        image_path = resolve_image_path(relative_image_path)

        for spec in specs:
            prompt_template = prompt_templates[spec["name"]]
            prompt_path = prompt_paths[spec["name"]]
            item = items_by_image[relative_image_path].get(spec["name"])
            if not item or not selected_item(item, image_selector):
                continue

            output_item = get_or_create_output_item(results_by_image, item, spec, prompt_path)

            for question_field in spec["question_fields"]:
                question_text = item.get(question_field)
                if not question_text:
                    continue

                jobs.append(
                    {
                        "spec": spec,
                        "output_item": output_item,
                        "image_path": image_path,
                        "relative_image_path": relative_image_path,
                        "question_field": question_field,
                        "question_text": question_text,
                        "prompt": build_prompt(prompt_template, question_text, relative_image_path),
                    }
                )

    return jobs, results_by_image


def is_empty_answer(value):
    return value is None or (isinstance(value, str) and not value.strip())


def retry_jobs_from_file(jobs, retry_rows, force=False):
    if force:
        return jobs

    error_fields_by_image = {
        row.get("image_path"): set((row.get("errors") or {}).keys())
        for row in retry_rows
        if isinstance(row, dict) and isinstance(row.get("errors"), dict) and row.get("errors")
    }
    rows_by_image = {
        row.get("image_path"): row
        for row in retry_rows
        if isinstance(row, dict) and row.get("image_path")
    }
    retry_jobs = []
    for job in jobs:
        row = rows_by_image.get(job["relative_image_path"])
        if row is None:
            continue

        if job["question_field"] in error_fields_by_image.get(job["relative_image_path"], set()):
            retry_jobs.append(job)
            continue

        answer_field = model_answer_field(job["question_field"])
        if is_empty_answer(row.get(answer_field)):
            retry_jobs.append(job)
    return retry_jobs


def results_by_image_from_rows(rows):
    return {
        row.get("image_path"): dict(row)
        for row in rows
        if isinstance(row, dict) and row.get("image_path")
    }


def bind_jobs_to_results(jobs, results_by_image):
    for job in jobs:
        output_item = results_by_image.get(job["relative_image_path"])
        if output_item is not None:
            output_item[job["question_field"]] = job["question_text"]
            job["output_item"] = output_item


def run_job(
    job,
    base_url,
    api_key,
    model_id,
    max_new_tokens,
    timeout,
    generation_config,
    reasoning_effort=None,
    thinking=None,
    no_think=False,
    extra_body_json=None,
):
    image_path = job["image_path"]
    question_field = job["question_field"]
    rel_path = relative_to_project(image_path)

    if not image_path.exists():
        answer = f"Error: Image not found: {image_path}"
        return job, answer, f"Image not found: {rel_path}"

    print(f"[{job['spec']['name']}] {rel_path} | {question_field}", flush=True)
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url)

    try:
        answer, reasoning, usage = ask_model(
            client,
            model_id,
            job["prompt"],
            image_path,
            max_new_tokens,
            timeout,
            generation_config,
            reasoning_effort,
            thinking,
            no_think,
            extra_body_json,
        )
        return job, answer, "", usage, reasoning
    except Exception as exc:
        return job, f"Error: {exc}", str(exc), {}, ""


def apply_answer(job, answer, error, usage=None, save_usage=False, reasoning=""):
    output_item = job["output_item"]
    spec = job["spec"]
    question_field = job["question_field"]
    answer_field = model_answer_field(question_field)
    reason_field = model_reason_field(question_field)

    if spec["name"] == "tf":
        prediction, _ = parse_tf_response(answer)
        output_item[answer_field] = prediction
    else:
        output_item[answer_field] = answer

    if reasoning:
        output_item[reason_field] = reasoning

    if save_usage and usage:
        output_item.setdefault("_usage", {})[question_field] = usage

    if error:
        output_item.setdefault("errors", {})[question_field] = error
        return

    errors = output_item.get("errors")
    if isinstance(errors, dict):
        errors.pop(question_field, None)
        if not errors:
            output_item.pop("errors", None)


def main():
    args = parse_args()
    base_url, api_key = require_env(args.api_profile)
    model_id = args.model_id or args.model or os.getenv("MODEL_NAME") or DEFAULT_MODEL
    model_label = sanitize_name(args.model_label or model_id)

    selected_question_types = set(args.question_types)
    active_specs = [
        spec for spec in QUESTION_SPECS if spec["name"] in selected_question_types
    ]
    questions_path = resolve_path(args.questions_file, PROJECT_ROOT)
    prompt_paths = {
        spec["name"]: resolve_path(getattr(args, spec["prompt_arg"]), PROJECT_ROOT)
        for spec in active_specs
    }
    prompt_templates = {
        spec["name"]: read_text_file(prompt_paths[spec["name"]])
        for spec in active_specs
    }
    question_rows = read_json_file(questions_path)
    if not isinstance(question_rows, list):
        raise ValueError(f"Question JSON must be a list: {questions_path}")
    image_selector = parse_image_selector(args.image, args.images)

    output_path = resolve_output_path(args.output_file, model_label, questions_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    jobs, results_by_image = build_jobs(
        question_rows,
        prompt_templates,
        prompt_paths,
        active_specs,
        image_selector,
    )
    if args.question_fields:
        selected_fields = set(args.question_fields)
        jobs = [job for job in jobs if job["question_field"] in selected_fields]
    if args.retry:
        retry_path = resolve_path(args.retry, OUTPUT_DIR)
        retry_rows = read_json_file(retry_path)
        if not isinstance(retry_rows, list):
            raise ValueError("Retry result JSON must be a list.")
        jobs = retry_jobs_from_file(jobs, retry_rows, args.force)
        results_by_image = results_by_image_from_rows(retry_rows)
        bind_jobs_to_results(jobs, results_by_image)
        output_path = retry_path

    generation_config = {
        "greedy": args.greedy,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "omit_top_p": args.omit_top_p,
        "top_k": args.top_k,
        "repetition_penalty": args.repetition_penalty,
        "presence_penalty": args.presence_penalty,
    }
    extra_body_json = parse_json_object(args.extra_body_json, "--extra-body-json")

    print(f"Model: {model_id}", flush=True)
    print(f"Question jobs: {len(jobs)}", flush=True)
    print(f"Workers: {args.workers}", flush=True)
    print(
        "Generation: "
        f"greedy={generation_config['greedy']} "
        f"temperature={generation_config['temperature']} "
        f"top_p={generation_config['top_p']} "
        f"top_k={generation_config['top_k']} "
        f"repetition_penalty={generation_config['repetition_penalty']} "
        f"presence_penalty={generation_config['presence_penalty']} "
        f"max_new_tokens={args.max_new_tokens}",
        flush=True,
    )
    print(f"Output: {output_path}", flush=True)
    if extra_body_json:
        print(f"Extra body: {json.dumps(extra_body_json, ensure_ascii=False)}", flush=True)

    completed = 0
    error_count = 0
    usage_totals = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
    }
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                run_job,
                job,
                base_url,
                api_key,
                model_id,
                args.max_new_tokens,
                args.timeout,
                generation_config,
                args.reasoning_effort,
                args.thinking,
                args.no_think,
                extra_body_json,
            )
            for job in jobs
        ]

        for future in as_completed(futures):
            job, answer, error, usage, reasoning = future.result()
            apply_answer(job, answer, error, usage, args.save_usage, reasoning)
            completed += 1
            error_count += int(bool(error))
            if args.save_usage and usage:
                usage_totals["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                usage_totals["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                usage_totals["total_tokens"] += int(usage.get("total_tokens") or 0)
                details = usage.get("completion_tokens_details") or {}
                usage_totals["reasoning_tokens"] += int(details.get("reasoning_tokens") or 0)

            if completed % max(1, min(args.workers, 16)) == 0 or completed == len(jobs):
                ordered_results = [
                    reorder_output_item(item)
                    for item in results_by_image.values()
                ]
                save_results(output_path, ordered_results)
            print(f"Completed {completed}/{len(jobs)}", flush=True)

    final_results = [
        reorder_output_item(item)
        for item in results_by_image.values()
    ]
    save_results(output_path, final_results)

    print(f"Finished: {completed} jobs, {error_count} errors", flush=True)
    if args.save_usage:
        print(
            "Usage: "
            f"prompt={usage_totals['prompt_tokens']}, "
            f"completion={usage_totals['completion_tokens']}, "
            f"reasoning={usage_totals['reasoning_tokens']}, "
            f"total={usage_totals['total_tokens']}",
            flush=True,
        )
    print(f"Saved: {output_path}", flush=True)


if __name__ == "__main__":
    main()

