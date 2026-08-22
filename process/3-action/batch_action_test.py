import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import utils as shared
OUTPUT_DIR = ROOT_DIR / "outputs"

DEFAULT_ACTION_FILE = ROOT_DIR / "action_tasks_reviewed.json"
DEFAULT_IMAGES_DIR = ROOT_DIR / "images"
DEFAULT_TEST_PROMPT = PROJECT_ROOT / "prompt" / "9-action-instruction.md"
DEFAULT_EVAL_PROMPT = PROJECT_ROOT / "prompt" / "10-action-eval.md"

DEFAULT_MODEL = "gemini-3.1-pro-preview-thinking"
DEFAULT_WORKERS = 10
REQUEST_TIMEOUT = 200
MAX_IMAGE_SIDE = 1024
JPEG_QUALITY = 85

shared.load_environment(PROJECT_ROOT / ".env")


def parse_args():
    parser = argparse.ArgumentParser(description="Batch test or evaluate action instructions.")
    parser.add_argument(
        "--mode",
        choices=("test", "eval", "stats"),
        default="test",
        help="test: generate action sequences; eval: judge generated actions; stats: summarize judged results.",
    )
    parser.add_argument("--model-id")
    parser.add_argument("--model", help="Alias for --model-id.")
    parser.add_argument(
        "--api-profile",
        help=(
            "Optional API profile prefix. For example, --api-profile grok reads "
            "GROK_BASE_URL and GROK_API_KEY; the default uses BASE_URL and API_KEY."
        ),
    )
    parser.add_argument("--action-file", default=str(DEFAULT_ACTION_FILE))
    parser.add_argument("--input-file", help="Input result JSON for eval/stats.")
    parser.add_argument("--image", help="Only process one image id/stem such as 0019, or an image filename.")
    parser.add_argument("--images-dir", default=str(DEFAULT_IMAGES_DIR))
    parser.add_argument("--prompt", help="Prompt file. Defaults to test or eval prompt by mode.")
    parser.add_argument("--output-file", help="Output JSON file.")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--timeout", type=float, default=REQUEST_TIMEOUT)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument(
        "--omit-top-p",
        action="store_true",
        help="Do not send top_p. Claude providers can reject top_p for some models.",
    )
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-delay", type=float, default=2.0)
    parser.add_argument(
        "--retry-errors-only",
        action="store_true",
        help=(
            "In test mode, only retry rows with a generation error or empty answer; "
            "in eval mode, only retry rows whose judge result is Error or invalid."
        ),
    )
    parser.add_argument(
        "--no-think",
        action="store_true",
        help="Append /no_think to the prompt for thinking models that otherwise spend all tokens on reasoning.",
    )
    parser.add_argument(
        "--thinking",
        choices=("adaptive", "enabled", "disabled"),
        help="Set provider thinking mode in extra_body, e.g. disabled for GLM/Qwen-style no-thinking APIs.",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high", "xhigh"),
        help="Reasoning effort for OpenAI-compatible reasoning models.",
    )
    parser.add_argument(
        "--extra-body-json",
        help="JSON object to merge into the request extra_body for provider-specific API flags.",
    )
    return parser.parse_args()


def require_env(api_profile=None):
    return shared.api_credentials(api_profile)


def resolve_path(path_text, base_dir):
    path = Path(path_text)
    if path.is_absolute() or path.exists():
        return path
    return base_dir / path


def sanitize_name(text):
    return shared.sanitize_name(text)


def default_action_output_file(model_id):
    return OUTPUT_DIR / f"action_{sanitize_name(model_id)}.json"


def resolve_input_file(path_text):
    path = Path(path_text)
    if path.is_absolute() or path.exists():
        return path

    candidates = [OUTPUT_DIR / path, PROJECT_ROOT / path]
    if not path.suffix:
        candidates.extend([(OUTPUT_DIR / path).with_suffix(".json"), (PROJECT_ROOT / path).with_suffix(".json")])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def resolve_output_file(path_text):
    path = Path(path_text)
    if path.is_absolute():
        output_path = path
    else:
        output_path = OUTPUT_DIR / path
    if not output_path.suffix:
        output_path = output_path.with_suffix(".json")
    return output_path


def read_text(path):
    return shared.read_text(path)


def read_json(path):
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


def write_json(path, data):
    shared.write_json(path, data)


def item_key(item):
    value = str(item.get("id") or "").strip()
    if value:
        return ("id", value)
    value = str(item.get("image_path") or "").strip()
    if value:
        return ("image_path", value)
    return None


def merge_results(existing_results, new_results):
    merged = list(existing_results)
    positions = {
        key: index
        for index, item in enumerate(merged)
        if isinstance(item, dict)
        for key in [item_key(item)]
        if key is not None
    }

    for item in new_results:
        key = item_key(item)
        if key is not None and key in positions:
            merged[positions[key]] = item
        else:
            if key is not None:
                positions[key] = len(merged)
            merged.append(item)
    return merged


def image_index(images_dir):
    index = {}
    for path in images_dir.iterdir():
        if not path.is_file():
            continue
        index[path.name] = path
        index[path.stem] = path
    return index


def find_image(item, images):
    image_path = Path(str(item.get("image_path") or ""))
    candidates = [
        str(item.get("id") or "").strip(),
        image_path.name,
        image_path.stem,
    ]
    for candidate in candidates:
        if candidate and candidate in images:
            return images[candidate]
    return None


def selected_image(item, image_name):
    if not image_name:
        return True

    image_text = str(image_name).strip()
    image_path = Path(str(item.get("image_path") or ""))
    candidates = {
        str(item.get("id") or "").strip(),
        image_path.name,
        image_path.stem,
    }
    return image_text in candidates


def encode_image_to_data_url(image_path):
    return shared.encode_image(image_path, MAX_IMAGE_SIDE, JPEG_QUALITY)


def final_message_content(message):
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


def build_test_prompt(prompt_template, item, image_path):
    return prompt_template.format(
        image=image_path.as_posix(),
        action_instruction=str(item.get("action_instruction") or ""),
    )


def build_eval_prompt(prompt_template, item, image_path):
    return prompt_template.format(
        image=image_path.as_posix(),
        action_instruction=str(item.get("action_instruction") or ""),
        action_sequence=str(item.get("action_model_answer") or ""),
        phenomenon=str(item.get("phenomenon") or ""),
        analysis=str(item.get("analysis") or ""),
    )


def ask_model(client, model_id, prompt, image_path, args):
    if args.no_think:
        prompt = f"{prompt}\n\n/no_think"

    request_kwargs = {}
    if args.reasoning_effort:
        request_kwargs["reasoning_effort"] = args.reasoning_effort

    request_kwargs.update(
        {
        "model": model_id,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": encode_image_to_data_url(image_path)}},
                ],
            }
        ],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "extra_body": {"max_new_tokens": args.max_tokens},
        "timeout": args.timeout,
        }
    )
    if args.thinking:
        request_kwargs["extra_body"]["thinking"] = {"type": args.thinking}
    extra_body_json = parse_json_object(args.extra_body_json, "--extra-body-json")
    if extra_body_json:
        request_kwargs["extra_body"].update(extra_body_json)
    if not args.omit_top_p and "claude" not in str(model_id).lower():
        request_kwargs["top_p"] = args.top_p

    response = client.chat.completions.create(**request_kwargs)
    if not response.choices:
        raise ValueError("API response has no choices.")

    choice = response.choices[0]
    answer = final_message_content(choice.message)
    reasoning = reasoning_message_content(choice.message)
    if not answer.strip():
        finish_reason = getattr(choice, "finish_reason", None)
        detail = f"Empty model response. finish_reason={finish_reason or 'unknown'}"
        if hasattr(choice.message, "model_dump"):
            message_data = choice.message.model_dump(exclude_none=True)
            message_keys = ", ".join(sorted(message_data.keys()))
            if message_keys:
                detail += f"; message_keys={message_keys}"
        raise ValueError(detail)
    return answer, reasoning


def normalize_judge_result(text):
    result = shared.normalize_binary_judgment(text)
    if result == "Error":
        raise ValueError(f"Invalid judge response: {str(text)[:120]}")
    return result


def make_test_jobs(rows, prompt_template, images, args_image=None):
    jobs = []
    results = []
    for item in rows:
        if not isinstance(item, dict) or not item.get("action_instruction"):
            continue
        if not selected_image(item, args_image):
            continue

        output_item = dict(item)
        results.append(output_item)

        image_path = find_image(item, images)
        if image_path is None:
            output_item["action_model_answer"] = ""
            output_item["error"] = "Image not found in images directory."
            continue

        jobs.append(
            {
                "item": output_item,
                "image_path": image_path,
                "prompt": build_test_prompt(prompt_template, item, image_path),
            }
        )
    return jobs, results


def has_eval_error(item):
    result = item.get("action_judge_result")
    return (
        result is None
        or result == "Error"
        or (result is not None and result not in {"Correct", "Wrong"})
        or bool(item.get("judge_error"))
    )


def has_test_error(item):
    return bool(item.get("error")) or not str(item.get("action_model_answer") or "").strip()


def make_eval_jobs(results, prompt_template, images, args_image=None, retry_errors_only=False):
    jobs = []
    for item in results:
        if not isinstance(item, dict):
            continue
        if not selected_image(item, args_image):
            continue
        if retry_errors_only and not has_eval_error(item):
            continue
        if not item.get("action_model_answer"):
            item["action_judge_result"] = "Error"
            item["judge_error"] = "Missing action_model_answer."
            continue

        image_path = find_image(item, images)
        if image_path is None:
            item["action_judge_result"] = "Error"
            item["judge_error"] = "Image not found in images directory."
            continue

        jobs.append(
            {
                "item": item,
                "image_path": image_path,
                "prompt": build_eval_prompt(prompt_template, item, image_path),
            }
        )
    return jobs


def run_test_job(job, base_url, api_key, model_id, args):
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url)
    try:
        answer, reasoning = ask_model(client, model_id, job["prompt"], job["image_path"], args)
        return job, answer, "", reasoning
    except Exception as exc:
        return job, "", str(exc), ""


def run_eval_job(job, base_url, api_key, model_id, args):
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url)
    last_error = ""
    for attempt in range(1, max(1, args.retries) + 1):
        try:
            raw, _ = ask_model(client, model_id, job["prompt"], job["image_path"], args)
            return job, normalize_judge_result(raw), ""
        except Exception as exc:
            last_error = str(exc)
            if attempt < args.retries:
                time.sleep(args.retry_delay * attempt)
    return job, "Error", last_error


def result_stats(results):
    correct = sum(1 for item in results if item.get("action_judge_result") == "Correct")
    wrong = sum(1 for item in results if item.get("action_judge_result") == "Wrong")
    error = sum(1 for item in results if item.get("action_judge_result") == "Error")
    judged = correct + wrong
    total = len(results)
    correct_rate = correct / judged if judged else 0.0
    wrong_rate = wrong / judged if judged else 0.0
    coverage = judged / total if total else 0.0
    return {
        "total": total,
        "correct": correct,
        "wrong": wrong,
        "error": error,
        "judged": judged,
        "correct_rate": correct_rate,
        "wrong_rate": wrong_rate,
        "coverage": coverage,
    }


def print_stats(stats):
    print(
        "Stats: "
        f"Correct={stats['correct']} "
        f"Wrong={stats['wrong']} "
        f"Error={stats['error']} "
        f"Judged={stats['judged']}/{stats['total']} "
        f"CorrectRate={stats['correct_rate']:.2%} "
        f"WrongRate={stats['wrong_rate']:.2%} "
        f"Coverage={stats['coverage']:.2%}",
        flush=True,
    )


def run_test(args, base_url, api_key, model_id):
    action_file = resolve_path(args.action_file, PROJECT_ROOT)
    images_dir = resolve_path(args.images_dir, PROJECT_ROOT)
    prompt_file = resolve_path(args.prompt or str(DEFAULT_TEST_PROMPT), PROJECT_ROOT)
    output_file = resolve_output_file(args.output_file) if args.output_file else default_action_output_file(model_id)

    rows = read_json(action_file)
    if not isinstance(rows, list):
        raise ValueError(f"Action JSON must be a list: {action_file}")
    if not images_dir.is_dir():
        raise ValueError(f"Images directory not found: {images_dir}")

    prompt_template = read_text(prompt_file)
    images = image_index(images_dir)
    if output_file.exists():
        existing_results = read_json(output_file)
        if not isinstance(existing_results, list):
            raise ValueError(f"Existing output JSON must be a list: {output_file}")
        if args.retry_errors_only:
            retry_rows = [item for item in existing_results if isinstance(item, dict) and has_test_error(item)]
            jobs, retry_results = make_test_jobs(retry_rows, prompt_template, images, args.image)
            results = merge_results(existing_results, retry_results)
            selected_count = len(retry_results)
        else:
            jobs, new_results = make_test_jobs(rows, prompt_template, images, args.image)
            results = merge_results(existing_results, new_results)
            selected_count = len(new_results)
    else:
        if args.retry_errors_only:
            raise ValueError("--retry-errors-only in test mode requires an existing --output-file.")
        jobs, results = make_test_jobs(rows, prompt_template, images, args.image)
        selected_count = len(results)

    print(f"Mode: test", flush=True)
    print(f"Model: {model_id}", flush=True)
    print(f"Selected action rows: {selected_count}", flush=True)
    print(f"Output rows: {len(results)}", flush=True)
    print(f"API jobs: {len(jobs)}", flush=True)
    print(f"Output: {output_file}", flush=True)

    completed = 0
    errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(run_test_job, job, base_url, api_key, model_id, args)
            for job in jobs
        ]
        for future in as_completed(futures):
            job, answer, error, reasoning = future.result()
            job["item"]["action_model_answer"] = answer
            if reasoning:
                job["item"]["action_model_reason"] = reasoning
            else:
                job["item"].pop("action_model_reason", None)
            if error:
                job["item"]["error"] = error
                errors += 1
            else:
                job["item"].pop("error", None)

            completed += 1
            if completed % max(1, min(args.workers, 16)) == 0 or completed == len(jobs):
                write_json(output_file, results)
            print(f"Completed {completed}/{len(jobs)}", flush=True)

    write_json(output_file, results)
    print(f"Finished: {completed} jobs, {errors} errors", flush=True)
    print(f"Saved: {output_file}", flush=True)


def run_eval(args, base_url, api_key, model_id):
    input_file = resolve_input_file(args.input_file) if args.input_file else default_action_output_file(model_id)
    images_dir = resolve_path(args.images_dir, PROJECT_ROOT)
    prompt_file = resolve_path(args.prompt or str(DEFAULT_EVAL_PROMPT), PROJECT_ROOT)
    output_file = resolve_output_file(args.output_file) if args.output_file else input_file

    results = read_json(input_file)
    if not isinstance(results, list):
        raise ValueError(f"Input JSON must be a list: {input_file}")
    if not images_dir.is_dir():
        raise ValueError(f"Images directory not found: {images_dir}")

    jobs = make_eval_jobs(
        results,
        read_text(prompt_file),
        image_index(images_dir),
        args.image,
        retry_errors_only=args.retry_errors_only,
    )

    print(f"Mode: eval", flush=True)
    print(f"Judge model: {model_id}", flush=True)
    print(f"Input: {input_file}", flush=True)
    print(f"Judge jobs: {len(jobs)}", flush=True)
    print(f"Retry errors only: {args.retry_errors_only}", flush=True)
    print(f"Output: {output_file}", flush=True)

    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(run_eval_job, job, base_url, api_key, model_id, args)
            for job in jobs
        ]
        for future in as_completed(futures):
            job, result, error = future.result()
            job["item"]["action_judge_result"] = result
            if error:
                job["item"]["judge_error"] = error
            else:
                job["item"].pop("judge_error", None)

            completed += 1
            write_json(output_file, results)
            print(f"Completed {completed}/{len(jobs)}", flush=True)

    write_json(output_file, results)
    stats = result_stats(results)
    print(f"Finished: {completed} jobs, {stats['error']} errors", flush=True)
    print_stats(stats)
    print(f"Saved: {output_file}", flush=True)


def run_stats(args):
    input_text = args.input_file or args.output_file
    model_id = args.model_id or args.model or os.getenv("MODEL_NAME") or DEFAULT_MODEL
    input_file = resolve_input_file(input_text) if input_text else default_action_output_file(model_id)
    results = read_json(input_file)
    if not isinstance(results, list):
        raise ValueError(f"Input JSON must be a list: {input_file}")

    print(f"Mode: stats", flush=True)
    print(f"Input: {input_file}", flush=True)
    print_stats(result_stats(results))


def main():
    args = parse_args()
    model_id = args.model_id or args.model or os.getenv("MODEL_NAME") or DEFAULT_MODEL

    if args.mode == "stats":
        run_stats(args)
        return

    base_url, api_key = require_env(args.api_profile)
    if args.mode == "eval":
        run_eval(args, base_url, api_key, model_id)
    else:
        run_test(args, base_url, api_key, model_id)


if __name__ == "__main__":
    main()

