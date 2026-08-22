import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path



ROOT_DIR = Path(__file__).resolve().parent
TEST_ROOT = ROOT_DIR.parent
PROJECT_ROOT = TEST_ROOT.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import utils as shared
TEST_ACC_OUTPUT_DIR = TEST_ROOT / "test-acc" / "outputs"
OUTPUT_DIR = ROOT_DIR / "outputs"
DEFAULT_PROMPT = PROJECT_ROOT / "prompt" / "8-open-ended-question-llm-as-a-judge.md"
DEFAULT_MODEL = "gemini-3.1-pro-preview-thinking"
REQUEST_TIMEOUT = 180
DEFAULT_WORKERS = 5
MAX_TOKENS = 128
MAX_IMAGE_SIDE = 1024
JPEG_QUALITY = 85

QUESTION_FIELDS = (
    ("vanilla_question", "vanilla_question_model_answer"),
    ("adv_question", "adv_question_model_answer"),
)

TF_JUDGE_FIELDS = (
    ("vanilla_tf_model_answer", "vanilla_tf_answer", "vanilla_tf_question_judge_result"),
    ("adv_tf_model_answer", "adv_tf_answer", "adv_tf_question_judge_result"),
)


shared.load_environment(PROJECT_ROOT / ".env")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Judge open-ended model answers from a test-acc output JSON file."
    )
    parser.add_argument(
        "--input-file",
        required=True,
        help="Input JSON filename from test-acc/outputs, or a relative/absolute path.",
    )
    parser.add_argument("--output-file", help="Output JSON filename or path.")
    parser.add_argument("--prompt", default=str(DEFAULT_PROMPT))
    parser.add_argument("--model-id")
    parser.add_argument("--model", help="Alias for --model-id.")
    parser.add_argument("--model-label")
    parser.add_argument(
        "--api-profile",
        help=(
            "Optional API profile prefix. For example, --api-profile grok reads "
            "GROK_BASE_URL and GROK_API_KEY; the default uses BASE_URL and API_KEY."
        ),
    )
    parser.add_argument("--timeout", type=float, default=REQUEST_TIMEOUT)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-delay", type=float, default=2.0)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--folder", nargs="*", help="Only judge these folder names.")
    parser.add_argument("--image", help="Only judge one image filename.")
    parser.add_argument(
        "--question-types",
        nargs="+",
        choices=("vanilla", "adv"),
        default=("vanilla", "adv"),
        help="Open-ended question types to judge.",
    )
    parser.add_argument(
        "--retry-errors-only",
        action="store_true",
        help="Only retry questions whose judge result is Error or whose judge_errors entry exists.",
    )
    return parser.parse_args()


def require_env(api_profile=None):
    return shared.api_credentials(api_profile)


def sanitize_name(text):
    return shared.sanitize_name(text)


def resolve_existing_path(path_text, default_dir):
    path = Path(path_text)
    if path.is_absolute():
        return path

    candidates = [
        default_dir / path,
        PROJECT_ROOT / path,
        Path.cwd() / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def resolve_output_path(output_file, input_path, model_label):
    if not output_file:
        return OUTPUT_DIR / f"{input_path.stem}_open_ended_judge_{model_label}.json"

    output_path = Path(output_file)
    if not output_path.is_absolute():
        output_path = OUTPUT_DIR / output_path
    if not output_path.suffix:
        output_path = output_path.with_suffix(".json")
    return output_path


def read_text_file(path):
    return shared.read_text(path)


def read_json_file(path):
    return shared.read_json(path)


def save_results(output_path, results):
    shared.write_json(output_path, results)


def resolve_image_path(relative_image_path):
    image_path = Path(relative_image_path)
    if image_path.is_absolute():
        return image_path

    candidates = [
        PROJECT_ROOT / image_path,
        TEST_ROOT / image_path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def encode_image_to_data_url(image_path):
    return shared.encode_image(image_path, MAX_IMAGE_SIDE, JPEG_QUALITY)


def build_prompt(prompt_template, item, question, predicted_answer):
    return prompt_template.format(
        image="Image: attached",
        question=f"Question text: {question}",
        predicted_answer=f"Model predicted answer: {predicted_answer}",
        deception_phenomenon=(
            "Deceptive phenomenon description: "
            f"{item.get('deception_phenomenon') or item.get('deceptive_phenomenon', '')}"
        ),
        analysis=f"Ground-truth physical analysis: {item.get('analysis', '')}",
    )


def selected_item(item, folders, image_name):
    if folders and item.get("folder") not in folders:
        return False
    if image_name and item.get("image_id") != image_name and Path(item.get("image_path", "")).name != image_name:
        return False
    return True


def question_type(question_field):
    if question_field == "vanilla_question":
        return "vanilla"
    if question_field == "adv_question":
        return "adv"
    return question_field


def judge_field(question_field):
    return f"{question_field}_judge_result"


def has_judge_error(item, question_field):
    result = item.get(judge_field(question_field))
    return (
        result == "Error"
        or (result is not None and result not in {"Correct", "Wrong"})
        or question_field in item.get("judge_errors", {})
    )


def build_jobs(results, prompt_template, question_types, folders, image_name, retry_errors_only):
    jobs = []
    active_types = set(question_types)

    for index, item in enumerate(results):
        if not selected_item(item, folders, image_name):
            continue

        for question_field, answer_field in QUESTION_FIELDS:
            if question_type(question_field) not in active_types:
                continue
            if retry_errors_only and not has_judge_error(item, question_field):
                continue

            question = item.get(question_field)
            predicted_answer = item.get(answer_field)
            if not question or predicted_answer is None or predicted_answer == "":
                continue

            jobs.append(
                {
                    "index": index,
                    "item": item,
                    "image_path": resolve_image_path(item.get("image_path", "")),
                    "question_field": question_field,
                    "answer_field": answer_field,
                    "prompt": build_prompt(prompt_template, item, question, predicted_answer),
                }
            )

    return jobs


def ask_judge(client, model_id, prompt, image_path, max_tokens, timeout):
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    response = client.chat.completions.create(
        model=model_id,
        messages=[
            {
                "role": "system",
                "content": "You are a strict evaluator. Reply with exactly one word: Correct or Wrong.",
            },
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
        temperature=0,
        max_tokens=max_tokens,
        extra_body={"max_new_tokens": max_tokens},
        timeout=timeout,
    )
    if not response.choices:
        raise ValueError("API response has no choices")

    content = response.choices[0].message.content
    if content is None:
        raise ValueError("API response message content is empty")

    return content.strip()


def normalize_judge_result(text):
    result = shared.normalize_binary_judgment(text)
    if result == "Error":
        raise ValueError(f"Invalid judge response: {str(text)[:120]}")
    return result


def normalize_tf_answer(value):
    return shared.normalize_tf_answer(value)


def add_tf_judge_results(results):
    for item in results:
        for model_field, answer_field, judge_result_field in TF_JUDGE_FIELDS:
    # Do not fabricate TF judgments when focused runs omit TF answers.
            if model_field not in item:
                item.pop(judge_result_field, None)
                continue
            model_answer = normalize_tf_answer(item.get(model_field))
            standard_answer = normalize_tf_answer(item.get(answer_field))
            item[judge_result_field] = (
                "Correct"
                if model_answer and standard_answer and model_answer == standard_answer
                else "Wrong"
            )


def run_job(job, base_url, api_key, model_id, max_tokens, timeout, retries, retry_delay):
    rel_image = job["item"].get("image_path", "")
    print(f"[judge] {rel_image} | {job['question_field']}", flush=True)
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url)

    last_error = ""
    for attempt in range(1, max(1, retries) + 1):
        try:
            print(f"  attempt {attempt}/{retries}", flush=True)
            raw = ask_judge(client, model_id, job["prompt"], job["image_path"], max_tokens, timeout)
            return job, normalize_judge_result(raw), ""
        except Exception as exc:
            last_error = str(exc)
            print(f"  attempt {attempt}/{retries} failed: {last_error}", flush=True)
            if attempt < retries:
                time.sleep(retry_delay * attempt)

    return job, "Error", last_error


def apply_judge_result(job, result, error):
    item = job["item"]
    question_field = job["question_field"]
    item[judge_field(question_field)] = result

    if error:
        item.setdefault("judge_errors", {})[question_field] = error
    elif "judge_errors" in item:
        item["judge_errors"].pop(question_field, None)
        if not item["judge_errors"]:
            item.pop("judge_errors", None)


def remove_old_judge_error_fields(results):
    for item in results:
        for key in list(item.keys()):
            if key.endswith("_judge_raw_response"):
                item.pop(key, None)


def main():
    args = parse_args()
    base_url, api_key = require_env(args.api_profile)
    model_id = args.model_id or args.model or os.getenv("MODEL_NAME") or DEFAULT_MODEL
    model_label = sanitize_name(args.model_label or model_id)

    input_path = resolve_existing_path(args.input_file, TEST_ACC_OUTPUT_DIR)
    prompt_path = resolve_existing_path(args.prompt, PROJECT_ROOT)
    output_path = resolve_output_path(args.output_file, input_path, model_label)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = read_json_file(input_path)
    remove_old_judge_error_fields(results)
    prompt_template = read_text_file(prompt_path)
    folders = set(args.folder or [])
    jobs = build_jobs(
        results,
        prompt_template,
        args.question_types,
        folders,
        args.image,
        args.retry_errors_only,
    )

    if not args.retry_errors_only:
        for item in results:
            item.pop("judge_errors", None)

    print(f"Input: {input_path}", flush=True)
    print(f"Judge model: {model_id}", flush=True)
    print(f"Judge jobs: {len(jobs)}", flush=True)
    print(f"Retry errors only: {args.retry_errors_only}", flush=True)
    print(f"Workers: {args.workers}", flush=True)
    print(f"Retries: {args.retries}", flush=True)
    print(f"Output: {output_path}", flush=True)

    completed = 0
    error_count = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                run_job,
                job,
                base_url,
                api_key,
                model_id,
                args.max_tokens,
                args.timeout,
                args.retries,
                args.retry_delay,
            )
            for job in jobs
        ]

        for future in as_completed(futures):
            job, result, error = future.result()
            apply_judge_result(job, result, error)
            completed += 1
            error_count += int(bool(error))
            save_results(output_path, results)
            print(f"Completed {completed}/{len(jobs)}", flush=True)

    add_tf_judge_results(results)
    save_results(output_path, results)
    print(f"Finished: {completed} jobs, {error_count} errors", flush=True)
    print(f"Saved: {output_path}", flush=True)


if __name__ == "__main__":
    main()

