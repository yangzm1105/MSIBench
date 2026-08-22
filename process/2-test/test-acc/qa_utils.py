import argparse
import re
import sys
import time
import traceback
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
TEST_ROOT = ROOT_DIR.parent
PROJECT_ROOT = TEST_ROOT.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import utils as shared

QUESTION_OUTPUT_DIR = TEST_ROOT / "question" / "outputs"
OUTPUT_DIR = ROOT_DIR / "outputs"

DEFAULT_COMBINED_FILE = QUESTION_OUTPUT_DIR / "questions.json"
DEFAULT_OPEN_ENDED_FILE = DEFAULT_COMBINED_FILE
DEFAULT_TF_FILE = DEFAULT_COMBINED_FILE
DEFAULT_OPEN_ENDED_PROMPT = PROJECT_ROOT / "prompt" / "7-test-open-ended-question.md"
DEFAULT_TF_PROMPT = PROJECT_ROOT / "prompt" / "6-test-tf-question.md"

QUESTION_SPECS = (
    {
        "name": "open_ended",
        "input_arg": "open_ended_questions",
        "prompt_arg": "open_ended_prompt",
        "default_input": DEFAULT_OPEN_ENDED_FILE,
        "default_prompt": DEFAULT_OPEN_ENDED_PROMPT,
        "question_fields": ("vanilla_question", "adv_question"),
    },
    {
        "name": "tf",
        "input_arg": "tf_questions",
        "prompt_arg": "tf_prompt",
        "default_input": DEFAULT_TF_FILE,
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

DROP_OUTPUT_FIELDS = (
    "vanilla_tf_answer",
    "adv_tf_answer",
)


def add_common_args(parser, max_new_tokens, include_model_alias=True):
    parser.add_argument("--model-path")
    parser.add_argument("--model-id", dest="model_path", help="Alias for --model-path.")
    if include_model_alias:
        parser.add_argument("--model", dest="model_path", help="Alias for --model-path.")
    parser.add_argument("--model-label")
    parser.add_argument(
        "--questions-file",
        help="Single question JSON containing both open-ended and TF question fields.",
    )
    parser.add_argument(
        "--sampled-questions",
        help="Alias for --questions-file, kept for old sampled-question commands.",
    )
    parser.add_argument("--open-ended-questions", default=str(DEFAULT_OPEN_ENDED_FILE))
    parser.add_argument("--tf-questions", default=str(DEFAULT_TF_FILE))
    parser.add_argument("--open-ended-prompt", default=str(DEFAULT_OPEN_ENDED_PROMPT))
    parser.add_argument("--tf-prompt", default=str(DEFAULT_TF_PROMPT))
    parser.add_argument("--output-file", help="Output JSON filename or path.")
    parser.add_argument("--folder", nargs="*", help="Only test these folder names.")
    parser.add_argument("--image", help="Only test one image id or filename.")
    parser.add_argument(
        "--question-types",
        nargs="+",
        choices=("open_ended", "tf"),
        default=("open_ended", "tf"),
        help="Question groups to run.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=max_new_tokens)


def make_common_parser(description, max_new_tokens):
    parser = argparse.ArgumentParser(description=description)
    add_common_args(parser, max_new_tokens)
    return parser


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


def flatten_sampled_questions(items):
    flattened = []
    for item in items:
        questions = item.get("questions", {})
        flattened_item = dict(item)
        flattened_item.pop("questions", None)
        for field in QUESTION_OUTPUT_FIELDS:
            if questions.get(field):
                flattened_item[field] = questions[field]
        for field in DROP_OUTPUT_FIELDS:
            if questions.get(field):
                flattened_item[field] = questions[field]
        flattened.append(flattened_item)
    return flattened


def read_question_file(path):
    items = read_json_file(path)
    if not isinstance(items, list):
        raise ValueError(f"Question JSON must be a list: {path}")
    if any(isinstance(item, dict) and isinstance(item.get("questions"), dict) for item in items):
        return flatten_sampled_questions(items)
    return items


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


def selected_item(item, folders, image_name):
    if folders and item.get("folder") not in folders:
        return False
    if image_name:
        image_path = Path(item.get("image_path", ""))
        item_candidates = {
            str(item.get("id") or ""),
            str(item.get("image_id") or ""),
            image_path.name,
            image_path.stem,
            str(item.get("image_path") or ""),
        }
        image_name = str(image_name)
        requested_candidates = {image_name, Path(image_name).name, Path(image_name).stem}
        if image_name.isdigit():
            requested_candidates.add(image_name.zfill(4))
        if not item_candidates & requested_candidates:
            return False
    return True


def get_or_create_output_item(results_by_image, item, spec, prompt_path=None):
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


def build_jobs(question_data, prompt_templates, prompt_paths, specs, folders, image_name):
    jobs = []
    results_by_image = {}

    items_by_image = {}
    seen_images = set()
    image_order = []
    for spec in specs:
        for item in question_data[spec["name"]]:
            relative_image_path = item.get("image_path")
            if not relative_image_path:
                continue
            items_by_image.setdefault(relative_image_path, {})[spec["name"]] = item
            if relative_image_path not in seen_images:
                seen_images.add(relative_image_path)
                image_order.append(relative_image_path)

    for relative_image_path in image_order:
        source_item = next(iter(items_by_image[relative_image_path].values()))
        if not selected_item(source_item, folders, image_name):
            continue

        image_path = resolve_image_path(relative_image_path)

        for spec in specs:
            prompt_template = prompt_templates[spec["name"]]
            prompt_path = prompt_paths[spec["name"]]
            item = items_by_image[relative_image_path].get(spec["name"])
            if not item or not selected_item(item, folders, image_name):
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
            job["output_item"] = output_item


def split_model_result(result):
    if isinstance(result, tuple):
        answer = result[0] if len(result) > 0 else ""
        reasoning = result[1] if len(result) > 1 else ""
        return str(answer or "").strip(), str(reasoning or "").strip()
    return str(result or "").strip(), ""


def apply_answer(job, answer, error, reasoning=""):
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

    if error:
        output_item.setdefault("errors", {})[question_field] = error
        return

    errors = output_item.get("errors")
    if isinstance(errors, dict):
        errors.pop(question_field, None)
        if not errors:
            output_item.pop("errors", None)


def load_question_run(args, specs=QUESTION_SPECS):
    questions_file = args.questions_file or args.sampled_questions
    active_specs = [spec for spec in specs if spec["name"] in args.question_types]
    prompt_paths = {
        spec["name"]: resolve_path(getattr(args, spec["prompt_arg"]), PROJECT_ROOT)
        for spec in active_specs
    }
    input_paths = {
        spec["name"]: resolve_path(questions_file or getattr(args, spec["input_arg"]), PROJECT_ROOT)
        for spec in active_specs
    }
    prompt_templates = {
        spec["name"]: read_text_file(prompt_paths[spec["name"]])
        for spec in active_specs
    }
    question_data = {
        spec["name"]: read_question_file(input_paths[spec["name"]])
        for spec in active_specs
    }
    return active_specs, prompt_paths, input_paths, prompt_templates, question_data, questions_file


def prepare_run(args, model_label, specs=QUESTION_SPECS):
    active_specs, prompt_paths, input_paths, prompt_templates, question_data, questions_file = load_question_run(args, specs)
    output_source = questions_file or (
        input_paths[active_specs[0]["name"]]
        if len(input_paths) == 1
        else None
    )
    output_path = resolve_output_path(args.output_file, model_label, output_source)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    jobs, results_by_image = build_jobs(
        question_data,
        prompt_templates,
        prompt_paths,
        active_specs,
        set(args.folder or []),
        args.image,
    )
    return jobs, results_by_image, output_path


def print_run_header(model_path, jobs, output_path, extra_lines=()):
    print(f"Model: {model_path}", flush=True)
    print(f"Question jobs: {len(jobs)}", flush=True)
    for label, value in extra_lines:
        print(f"{label}: {value}", flush=True)
    print(f"Output: {output_path}", flush=True)


def write_ordered_results(output_path, results_by_image):
    save_results(
        output_path,
        [reorder_output_item(item) for item in results_by_image.values()],
    )


def format_duration(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{seconds:02d}s"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def print_progress(completed, total, error_count, started_at):
    elapsed = time.monotonic() - started_at
    percent = (completed / total * 100) if total else 100.0
    avg = elapsed / completed if completed else 0.0
    remaining = max(total - completed, 0) * avg if completed else 0.0
    print(
        "Progress: "
        f"{completed}/{total} ({percent:.1f}%) | "
        f"errors={error_count} | "
        f"elapsed={format_duration(elapsed)} | "
        f"avg={avg:.1f}s/job | "
        f"eta={format_duration(remaining)}",
        flush=True,
    )


def run_jobs(jobs, results_by_image, output_path, ask_one):
    completed = 0
    error_count = 0
    started_at = time.monotonic()
    print_progress(completed, len(jobs), error_count, started_at)
    for job in jobs:
        image_path = job["image_path"]
        rel_path = relative_to_project(image_path)

        if not image_path.exists():
            answer = f"Error: Image not found: {image_path}"
            error = f"Image not found: {relative_to_project(image_path)}"
            reasoning = ""
        else:
            print(f"[{job['spec']['name']}] {rel_path} | {job['question_field']}", flush=True)
            try:
                answer, reasoning = split_model_result(ask_one(job))
                error = ""
            except Exception as exc:
                answer = f"Error: {exc}"
                error = traceback.format_exc()
                reasoning = ""
                print(error, flush=True)

        apply_answer(job, answer, error, reasoning)
        completed += 1
        error_count += int(bool(error))
        write_ordered_results(output_path, results_by_image)
        print(f"Completed {completed}/{len(jobs)}", flush=True)
        print_progress(completed, len(jobs), error_count, started_at)

    write_ordered_results(output_path, results_by_image)
    print(f"Finished: {completed} jobs, {error_count} errors", flush=True)
    print(f"Saved: {output_path}", flush=True)


def run_model_test(
    args,
    model_path,
    model_label,
    load_model,
    ask_model,
    extra_header=(),
    before_load=None,
    specs=QUESTION_SPECS,
):
    jobs, results_by_image, output_path = prepare_run(args, model_label, specs)
    print_run_header(model_path, jobs, output_path, extra_header)

    if not jobs:
        write_ordered_results(output_path, results_by_image)
        print("Finished: 0 jobs, 0 errors", flush=True)
        print(f"Saved: {output_path}", flush=True)
        return

    if before_load is not None:
        before_load()

    print("Loading model...", flush=True)
    model_objects = load_model(model_path, args)
    if not isinstance(model_objects, tuple):
        model_objects = (model_objects,)
    print("Model loaded.", flush=True)

    run_jobs(
        jobs,
        results_by_image,
        output_path,
        lambda job: ask_model(*model_objects, job["prompt"], job["image_path"], args),
    )

