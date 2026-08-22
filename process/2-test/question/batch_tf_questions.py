import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path



ROOT_DIR = Path(__file__).resolve().parent
TEST_ROOT = ROOT_DIR.parent
PROJECT_ROOT = TEST_ROOT.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import utils as shared

PROMPT_FILE = PROJECT_ROOT / "prompt" / "4-tf-question-with-answer.md"
IMAGES_DIR = PROJECT_ROOT / "scenario_test"
ANALYSIS_OUTPUT_DIR = TEST_ROOT / "identify" / "outputs"
OUTPUT_DIR = TEST_ROOT / "question" / "outputs"
OUTPUT_PREFIX = "TF_questions"
ANALYSIS_PREFIX = "analysis"

DEFAULT_MODEL = "gemini-3.1-pro-preview-thinking"
SUPPORTED_MODELS = [
    "gemini-3.1-pro-preview",
    "gpt-5.4",
]
MAX_NEW_TOKENS = 2048
REQUEST_TIMEOUT = 100
DEFAULT_WORKERS = 9

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".jfif", ".tif", ".tiff"}
MAX_IMAGE_SIDE = 1024
JPEG_QUALITY = 85


shared.load_environment(PROJECT_ROOT / ".env")


def parse_args():
    parser = argparse.ArgumentParser(description="Run True/False question generation prompts.")
    parser.add_argument("--folder", help="Only test one folder in test_imgs/.")
    parser.add_argument("--input-folder", help="Test all images under this folder, including subfolders.")
    parser.add_argument("--image", help="Only test one image filename.")
    parser.add_argument("--model-id", default=os.getenv("MODEL_NAME", DEFAULT_MODEL))
    parser.add_argument("--model", help="Alias for --model-id, kept for old commands.")
    parser.add_argument("--all-models", action="store_true", help="Run all built-in supported models.")
    parser.add_argument("--model-label")
    parser.add_argument("--prompt-file", default=str(PROMPT_FILE))
    parser.add_argument("--analysis-results", help="JSON output from batch_deception_analysis.py.")
    parser.add_argument("--images-dir", default=str(IMAGES_DIR))
    parser.add_argument("--output-file", help="Output JSON filename or path. With --all-models, model label is appended.")
    parser.add_argument("--timeout", type=float, default=REQUEST_TIMEOUT)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    return parser.parse_args()


def require_env():
    return shared.api_credentials()


def sanitize_name(text):
    return shared.sanitize_name(text)


def resolve_path(path_text, base_dir):
    path = Path(path_text)
    if path.is_absolute():
        return path
    return base_dir / path


def relative_to_first(path, roots):
    return shared.safe_relative_path(path, roots)


def resolve_output_path(output_file, output_prefix, model_label, multi_model):
    if not output_file:
        return OUTPUT_DIR / f"{output_prefix}_{model_label}.json"

    output_path = resolve_path(output_file, OUTPUT_DIR)
    if multi_model:
        output_path = output_path.with_name(f"{output_path.stem}_{model_label}{output_path.suffix or '.json'}")
    elif not output_path.suffix:
        output_path = output_path.with_suffix(".json")

    return output_path


def get_image_tasks(images_dir, folder_name=None, image_name=None):
    tasks = []
    search_root = images_dir / folder_name if folder_name else images_dir

    if not search_root.exists():
        raise FileNotFoundError(f"Image path not found: {search_root}")

    image_paths = [
        path for path in search_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    ]

    for image_path in sorted(image_paths, key=lambda path: path.relative_to(images_dir).as_posix()):
        if image_name and image_path.name != image_name:
            continue

        rel_path = image_path.relative_to(images_dir)
        folder = rel_path.parts[0] if len(rel_path.parts) > 1 else ""

        tasks.append(
            {
                "folder": folder,
                "image_id": image_path.name,
                "image_path": image_path,
                "properties": {},
            }
        )

    return tasks


def get_deceptive_phenomenon(item, nested_analysis):
    return (
        item.get("deception_phenomenon")
        or item.get("deceptive_phenomenon")
        or item.get("deceptive_object")
        or nested_analysis.get("deception_phenomenon")
        or nested_analysis.get("deceptive_phenomenon")
        or nested_analysis.get("deceptive_object")
        or ""
    )


def get_analysis_text(item, nested_analysis):
    analysis_value = item.get("analysis")
    if isinstance(analysis_value, str):
        return analysis_value
    return nested_analysis.get("analysis", "")


def get_image_tasks_from_analysis_results(analysis_results_path, images_dir, image_name=None):
    data = json.loads(analysis_results_path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list):
        raise ValueError("Analysis results JSON must be a list.")

    tasks = []
    for item in data:
        if not isinstance(item, dict):
            continue

        nested_analysis = item.get("analysis") if isinstance(item.get("analysis"), dict) else {}
        deceptive_phenomenon = get_deceptive_phenomenon(item, nested_analysis)
        analysis_text = get_analysis_text(item, nested_analysis)
        if not deceptive_phenomenon or not analysis_text:
            continue

        image_path_text = str(item.get("image_path") or "").strip()
        image_id = str(item.get("image_id") or item.get("id") or "").strip()
        folder = str(item.get("folder") or "").strip()
        scenario_type = str(item.get("scenario_type") or folder).strip()

        if image_path_text:
            image_path = resolve_path(image_path_text, PROJECT_ROOT)
        elif image_id:
            image_path = images_dir / folder / image_id if folder else images_dir / image_id
        else:
            continue

        if image_name and image_name not in {image_path.name, image_path.stem, image_id}:
            continue
        if not image_path.is_file():
            raise FileNotFoundError(f"Image from analysis results not found: {image_path}")
        if image_path.suffix.lower() not in IMAGE_EXTS:
            continue

        tasks.append(
            {
                "id": str(item.get("id") or Path(image_id).stem or image_path.stem),
                "scenario_type": scenario_type,
                "folder": folder,
                "image_id": image_id or image_path.name,
                "image_path": image_path,
                "analysis_result": {
                    "deceptive_phenomenon": deceptive_phenomenon,
                    "analysis": analysis_text,
                },
                "properties": {},
            }
        )

    return tasks


def load_analysis_results(analysis_results_path):
    data = json.loads(analysis_results_path.read_text(encoding="utf-8-sig"))
    analysis_results = {}

    for item in data:
        nested_analysis = item.get("analysis") if isinstance(item.get("analysis"), dict) else {}
        analysis_text = get_analysis_text(item, nested_analysis)
        deceptive_phenomenon = get_deceptive_phenomenon(item, nested_analysis)

        if not deceptive_phenomenon or not analysis_text:
            continue

        result = {
            "deceptive_phenomenon": deceptive_phenomenon,
            "analysis": analysis_text,
        }
        folder = item.get("folder")
        image_id = item.get("image_id")
        image_path = item.get("image_path")
        item_id = item.get("id")
        keys = [
            (folder, image_id, image_path),
            (folder, image_id, None),
            (folder, None, image_path),
            (None, item_id, image_path),
            (None, item_id, None),
        ]
        if image_path:
            keys.append((None, Path(str(image_path)).name, image_path))
            keys.append((None, Path(str(image_path)).name, None))

        for key in keys:
            analysis_results[key] = result

    return analysis_results


def find_analysis_result(task, analysis_results):
    if task.get("analysis_result"):
        return task["analysis_result"]

    rel_path = relative_to_first(task["image_path"], [TEST_ROOT, PROJECT_ROOT])
    task_id = task.get("id")
    candidates = [
        (task["folder"], task["image_id"], rel_path),
        (task["folder"], task["image_id"], None),
        (task["folder"], None, rel_path),
        (None, task_id, rel_path),
        (None, task_id, None),
        (None, task["image_id"], rel_path),
        (None, task["image_id"], None),
    ]

    for candidate in candidates:
        if candidate in analysis_results:
            return analysis_results[candidate]

    for folder, image_id, image_path in analysis_results:
        if folder == task["folder"] and (image_id == task["image_id"] or image_path == rel_path):
            return analysis_results[(folder, image_id, image_path)]

    raise KeyError(f"Missing analysis result for {rel_path}")


def count_analysis_matches(image_tasks, analysis_results):
    matched = 0
    for task in image_tasks:
        try:
            find_analysis_result(task, analysis_results)
        except KeyError:
            continue
        matched += 1
    return matched


def encode_image_to_data_url(image_path):
    return shared.encode_image(image_path, MAX_IMAGE_SIDE, JPEG_QUALITY)


def build_prompt(prompt_template, analysis_result):
    return (
        prompt_template
        .replace("{deception_phenomenon}", analysis_result["deceptive_phenomenon"])
        .replace("{analysis}", analysis_result["analysis"])
    )


def ask_model(client, model_id, prompt, image_path, timeout):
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
        temperature=0.4,
        max_tokens=MAX_NEW_TOKENS,
        extra_body={"max_new_tokens": MAX_NEW_TOKENS},
        timeout=timeout,
    )
    return response.choices[0].message.content.strip()


def save_results(output_path, results):
    shared.write_json(output_path, results)


def normalize_tf_answer(text):
    return shared.normalize_tf_answer(text)


def parse_questions(answer):
    if answer.startswith("Error:"):
        return "", "", "", ""

    blocked_starts = (
        "vanilla:",
        "vanilla question:",
        "vanilla answer:",
        "adv:",
        "adversarial:",
        "adversarial question:",
        "adversarial answer:",
        "question:",
        "answer:",
        "output:",
        "final:",
    )
    lines = []

    for line in answer.splitlines():
        line = line.strip()
        if not line:
            continue

        lowered = line.lower()
        for prefix in blocked_starts:
            if lowered.startswith(prefix):
                line = line[len(prefix):].strip()
                break

        if line:
            lines.append(line)

    vanilla_question = lines[0] if len(lines) >= 1 else ""
    vanilla_answer = normalize_tf_answer(lines[1]) if len(lines) >= 2 else ""
    adv_question = lines[2] if len(lines) >= 3 else ""
    adv_answer = normalize_tf_answer(lines[3]) if len(lines) >= 4 else ""
    return vanilla_question, vanilla_answer, adv_question, adv_answer


def build_result(task, model_id, model_label, prompt_file, analysis_result, answer, error=""):
    vanilla_question, vanilla_answer, adv_question, adv_answer = parse_questions(answer)
    image_path = task["image_path"]
    if task.get("id") or task.get("scenario_type"):
        result = {
            "id": task.get("id") or image_path.stem,
            "image_path": relative_to_first(image_path, [PROJECT_ROOT]),
            "scenario_type": task.get("scenario_type") or task.get("folder") or "",
            "deception_phenomenon": analysis_result["deceptive_phenomenon"],
            "analysis": analysis_result["analysis"],
            "vanilla_tf_question": vanilla_question,
            "vanilla_tf_answer": vanilla_answer,
            "adv_tf_question": adv_question,
            "adv_tf_answer": adv_answer,
        }
        if error:
            result["error"] = error
        return result

    result = {
        "folder": task["folder"],
        "image_id": task["image_id"],
        "image_path": relative_to_first(image_path, [TEST_ROOT, PROJECT_ROOT]),
        "model_info": {
            "model_id": model_id,
            "model_label": model_label,
            "max_new_tokens": MAX_NEW_TOKENS,
        },
        "prompt_file": prompt_file.relative_to(PROJECT_ROOT).as_posix(),
        "deceptive_phenomenon": analysis_result["deceptive_phenomenon"],
        "analysis": analysis_result["analysis"],
        "vanilla_tf_question": vanilla_question,
        "vanilla_tf_answer": vanilla_answer,
        "adv_tf_question": adv_question,
        "adv_tf_answer": adv_answer,
    }

    if error:
        result["error"] = error

    return result


def process_image(index, task, total, base_url, api_key, model_id, model_label, prompt_file, prompt_template, analysis_results, timeout):
    rel_path = relative_to_first(task["image_path"], [TEST_ROOT, PROJECT_ROOT])
    print(f"[{index}/{total}] [{model_label}] {rel_path}", flush=True)

    analysis_result = {"deceptive_phenomenon": "", "analysis": ""}
    error = ""

    try:
        analysis_result = find_analysis_result(task, analysis_results)
    except Exception as exc:
        answer = f"Error: {exc}"
        error = str(exc)
        has_error = True
    else:
        prompt = build_prompt(prompt_template, analysis_result)
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=base_url)
        try:
            answer = ask_model(client, model_id, prompt, task["image_path"], timeout)
            has_error = False
        except Exception as exc:
            answer = f"Error: {exc}"
            error = str(exc)
            has_error = True

    result = build_result(task, model_id, model_label, prompt_file, analysis_result, answer, error)
    return index, result, has_error


def run_model(model_id, model_label, image_tasks, base_url, api_key, args, prompt_file, prompt_template, analysis_results):
    output_path = resolve_output_path(args.output_file, OUTPUT_PREFIX, model_label, args.all_models)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_by_index = {}
    error_count = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                process_image,
                index,
                task,
                len(image_tasks),
                base_url,
                api_key,
                model_id,
                model_label,
                prompt_file,
                prompt_template,
                analysis_results,
                args.timeout,
            )
            for index, task in enumerate(image_tasks, start=1)
        ]

        for future in as_completed(futures):
            index, result, has_error = future.result()
            results_by_index[index] = result
            error_count += int(has_error)

            ordered_results = [
                results_by_index[i]
                for i in sorted(results_by_index)
            ]
            save_results(output_path, ordered_results)

    print(f"Finished {model_id}: {len(results_by_index)} images, {error_count} errors", flush=True)
    print(f"Saved: {output_path}", flush=True)


def main():
    args = parse_args()
    base_url, api_key = require_env()

    prompt_file = resolve_path(args.prompt_file, PROJECT_ROOT)
    images_dir = resolve_path(args.input_folder, Path.cwd()) if args.input_folder else resolve_path(args.images_dir, TEST_ROOT)
    prompt_template = prompt_file.read_text(encoding="utf-8").strip()

    models = SUPPORTED_MODELS if args.all_models else [args.model or args.model_id]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Prompt: {prompt_file}", flush=True)
    print(f"Workers: {args.workers}", flush=True)

    for model_id in models:
        model_label = sanitize_name(args.model_label) if args.model_label and len(models) == 1 else sanitize_name(model_id)
        analysis_results_path = (
            resolve_path(args.analysis_results, PROJECT_ROOT)
            if args.analysis_results
            else ANALYSIS_OUTPUT_DIR / f"{ANALYSIS_PREFIX}_{model_label}.json"
        )
        analysis_results = load_analysis_results(analysis_results_path)
        image_tasks = (
            get_image_tasks(images_dir, args.folder, args.image)
            if args.input_folder or args.folder
            else get_image_tasks_from_analysis_results(analysis_results_path, images_dir, args.image)
        )
        matched_count = count_analysis_matches(image_tasks, analysis_results)
        if image_tasks and matched_count == 0:
            raise ValueError(
                f"No images matched analysis results from {analysis_results_path}. "
                "Use --analysis-results with the JSON generated for this image folder."
            )

        print(f"Model: {model_id}", flush=True)
        print(f"Analysis results: {analysis_results_path}", flush=True)
        print(f"Images: {len(image_tasks)}", flush=True)
        if matched_count < len(image_tasks):
            print(f"Warning: {len(image_tasks) - matched_count} images have no analysis result", flush=True)
        run_model(model_id, model_label, image_tasks, base_url, api_key, args, prompt_file, prompt_template, analysis_results)


if __name__ == "__main__":
    main()

