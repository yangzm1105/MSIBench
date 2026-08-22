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

PROMPT_FILE = PROJECT_ROOT / "prompt" /  "3-analysis.md"
IMAGES_DIR = PROJECT_ROOT / "scenario_test"
OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_PREFIX = "analysis"
PHENOMENON_PREFIX = "phenomenon"

DEFAULT_MODEL = "gemini-3.1-pro-preview-thinking"
SUPPORTED_MODELS = [
    "gemini-3.1-pro-preview",
    "gpt-5.4",
    "gemini-3.1-pro-preview-thinking"
]
MAX_NEW_TOKENS = 8192
REQUEST_TIMEOUT = 150
DEFAULT_WORKERS = 8

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".jfif", ".tif", ".tiff"}
MAX_IMAGE_SIDE = 1024
JPEG_QUALITY = 85


shared.load_environment(PROJECT_ROOT / ".env")


def parse_args():
    parser = argparse.ArgumentParser(description="Run deceptive reality-and-formation analysis prompts.")
    parser.add_argument("--folder", help="Only test one folder in test_imgs/.")
    parser.add_argument("--input-folder", help="Test all images under this folder, including subfolders.")
    parser.add_argument("--image", help="Only test one image filename.")
    parser.add_argument("--model-id", default=os.getenv("MODEL_NAME", DEFAULT_MODEL))
    parser.add_argument("--model", help="Alias for --model-id, kept for old commands.")
    parser.add_argument("--all-models", action="store_true", help="Run all built-in supported models.")
    parser.add_argument("--model-label")
    parser.add_argument("--prompt-file", default=str(PROMPT_FILE))
    parser.add_argument("--phenomenon-file", help="JSON output from batch_deception_phenomenon.py.")
    parser.add_argument(
        "--reviewed-question-file",
        help=(
            "Reviewed question JSON to re-analyze in place. "
            "The output keeps every original field and overwrites only analysis."
        ),
    )
    parser.add_argument(
        "--only-incomplete-analysis",
        action="store_true",
        help="With --reviewed-question-file, only re-analyze records whose analysis does not end with '.'.",
    )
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


def resolve_output_path(output_file, output_prefix, model_label, multi_model, base_dir=OUTPUT_DIR):
    if not output_file:
        return OUTPUT_DIR / f"{output_prefix}_{model_label}.json"

    output_path = resolve_path(output_file, base_dir)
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


def get_phenomenon_text(item):
    analysis = item.get("analysis") or {}
    return (
        item.get("deception_phenomenon")
        or item.get("deceptive_phenomenon")
        or item.get("deceptive_object")
        or analysis.get("deceptive_phenomenon")
        or analysis.get("deceptive_object")
        or ""
    )


def get_image_tasks_from_phenomenon_file(phenomenon_path, images_dir, image_name=None):
    data = json.loads(phenomenon_path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list):
        raise ValueError("Phenomenon JSON must be a list.")

    tasks = []
    for item in data:
        if not isinstance(item, dict):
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
            raise FileNotFoundError(f"Image from phenomenon JSON not found: {image_path}")
        if image_path.suffix.lower() not in IMAGE_EXTS:
            continue

        tasks.append(
            {
                "id": str(item.get("id") or Path(image_id).stem or image_path.stem),
                "scenario_type": scenario_type,
                "folder": folder,
                "image_id": image_id or image_path.name,
                "image_path": image_path,
                "deception_phenomenon": get_phenomenon_text(item),
                "properties": {},
            }
        )

    return tasks


def reviewed_output_path(input_path, output_file, model_label, multi_model):
    if output_file:
        return resolve_output_path(output_file, input_path.stem, model_label, multi_model, Path.cwd())
    suffix = f"_reanalyzed_{model_label}" if multi_model else "_reanalyzed"
    return input_path.with_name(f"{input_path.stem}{suffix}.json")


def analysis_is_complete(item):
    return str(item.get("analysis") or "").rstrip().endswith(".")


def get_image_tasks_from_reviewed_question_file(question_path, image_name=None, only_incomplete_analysis=False):
    data = json.loads(question_path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list):
        raise ValueError("Reviewed question JSON must be a list.")

    tasks = []
    for index, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            continue
        if only_incomplete_analysis and analysis_is_complete(item):
            continue

        image_path_text = str(item.get("image_path") or "").strip()
        image_id = str(item.get("image_id") or item.get("id") or "").strip()
        if not image_path_text and not image_id:
            continue

        if image_path_text:
            image_path = resolve_path(image_path_text, PROJECT_ROOT)
        else:
            image_path = PROJECT_ROOT / "imgs_with_scenario" / image_id

        if image_name and image_name not in {image_path.name, image_path.stem, image_id}:
            continue
        if not image_path.is_file():
            raise FileNotFoundError(f"Image from reviewed question JSON not found: {image_path}")
        if image_path.suffix.lower() not in IMAGE_EXTS:
            continue

        tasks.append(
            {
                "id": str(item.get("id") or Path(image_id).stem or image_path.stem),
                "scenario_type": str(item.get("scenario_type") or "").strip(),
                "folder": str(item.get("folder") or "").strip(),
                "image_id": image_id or image_path.name,
                "image_path": image_path,
                "deception_phenomenon": get_phenomenon_text(item),
                "properties": {},
                "source_index": index,
                "source_record": item,
            }
        )

    return tasks


def encode_image_to_data_url(image_path):
    return shared.encode_image(image_path, MAX_IMAGE_SIDE, JPEG_QUALITY)


def load_phenomena(phenomenon_path):
    data = json.loads(phenomenon_path.read_text(encoding="utf-8-sig"))
    phenomena = {}

    for item in data:
        phenomenon = get_phenomenon_text(item)
        if not phenomenon:
            continue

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
            phenomena[key] = phenomenon

    return phenomena


def find_phenomenon(task, phenomena):
    if task.get("deception_phenomenon"):
        return task["deception_phenomenon"]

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
        if candidate in phenomena:
            return phenomena[candidate]

    for folder, image_id, image_path in phenomena:
        if folder == task["folder"] and (image_id == task["image_id"] or image_path == rel_path):
            return phenomena[(folder, image_id, image_path)]

    raise KeyError(f"Missing deceptive phenomenon for {rel_path}")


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


def parse_analysis(answer):
    if answer.startswith("Error:"):
        return ""

    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    return lines[0] if lines else ""


def build_result(task, model_id, model_label, prompt_file, deceptive_phenomenon, answer):
    reality_and_formation = parse_analysis(answer)
    image_path = task["image_path"]

    if task.get("id") or task.get("scenario_type"):
        return {
            "id": task.get("id") or image_path.stem,
            "image_path": relative_to_first(image_path, [PROJECT_ROOT]),
            "scenario_type": task.get("scenario_type") or task.get("folder") or "",
            "deception_phenomenon": deceptive_phenomenon,
            "analysis": reality_and_formation,
        }

    return {
        "folder": task["folder"],
        "image_id": task["image_id"],
        "image_path": relative_to_first(image_path, [TEST_ROOT, PROJECT_ROOT]),
        "model_info": {
            "model_id": model_id,
            "model_label": model_label,
            "max_new_tokens": MAX_NEW_TOKENS,
        },
        "prompt_file": prompt_file.relative_to(PROJECT_ROOT).as_posix(),
        "deceptive_phenomenon": deceptive_phenomenon,
        "analysis": reality_and_formation,
    }


def build_reviewed_question_result(task, answer, error=""):
    row = dict(task["source_record"])
    row["source_index"] = task.get("source_index")
    if error:
        print(f"  Error for {task.get('id') or task.get('image_id')}: {error}", flush=True)
        row["analysis"] = f"Error: {error}"
    else:
        row["analysis"] = parse_analysis(answer)
    return row


def process_image(index, task, total, base_url, api_key, model_id, model_label, prompt_file, prompt_template, phenomena, timeout):
    rel_path = relative_to_first(task["image_path"], [TEST_ROOT, PROJECT_ROOT])
    print(f"[{index}/{total}] [{model_label}] {rel_path}", flush=True)

    try:
        deceptive_phenomenon = find_phenomenon(task, phenomena)
        prompt = prompt_template.replace("{deception_phenomenon}", deceptive_phenomenon)
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=base_url)
        answer = ask_model(client, model_id, prompt, task["image_path"], timeout)
        has_error = False
    except Exception as exc:
        deceptive_phenomenon = ""
        answer = f"Error: {exc}"
        has_error = True

    result = build_result(task, model_id, model_label, prompt_file, deceptive_phenomenon, answer)
    return index, result, has_error


def process_reviewed_question(index, task, total, base_url, api_key, model_id, model_label, prompt_file, prompt_template, timeout):
    rel_path = relative_to_first(task["image_path"], [TEST_ROOT, PROJECT_ROOT])
    print(f"[{index}/{total}] [{model_label}] {rel_path}", flush=True)

    try:
        deceptive_phenomenon = task.get("deception_phenomenon") or ""
        if not deceptive_phenomenon:
            raise ValueError("Missing deception_phenomenon.")
        prompt = prompt_template.replace("{deception_phenomenon}", deceptive_phenomenon)
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=base_url)
        answer = ask_model(client, model_id, prompt, task["image_path"], timeout)
        result = build_reviewed_question_result(task, answer)
        has_error = False
    except Exception as exc:
        result = build_reviewed_question_result(task, "", str(exc))
        has_error = True

    return index, result, has_error


def run_model(model_id, model_label, image_tasks, base_url, api_key, args, prompt_file, prompt_template, phenomena):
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
                phenomena,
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


def run_reviewed_question_model(model_id, model_label, image_tasks, base_url, api_key, args, prompt_file, prompt_template, input_path):
    output_path = reviewed_output_path(input_path, args.output_file, model_label, args.all_models)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if args.only_incomplete_analysis:
        source_records = json.loads(input_path.read_text(encoding="utf-8-sig"))
        if not isinstance(source_records, list):
            raise ValueError("Reviewed question JSON must be a list.")
        results_by_index = {index: record for index, record in enumerate(source_records, start=1)}
    else:
        results_by_index = {}
    error_count = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                process_reviewed_question,
                index,
                task,
                len(image_tasks),
                base_url,
                api_key,
                model_id,
                model_label,
                prompt_file,
                prompt_template,
                args.timeout,
            )
            for index, task in enumerate(image_tasks, start=1)
        ]

        for future in as_completed(futures):
            index, result, has_error = future.result()
            result_index = result.get("source_index") if args.only_incomplete_analysis else index
            results_by_index[result_index] = result
            error_count += int(has_error)

            ordered_results = [
                {key: value for key, value in results_by_index[i].items() if key not in {"source_index", "source_record"}}
                for i in sorted(results_by_index)
            ]
            save_results(output_path, ordered_results)

    print(f"Finished {model_id}: {len(results_by_index)} reviewed questions, {error_count} errors", flush=True)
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

    reviewed_question_path = resolve_path(args.reviewed_question_file, PROJECT_ROOT) if args.reviewed_question_file else None

    for model_id in models:
        model_label = sanitize_name(args.model_label) if args.model_label and len(models) == 1 else sanitize_name(model_id)
        if reviewed_question_path:
            image_tasks = get_image_tasks_from_reviewed_question_file(
                reviewed_question_path,
                args.image,
                args.only_incomplete_analysis,
            )
            print(f"Model: {model_id}", flush=True)
            print(f"Reviewed questions: {reviewed_question_path}", flush=True)
            print(f"Images: {len(image_tasks)}", flush=True)
            run_reviewed_question_model(
                model_id,
                model_label,
                image_tasks,
                base_url,
                api_key,
                args,
                prompt_file,
                prompt_template,
                reviewed_question_path,
            )
            continue

        phenomenon_path = (
            resolve_path(args.phenomenon_file, PROJECT_ROOT)
            if args.phenomenon_file
            else OUTPUT_DIR / f"{PHENOMENON_PREFIX}_{model_label}.json"
        )
        phenomena = load_phenomena(phenomenon_path)
        image_tasks = (
            get_image_tasks(images_dir, args.folder, args.image)
            if args.input_folder or args.folder
            else get_image_tasks_from_phenomenon_file(phenomenon_path, images_dir, args.image)
        )

        print(f"Model: {model_id}", flush=True)
        print(f"Phenomenon: {phenomenon_path}", flush=True)
        print(f"Images: {len(image_tasks)}", flush=True)
        run_model(model_id, model_label, image_tasks, base_url, api_key, args, prompt_file, prompt_template, phenomena)


if __name__ == "__main__":
    main()

