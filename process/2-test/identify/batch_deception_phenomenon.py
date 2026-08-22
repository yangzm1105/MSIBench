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

PROMPT_FILE = PROJECT_ROOT / "prompt" / "2-phenomenon.md"
IMAGES_DIR = PROJECT_ROOT / "imgs_with_scenario"
IMAGE_RECORDS_FILE = IMAGES_DIR / "scenario_label_records.json"
OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_PREFIX = "phenomenon"

DEFAULT_MODEL = "gemini-3.1-pro-preview-thinking"
SUPPORTED_MODELS = [
    "gpt-4o",
    "gpt-4o-mini",
    "gemini-3.1-pro-preview",
    "gpt-5.4",
    "gemini-3.1-pro-preview-thinking"
    "gemini-3.5-flash"
]
MAX_NEW_TOKENS = 2048
REQUEST_TIMEOUT = 80
DEFAULT_WORKERS = 8

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".jfif", ".tif", ".tiff"}
MAX_IMAGE_SIDE = 1024
JPEG_QUALITY = 85


shared.load_environment(PROJECT_ROOT / ".env")


def parse_args():
    parser = argparse.ArgumentParser(description="Run deceptive-phenomenon generation prompts.")
    parser.add_argument("--scenario", help="Only test one scenario_type from the image records.")
    parser.add_argument("--folder", help="Only test one subfolder when scanning images without records.")
    parser.add_argument("--input-folder", help="Test all images under this folder, including subfolders.")
    parser.add_argument("--image", help="Only test one image filename or image id.")
    parser.add_argument("--model-id", default=os.getenv("MODEL_NAME", DEFAULT_MODEL))
    parser.add_argument("--model", help="Alias for --model-id, kept for old commands.")
    parser.add_argument("--all-models", action="store_true", help="Run all built-in supported models.")
    parser.add_argument("--model-label")
    parser.add_argument("--prompt-file", default=str(PROMPT_FILE))
    parser.add_argument("--images-dir", default=str(IMAGES_DIR))
    parser.add_argument(
        "--records-file",
        default=str(IMAGE_RECORDS_FILE),
        help="Image record JSON with id, image_name, and scenario_type.",
    )
    parser.add_argument("--output-file", help="Output JSON filename or path. With --all-models, model label is appended.")
    parser.add_argument(
        "--exclude-output",
        help="Existing output JSON whose image ids should be skipped.",
    )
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


def get_image_tasks_from_records(images_dir, records_file, scenario_type=None, image_name=None):
    if not records_file.exists():
        raise FileNotFoundError(f"Image record JSON not found: {records_file}")

    data = json.loads(records_file.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list):
        raise ValueError("Image record JSON must be a list.")

    tasks = []
    for item in data:
        if not isinstance(item, dict):
            continue

        image_id = str(item.get("id") or "").strip()
        item_scenario = str(item.get("scenario_type") or "").strip()
        record_image_name = str(item.get("image_name") or "").strip()
        if not image_id or not item_scenario or not record_image_name:
            continue
        if scenario_type and item_scenario != scenario_type:
            continue
        if image_name and image_name not in {record_image_name, image_id}:
            continue

        image_path = images_dir / record_image_name
        if not image_path.is_file():
            raise FileNotFoundError(f"Image from records not found: {image_path}")
        if image_path.suffix.lower() not in IMAGE_EXTS:
            continue

        tasks.append(
            {
                "id": image_id,
                "scenario_type": item_scenario,
                "image_path": image_path,
            }
        )

    return tasks


def get_image_tasks_from_folder(images_dir, folder_name=None, image_name=None):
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
                "id": image_path.stem,
                "scenario_type": folder,
                "image_path": image_path,
            }
        )

    return tasks


def load_completed_ids(output_file):
    if not output_file:
        return set()

    output_path = resolve_path(output_file, OUTPUT_DIR)
    if not output_path.exists():
        raise FileNotFoundError(f"Exclude output JSON not found: {output_path}")

    data = json.loads(output_path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list):
        raise ValueError("Exclude output JSON must be a list.")

    completed_ids = set()
    for item in data:
        if not isinstance(item, dict):
            continue

        image_id = str(item.get("id") or "").strip()
        if image_id:
            completed_ids.add(image_id)
            continue

        image_path = str(item.get("image_path") or "").strip()
        if image_path:
            completed_ids.add(Path(image_path).stem)

    return completed_ids


def encode_image_to_data_url(image_path):
    return shared.encode_image(image_path, MAX_IMAGE_SIDE, JPEG_QUALITY)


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


def parse_phenomenon(answer):
    if answer.startswith("Error:"):
        return ""

    blocked_starts = (
        "let's check",
        "lets check",
        "check constraints",
        "constraints:",
        "reasoning:",
        "analysis:",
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
        if lowered.startswith(blocked_starts):
            continue
        if "constraint" in lowered and ("yes" in lowered or "check" in lowered):
            continue

        lines.append(line)

    return lines[-1] if lines else ""


def build_result(task, answer):
    phenomenon = parse_phenomenon(answer)
    image_path = task["image_path"]

    return {
        "id": task["id"],
        "image_path": relative_to_first(image_path, [PROJECT_ROOT]),
        "scenario_type": task["scenario_type"],
        "deception_phenomenon": phenomenon,
    }


def process_image(index, task, total, base_url, api_key, model_id, model_label, prompt_file, prompt, timeout):
    rel_path = relative_to_first(task["image_path"], [TEST_ROOT, PROJECT_ROOT])
    print(f"[{index}/{total}] [{model_label}] {rel_path}", flush=True)

    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url)
    try:
        answer = ask_model(client, model_id, prompt, task["image_path"], timeout)
        has_error = False
    except Exception as exc:
        answer = f"Error: {exc}"
        has_error = True
        print(f"[{index}/{total}] [{model_label}] ERROR {rel_path}: {exc}", flush=True)

    result = build_result(task, answer)
    return index, result, has_error


def run_model(model_id, model_label, image_tasks, base_url, api_key, args, prompt_file, prompt):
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
                prompt,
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
    images_dir = resolve_path(args.input_folder, Path.cwd()) if args.input_folder else resolve_path(args.images_dir, PROJECT_ROOT)
    prompt = prompt_file.read_text(encoding="utf-8").strip()
    records_file = resolve_path(args.records_file, PROJECT_ROOT)
    image_tasks = (
        get_image_tasks_from_folder(images_dir, args.folder, args.image)
        if args.input_folder or args.folder
        else get_image_tasks_from_records(images_dir, records_file, args.scenario, args.image)
    )
    completed_ids = load_completed_ids(args.exclude_output)
    if completed_ids:
        before_count = len(image_tasks)
        image_tasks = [
            task for task in image_tasks
            if str(task["id"]) not in completed_ids
        ]
        print(
            f"Excluded: {before_count - len(image_tasks)} images from {resolve_path(args.exclude_output, OUTPUT_DIR)}",
            flush=True,
        )

    models = SUPPORTED_MODELS if args.all_models else [args.model or args.model_id]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Prompt: {prompt_file}", flush=True)
    if not args.input_folder and not args.folder:
        print(f"Image records: {records_file}", flush=True)
    print(f"Images: {len(image_tasks)}", flush=True)
    print(f"Workers: {args.workers}", flush=True)

    for model_id in models:
        model_label = sanitize_name(args.model_label) if args.model_label and len(models) == 1 else sanitize_name(model_id)
        print(f"Model: {model_id}", flush=True)
        run_model(model_id, model_label, image_tasks, base_url, api_key, args, prompt_file, prompt)


if __name__ == "__main__":
    main()

