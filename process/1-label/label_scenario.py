import os
import re
import json
import base64
import threading
import ctypes
from io import BytesIO
from pathlib import Path
from functools import cmp_to_key
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image


ROOT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ROOT_DIR.parent.parent
ENV_PATH = PROJECT_DIR / ".env"
PROMPT_PATH = PROJECT_DIR / "prompt" / "1-scenario.md"
IMAGE_DIR = PROJECT_DIR / "imgs"
OUTPUT_JSON = ROOT_DIR / "scenario_label_records.json"
ERROR_JSONL = ROOT_DIR / "scenario_label_errors.jsonl"


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".jfif", ".tif", ".tiff"}

VALID_LABELS = {
    "small_indoor_enclosures",
    "large_indoor_venues",
    "urban_outdoor",
    "natural_outdoor",
    "ambiguous",
}


TEST_IMAGE_NAMES = []

LIMIT = None
MAX_WORKERS = 10
REQUEST_TIMEOUT = 120
ENABLE_IMAGE_RESIZE = True
MAX_IMAGE_SIDE = 1024
JPEG_QUALITY = 85


write_lock = threading.Lock()


def windows_explorer_sorted(paths):
    """Use Windows logical ordering when available."""
    try:
        cmp_func = ctypes.windll.shlwapi.StrCmpLogicalW
        return sorted(paths, key=cmp_to_key(lambda a, b: cmp_func(a.name, b.name)))
    except Exception:
        def natural_key(p):
            return [
                int(x) if x.isdigit() else x.lower()
                for x in re.split(r"(\d+)", p.name)
            ]

        return sorted(paths, key=natural_key)


def load_env():
    if not ENV_PATH.exists():
        raise FileNotFoundError(f".env file not found: {ENV_PATH}")

    load_dotenv(dotenv_path=ENV_PATH)

    base_url = os.getenv("BASE_URL")
    api_key = os.getenv("API_KEY")
    model_name = os.getenv("MODEL_NAME", "gemini-3.1-pro-preview")

    if not base_url or not api_key:
        raise ValueError("Please set BASE_URL and API_KEY in .env")

    return base_url, api_key, model_name


def load_prompt() -> str:
    if not PROMPT_PATH.exists():
        raise FileNotFoundError(f"Prompt file not found: {PROMPT_PATH}")

    return PROMPT_PATH.read_text(encoding="utf-8")


def encode_image_to_data_url(image_path: Path) -> str:
    """Resize and encode an image as a JPEG data URL."""
    with Image.open(image_path) as img:
        img = img.convert("RGB")

        if ENABLE_IMAGE_RESIZE:
            w, h = img.size
            scale = min(MAX_IMAGE_SIDE / max(w, h), 1.0)
            new_w = max(1, int(w * scale))
            new_h = max(1, int(h * scale))

            if (new_w, new_h) != (w, h):
                img = img.resize((new_w, new_h))

        buffer = BytesIO()
        img.save(buffer, format="JPEG", quality=JPEG_QUALITY, optimize=True)
        b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return f"data:image/jpeg;base64,{b64}"


def get_image_paths() -> list[Path]:
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"Image folder not found: {IMAGE_DIR}")

    all_images = [
        p for p in IMAGE_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]

    if not all_images:
        raise FileNotFoundError(f"No images found in {IMAGE_DIR}")

    all_images = windows_explorer_sorted(all_images)

    if TEST_IMAGE_NAMES:
        name_to_path = {p.name: p for p in all_images}
        selected = []

        for name in TEST_IMAGE_NAMES:
            if name not in name_to_path:
                raise FileNotFoundError(f"Specified image not found: {IMAGE_DIR / name}")
            selected.append(name_to_path[name])

        return selected

    if LIMIT is not None:
        return all_images[:LIMIT]

    return all_images


def load_existing_results() -> dict[str, dict]:
    """Load valid completed records for resuming an interrupted run."""
    if not OUTPUT_JSON.exists():
        return {}

    try:
        data = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
    except Exception:
        return {}

    if not isinstance(data, list):
        return {}

    results = {}
    for item in data:
        if not isinstance(item, dict):
            continue

        image_id = str(item.get("id", "")).strip()
        scenario_type = str(item.get("scenario_type", "")).strip()

        if image_id and scenario_type in VALID_LABELS:
            results[image_id] = {
                "id": image_id,
                "scenario_type": scenario_type,
            }

    return results


def save_results_in_input_order(results_by_id: dict[str, dict], image_paths: list[Path]):
    """Write completed records in input order."""
    ordered_results = []

    for image_path in image_paths:
        image_id = image_path.stem
        if image_id in results_by_id:
            item = results_by_id[image_id]
            ordered_results.append({
                "id": item["id"],
                "scenario_type": item["scenario_type"],
            })

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(ordered_results, f, ensure_ascii=False, indent=2)


def clean_model_text(text: str) -> str:
    text = (text or "").strip()

    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()

    text = text.strip().strip('"').strip("'").strip()
    return text


def parse_scenario_type(content: str) -> str:
    """Accept a plain label or a JSON object containing a label."""
    text = clean_model_text(content)

    if text in VALID_LABELS:
        return text

    try:
        data = json.loads(text)
        if isinstance(data, dict):
            label = data.get("scenario_type") or data.get("label") or data.get("category")
            if label in VALID_LABELS:
                return label
    except json.JSONDecodeError:
        pass

    for label in VALID_LABELS:
        if label in text:
            return label

    raise ValueError(f"Invalid model output: {content!r}")


def append_error(image_id: str, image_path: Path, error: str):
    item = {
        "id": image_id,
        "image_path": str(image_path),
        "error": error,
    }

    with write_lock:
        with open(ERROR_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            f.flush()


def call_vlm(
    client: OpenAI,
    model_name: str,
    prompt: str,
    image_path: Path,
) -> str:
    image_data_url = encode_image_to_data_url(image_path)

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_data_url,
                        },
                    },
                ],
            }
        ],
        temperature=0,
        timeout=REQUEST_TIMEOUT,
    )

    return response.choices[0].message.content


def process_one(
    image_path: Path,
    prompt: str,
    done_ids: set[str],
    base_url: str,
    api_key: str,
    model_name: str,
):
    image_id = image_path.stem

    if image_id in done_ids:
        return {
            "status": "skip",
            "id": image_id,
            "scenario_type": None,
            "raw_output": None,
            "error": None,
        }

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
    )

    try:
        print(f"[SEND] {image_id}", flush=True)

        raw_output = call_vlm(
            client=client,
            model_name=model_name,
            prompt=prompt,
            image_path=image_path,
        )

        scenario_type = parse_scenario_type(raw_output)

        return {
            "status": "ok",
            "id": image_id,
            "scenario_type": scenario_type,
            "raw_output": raw_output,
            "error": None,
        }

    except Exception as e:
        error = str(e)
        append_error(image_id, image_path, error)

        return {
            "status": "error",
            "id": image_id,
            "scenario_type": None,
            "raw_output": None,
            "error": error,
        }


def main():
    base_url, api_key, model_name = load_env()
    prompt = load_prompt()
    image_paths = get_image_paths()

    results_by_id = load_existing_results()
    done_ids = set(results_by_id.keys())

    total = len(image_paths)
    already_done = sum(1 for p in image_paths if p.stem in done_ids)
    pending = total - already_done

    save_results_in_input_order(results_by_id, image_paths)

    print("=" * 80, flush=True)
    print(f"ROOT_DIR    : {ROOT_DIR}", flush=True)
    print(f"PROMPT      : {PROMPT_PATH}", flush=True)
    print(f"IMAGE_DIR   : {IMAGE_DIR}", flush=True)
    print(f"OUTPUT_JSON : {OUTPUT_JSON}", flush=True)
    print(f"MODEL_NAME  : {model_name}", flush=True)
    print(f"TOTAL       : {total}", flush=True)
    print(f"DONE        : {already_done}", flush=True)
    print(f"PENDING     : {pending}", flush=True)
    print("=" * 80, flush=True)

    finished = 0
    ok_count = 0
    skip_count = 0
    error_count = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(
                process_one,
                image_path,
                prompt,
                done_ids,
                base_url,
                api_key,
                model_name,
            ): image_path
            for image_path in image_paths
        }

        try:
            for future in as_completed(futures):
                info = future.result()
                finished += 1

                if info["status"] == "ok":
                    ok_count += 1

                    with write_lock:
                        results_by_id[info["id"]] = {
                            "id": info["id"],
                            "scenario_type": info["scenario_type"],
                        }
                        save_results_in_input_order(results_by_id, image_paths)

                    print(
                        f"[{finished}/{total}] [OK] {info['id']} -> {info['scenario_type']}",
                        flush=True,
                    )

                elif info["status"] == "skip":
                    skip_count += 1
                    print(
                        f"[{finished}/{total}] [SKIP] {info['id']} already done",
                        flush=True,
                    )

                else:
                    error_count += 1
                    print(
                        f"[{finished}/{total}] [ERROR] {info['id']} -> {info['error']}",
                        flush=True,
                    )

        except KeyboardInterrupt:
            print("\nInterrupted by user. Existing successful records have been saved.", flush=True)
            save_results_in_input_order(results_by_id, image_paths)
            raise

    save_results_in_input_order(results_by_id, image_paths)

    print("=" * 80, flush=True)
    print("Done.", flush=True)
    print(f"OK    : {ok_count}", flush=True)
    print(f"SKIP  : {skip_count}", flush=True)
    print(f"ERROR : {error_count}", flush=True)
    print(f"Output: {OUTPUT_JSON}", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()

