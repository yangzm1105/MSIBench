import os
import json
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent.parent
IMG_DIR = PROJECT_DIR / "imgs"
JSON_PATH = BASE_DIR / "scenario_label_records.json"

CATEGORIES = {
    "small_indoor_enclosures",
    "large_indoor_venues",
    "urban_outdoor",
    "natural_outdoor",
    "ambiguous",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".jfif", ".tif", ".tiff"}

MOVE_FILES = False


def load_records(json_path: Path):
    with json_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_image_index(img_dir: Path):
    """Index the first image found for each filename stem."""
    index = {}
    for p in img_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            stem = p.stem
            if stem not in index:
                index[stem] = p
    return index


def ensure_category_dirs(base_dir: Path):
    for cat in CATEGORIES:
        (base_dir / cat).mkdir(parents=True, exist_ok=True)


def copy_or_move_file(src: Path, dst: Path, move: bool = False):
    if move:
        shutil.move(str(src), str(dst))
    else:
        shutil.copy2(str(src), str(dst))


def main():
    if not JSON_PATH.exists():
        print(f"[ERROR] JSON file not found: {JSON_PATH}")
        return

    if not IMG_DIR.exists():
        print(f"[ERROR] Image directory not found: {IMG_DIR}")
        return

    ensure_category_dirs(BASE_DIR)
    records = load_records(JSON_PATH)
    image_index = build_image_index(IMG_DIR)

    total = 0
    success = 0
    missing = 0
    invalid_category = 0

    for item in records:
        total += 1

        img_id = str(item.get("id", "")).strip()
        scenario_type = str(item.get("scenario_type", "")).strip()

        if not img_id or not scenario_type:
            print(f"[SKIP] Missing id or scenario_type: {item}")
            continue

        if scenario_type not in CATEGORIES:
            invalid_category += 1
            print(f"[SKIP] Invalid category: id={img_id}, scenario_type={scenario_type}")
            continue

        src_path = image_index.get(img_id)
        if src_path is None:
            missing += 1
            print(f"[MISS] No matching image found: {img_id}")
            continue

        target_dir = BASE_DIR / scenario_type
        dst_path = target_dir / src_path.name

        if dst_path.exists():
            print(f"[SKIP] Destination already exists: {dst_path}")
            continue

        copy_or_move_file(src_path, dst_path, move=MOVE_FILES)
        success += 1
        print(f"[OK] {src_path.name} -> {scenario_type}")

    print("\n===== Completed =====")
    print(f"Total records: {total}")
    print(f"Successfully processed: {success}")
    print(f"Images not found: {missing}")
    print(f"Invalid categories: {invalid_category}")
    print(f"Mode: {'move' if MOVE_FILES else 'copy'}")


if __name__ == "__main__":
    main()
