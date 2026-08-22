import json
import random
import shutil
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ROOT_DIR.parent.parent

LABEL_JSON = ROOT_DIR / "scenario_label_records.json"
OUT_DIR = ROOT_DIR / "test"

CATEGORIES = [
    "urban_outdoor",
    "small_indoor_enclosures",
    "natural_outdoor",
    "large_indoor_venues",
]

IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".jfif", ".tif", ".tiff"]

TARGET_TOTAL = 180
SEED = 42


def load_records():
    with LABEL_JSON.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def build_image_index(img_root: Path):
    index = {}
    for cat in CATEGORIES:
        cat_dir = img_root / cat
        if not cat_dir.exists():
            continue
        for p in cat_dir.iterdir():
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                index[p.stem] = p
    return index


def allocate_counts(records, target_total):
    """Allocate proportionally, preserving nonempty categories."""
    counts = {cat: 0 for cat in CATEGORIES}
    for r in records:
        st = r.get("scenario_type")
        if st in counts:
            counts[st] += 1

    total_available = sum(counts.values())
    if total_available == 0:
        raise ValueError("The JSON file contains no records in the four target categories.")

    raw = {
        cat: target_total * counts[cat] / total_available
        for cat in CATEGORIES
    }

    allocated = {cat: int(raw[cat]) for cat in CATEGORIES}

    for cat in CATEGORIES:
        if counts[cat] > 0 and allocated[cat] == 0:
            allocated[cat] = 1

    current_sum = sum(allocated.values())

    remainders = sorted(
        CATEGORIES,
        key=lambda c: raw[c] - int(raw[c]),
        reverse=True
    )

    i = 0
    while current_sum < target_total:
        cat = remainders[i % len(remainders)]
        if allocated[cat] < counts[cat]:
            allocated[cat] += 1
            current_sum += 1
        i += 1

    while current_sum > target_total:
        cat = max(CATEGORIES, key=lambda c: allocated[c])
        if allocated[cat] > 1:
            allocated[cat] -= 1
            current_sum -= 1
        else:
            break

    return allocated, counts


def main():
    rng = random.Random(SEED)

    if not LABEL_JSON.exists():
        raise FileNotFoundError(f"Label file not found: {LABEL_JSON}")

    records = load_records()
    image_index = build_image_index(ROOT_DIR)

    filtered = [r for r in records if r.get("scenario_type") in CATEGORIES]

    allocated, available_counts = allocate_counts(filtered, TARGET_TOTAL)

    print("Available records by category:")
    for cat in CATEGORIES:
        print(f"  {cat}: {available_counts[cat]}")

    print("\nPlanned samples by category:")
    for cat in CATEGORIES:
        print(f"  {cat}: {allocated[cat]}")
    print(f"  total: {sum(allocated.values())}")

    OUT_DIR.mkdir(exist_ok=True)
    for cat in CATEGORIES:
        (OUT_DIR / cat).mkdir(exist_ok=True)

    sampled_records = []

    for cat in CATEGORIES:
        cat_records = [r for r in filtered if r["scenario_type"] == cat]

        if len(cat_records) < allocated[cat]:
            raise ValueError(
                f"Insufficient records for {cat}: only {len(cat_records)} available."
            )

        chosen = rng.sample(cat_records, allocated[cat])

        for item in chosen:
            img_id = item["id"]
            src = image_index.get(img_id)

            if src is None:
                print(f"[WARN] Image file not found; skipping: {img_id}")
                continue

            dst = OUT_DIR / cat / src.name
            shutil.copy2(src, dst)

            sampled_records.append({
                "id": img_id,
                "scenario_type": cat
            })

    rng.shuffle(sampled_records)

    out_json = OUT_DIR / "scenario_label_records_test.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(sampled_records, f, ensure_ascii=False, indent=2)

    stats_path = OUT_DIR / "stats.txt"
    with stats_path.open("w", encoding="utf-8") as f:
        f.write(f"total: {len(sampled_records)}\n")
        for cat in CATEGORIES:
            n = sum(1 for x in sampled_records if x["scenario_type"] == cat)
            f.write(f"{cat}: {n}\n")

    print(f"\nCompleted. Output directory: {OUT_DIR}")
    print(f"json: {out_json}")
    print(f"stats: {stats_path}")


if __name__ == "__main__":
    main()
