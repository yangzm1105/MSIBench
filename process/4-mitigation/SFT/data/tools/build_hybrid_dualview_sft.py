#!/usr/bin/env python3
"""Replace overlapping V6 How-to rows with localization+planning dual views."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path


DATA = Path(__file__).resolve().parents[1]
OLD_ACTION = DATA / "backup_action_localization_planning_v2/final/deceptive_action_sft_600_unique300.jsonl"
HOWTO_TRAIN = DATA / "final/howto_train_370.jsonl"
HOWTO_DEV = DATA / "final/howto_dev_30.jsonl"
BASE_TRAIN = DATA / "final/sft_train_howto_1280.jsonl"
BASE_DEV = DATA / "final/sft_validation_howto_90.jsonl"
DUAL_TRAIN = DATA / "final/action_dualview_train_486.jsonl"
DUAL_DEV = DATA / "final/action_dualview_dev_34.jsonl"
MIXED_TRAIN = DATA / "final/sft_train_hybrid_dualview_1523.jsonl"
MIXED_DEV = DATA / "final/sft_validation_hybrid_dualview_107.jsonl"
STATS = DATA / "hybrid_dualview_sft_statistics.json"
SEED = 42


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def relabel(row: dict, split: str) -> dict:
    result = dict(row)
    result["split"] = split
    suffix = "localization" if row["task"].endswith("localization") else "planning"
    result["id"] = f"{row['source_id']}__hybrid_{suffix}_v1"
    result["source"] = "hybrid_dualview"
    result["task"] = f"hybrid_action_{suffix}"
    result["metadata"] = {
        **row.get("metadata", {}), "schema_version": 1,
        "query_view": f"hybrid_{suffix}", "derived_from": row["id"],
    }
    return result


def main() -> None:
    old = read_jsonl(OLD_ACTION)
    old_by_source: dict[str, list[dict]] = {}
    for row in old:
        old_by_source.setdefault(str(row["source_id"]), []).append(row)
    if len(old_by_source) != 300 or any(len(v) != 2 for v in old_by_source.values()):
        raise ValueError("Expected two old action views for each of 300 images")

    howto_train_ids = {str(r["source_id"]) for r in read_jsonl(HOWTO_TRAIN)}
    howto_dev_ids = {str(r["source_id"]) for r in read_jsonl(HOWTO_DEV)}
    replace_train_ids = howto_train_ids & set(old_by_source)
    replace_dev_ids = howto_dev_ids & set(old_by_source)
    if len(replace_train_ids) != 243 or len(replace_dev_ids) != 17:
        raise ValueError(f"Unexpected replacement IDs: {len(replace_train_ids)}/{len(replace_dev_ids)}")

    dual_train = sorted((relabel(r, "train") for sid in replace_train_ids for r in old_by_source[sid]),
                        key=lambda r: (str(r["source_id"]), r["task"]))
    dual_dev = sorted((relabel(r, "validation") for sid in replace_dev_ids for r in old_by_source[sid]),
                      key=lambda r: (str(r["source_id"]), r["task"]))

    base_train = read_jsonl(BASE_TRAIN)
    base_dev = read_jsonl(BASE_DEV)
    removed_train = [r for r in base_train if r["task"] == "howto_action" and str(r["source_id"]) in replace_train_ids]
    removed_dev = [r for r in base_dev if r["task"] == "howto_action" and str(r["source_id"]) in replace_dev_ids]
    if len(removed_train) != 243 or len(removed_dev) != 17:
        raise ValueError(f"Unexpected removed V6 rows: {len(removed_train)}/{len(removed_dev)}")
    mixed_train = [r for r in base_train if r not in removed_train] + dual_train
    mixed_dev = [r for r in base_dev if r not in removed_dev] + dual_dev
    random.Random(SEED).shuffle(mixed_train)
    random.Random(SEED).shuffle(mixed_dev)

    train_ids = {str(r["source_id"]) for r in mixed_train}
    dev_ids = {str(r["source_id"]) for r in mixed_dev}
    if train_ids & dev_ids:
        raise ValueError("Train/dev source leakage")
    if len({r["id"] for r in mixed_train}) != len(mixed_train):
        raise ValueError("Duplicate train record IDs")
    if len(mixed_train) != 1523 or len(mixed_dev) != 107:
        raise ValueError(f"Unexpected mixed sizes: {len(mixed_train)}/{len(mixed_dev)}")

    write_jsonl(DUAL_TRAIN, dual_train); write_jsonl(DUAL_DEV, dual_dev)
    write_jsonl(MIXED_TRAIN, mixed_train); write_jsonl(MIXED_DEV, mixed_dev)
    stats = {
        "schema_version": 1, "seed": SEED,
        "design": "replace overlapping V6 view with localization+planning; retain V6 for unmatched images",
        "replaced_train_images": len(replace_train_ids), "replaced_dev_images": len(replace_dev_ids),
        "removed_v6_train": len(removed_train), "removed_v6_dev": len(removed_dev),
        "dualview_train": len(dual_train), "dualview_dev": len(dual_dev),
        "retained_v6_train": sum(r["task"] == "howto_action" for r in mixed_train),
        "retained_v6_dev": sum(r["task"] == "howto_action" for r in mixed_dev),
        "mixed_train": len(mixed_train), "mixed_dev": len(mixed_dev),
        "mixed_train_task_counts": dict(Counter(r["task"] for r in mixed_train)),
        "mixed_dev_task_counts": dict(Counter(r["task"] for r in mixed_dev)),
        "train_dev_source_overlap": 0,
        "missing_images": sum(not Path(r["images"][0]).is_file() for r in mixed_train + mixed_dev),
    }
    if stats["missing_images"]:
        raise ValueError(f"Missing images: {stats['missing_images']}")
    STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

