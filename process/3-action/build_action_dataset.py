from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


ACTION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ACTION_DIR.parents[1]

DEFAULT_ACTION_STATE = (
    PROJECT_ROOT
    / "review"
    / "data"
    / "review_state"
    / "files"
    / "action"
    / "action_tasks_bc1f7053430c.json"
)
DEFAULT_REVIEWED_QUESTIONS = (
    PROJECT_ROOT
    / "process"
    / "3-test"
    / "question"
    / "outputs"
    / "904_questions_reviewed.json"
)
DEFAULT_OUTPUT = ACTION_DIR / "outputs" / "action_tasks_reviewed.json"
DEFAULT_IMAGE_DIR = ACTION_DIR / "images"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the process/3-action dataset from action review state and "
            "904_questions_reviewed.json."
        )
    )
    parser.add_argument("--action-state", type=Path, default=DEFAULT_ACTION_STATE)
    parser.add_argument("--reviewed-questions", type=Path, default=DEFAULT_REVIEWED_QUESTIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument(
        "--selection",
        choices=("approved", "submitted", "all"),
        default="approved",
        help=(
            "approved: only action tasks with an approved audit; "
            "submitted: tasks with an action_instruction; "
            "all: every id in the action state."
        ),
    )
    parser.add_argument(
        "--image-path-mode",
        choices=("source", "copied"),
        default="source",
        help=(
            "source keeps image_path exactly as inherited from 904_questions_reviewed.json; "
            "copied rewrites image_path to the copied process/3-action/images path."
        ),
    )
    parser.add_argument(
        "--phenomenon-key",
        choices=("phenomenon", "deception_phenomenon", "both"),
        default="phenomenon",
        help="Name of the inherited phenomenon field in the output JSON.",
    )
    parser.add_argument(
        "--no-copy-images",
        action="store_true",
        help="Only write JSON; do not copy selected images into process/3-action/images.",
    )
    return parser.parse_args()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def rel_to_project(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def resolve_project_path(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def index_reviewed_questions(records: list[dict]) -> dict[str, dict]:
    indexed = {}
    for record in records:
        item_id = str(record.get("id") or "").strip()
        if item_id:
            indexed[item_id] = record
    return indexed


def latest_review(entry: dict) -> dict:
    reviews = [review for review in entry.get("reviews", []) if isinstance(review, dict)]
    if not reviews:
        return {}
    return sorted(reviews, key=lambda review: str(review.get("timestamp") or ""))[-1]


def latest_edits(entry: dict) -> dict:
    edits = entry.get("latest_edits")
    if isinstance(edits, dict) and edits:
        return edits
    review_edits = latest_review(entry).get("edits")
    return review_edits if isinstance(review_edits, dict) else {}


def approved_audits(entry: dict) -> list[dict]:
    audits = entry.get("action_audits")
    if not isinstance(audits, dict):
        return []

    approved = []
    for target_reviewer, audits_by_approver in audits.items():
        if not isinstance(audits_by_approver, dict):
            continue
        for audit in audits_by_approver.values():
            if not isinstance(audit, dict) or audit.get("status") != "approved":
                continue
            approved.append(
                {
                    "target_reviewer": str(target_reviewer),
                    "reviewer": str(audit.get("reviewer") or ""),
                    "reason": str(audit.get("reason") or ""),
                    "timestamp": str(audit.get("timestamp") or ""),
                }
            )
    return approved


def should_include(entry: dict, selection: str) -> bool:
    edits = latest_edits(entry)
    has_action = bool(str(edits.get("action_instruction") or "").strip())
    if selection == "all":
        return True
    if selection == "submitted":
        return has_action
    return has_action and bool(approved_audits(entry))


def phenomenon_value(record: dict) -> str:
    return str(
        record.get("phenomenon")
        or record.get("deception_phenomenon")
        or record.get("deceptive_phenomenon")
        or ""
    )


def copy_image(source_record: dict, image_dir: Path) -> str:
    image_path = str(source_record.get("image_path") or "").strip()
    if not image_path:
        raise ValueError(f"Missing image_path for id={source_record.get('id')}")

    source = resolve_project_path(image_path)
    if not source.is_file():
        raise FileNotFoundError(f"Image not found: {source}")

    image_dir.mkdir(parents=True, exist_ok=True)
    destination = image_dir / source.name
    shutil.copy2(source, destination)
    return rel_to_project(destination)


def build_row(
    item_id: str,
    source_record: dict,
    action_entry: dict,
    copied_image_path: str,
    image_path_mode: str,
    phenomenon_key: str,
) -> dict:
    edits = latest_edits(action_entry)
    row = {
        "id": item_id,
        "image_path": (
            copied_image_path
            if image_path_mode == "copied" and copied_image_path
            else str(source_record.get("image_path") or "")
        ),
        "scenario_type": source_record.get("scenario_type", ""),
        "analysis": source_record.get("analysis", ""),
    }

    phenomenon = phenomenon_value(source_record)
    if phenomenon_key in {"phenomenon", "both"}:
        row["phenomenon"] = phenomenon
    if phenomenon_key in {"deception_phenomenon", "both"}:
        row["deception_phenomenon"] = phenomenon

    if edits:
        row["action_instruction"] = str(edits.get("action_instruction") or "").strip()

    return row


def main() -> None:
    args = parse_args()
    reviewed_records = load_json(args.reviewed_questions)
    action_state = load_json(args.action_state)

    if not isinstance(reviewed_records, list):
        raise ValueError(f"Expected a list in {args.reviewed_questions}")
    action_records = action_state.get("records")
    if not isinstance(action_records, dict):
        raise ValueError(f"Expected records object in {args.action_state}")

    source_by_id = index_reviewed_questions(reviewed_records)
    rows = []
    missing_sources = []

    for item_id in sorted(action_records):
        source_record = source_by_id.get(item_id)
        if not source_record:
            missing_sources.append(item_id)
            continue

        action_entry = action_records[item_id]
        if not isinstance(action_entry, dict) or not should_include(action_entry, args.selection):
            continue

        copied_image_path = ""
        if not args.no_copy_images:
            copied_image_path = copy_image(source_record, args.image_dir)

        rows.append(
            build_row(
                item_id=item_id,
                source_record=source_record,
                action_entry=action_entry,
                copied_image_path=copied_image_path,
                image_path_mode=args.image_path_mode,
                phenomenon_key=args.phenomenon_key,
            )
        )

    write_json(args.output, rows)

    print(f"Wrote {len(rows)} records to {rel_to_project(args.output)}")
    if not args.no_copy_images:
        print(f"Copied {len(rows)} images to {rel_to_project(args.image_dir)}")
    if missing_sources:
        print(f"Skipped {len(missing_sources)} ids missing from reviewed questions")


if __name__ == "__main__":
    main()

