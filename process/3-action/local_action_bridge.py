"""Run action generation through the shared local QA model adapters."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import utils


QA_LAUNCHER = PROJECT_ROOT / "process/2-test/test-acc/test_local_models.py"
DEFAULT_PROMPT = PROJECT_ROOT / "prompt/9-action-instruction.md"
DEFAULT_ACTION_FILE = ROOT_DIR / "action_tasks_reviewed.json"
DEFAULT_IMAGES_DIR = ROOT_DIR / "images"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "outputs"


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Generate actions with the shared local-model adapters.",
        add_help=True,
    )
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--model-path")
    parser.add_argument("--model-label")
    parser.add_argument("--python")
    parser.add_argument("--action-file", type=Path, default=DEFAULT_ACTION_FILE)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--output-file", type=Path)
    parser.add_argument("--image")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_known_args()


def index_images(images_dir: Path) -> dict[str, Path]:
    images = {}
    for path in images_dir.iterdir():
        if path.is_file() and path.suffix.lower() in utils.IMAGE_EXTENSIONS:
            images[path.name] = path
            images[path.stem] = path
    return images


def find_image(item: dict, images: dict[str, Path]) -> Path | None:
    source = Path(str(item.get("image_path") or ""))
    candidates = (str(item.get("id") or ""), source.name, source.stem)
    return next((images[name] for name in candidates if name in images), None)


def build_qa_rows(action_rows: list[dict], images_dir: Path) -> list[dict]:
    images = index_images(images_dir)
    qa_rows = []
    for index, item in enumerate(action_rows):
        instruction = str(item.get("action_instruction") or "").strip()
        if not instruction:
            continue
        image = find_image(item, images)
        output = dict(item)
        output["_bridge_index"] = index
        output["vanilla_question"] = instruction
        output["image_path"] = str(image) if image else str(item.get("image_path") or "")
        qa_rows.append(output)
    return qa_rows


def default_output(model_label: str | None, model_name: str | None) -> Path:
    label = utils.sanitize_name(model_label or model_name or "local_model")
    return DEFAULT_OUTPUT_DIR / f"action_{label}.json"


def qa_command(
    args: argparse.Namespace,
    extra: list[str],
    questions: Path,
    prompt: Path,
    output: Path,
) -> list[str]:
    command = [
        sys.executable,
        str(QA_LAUNCHER),
        "--questions-file",
        str(questions),
        "--open-ended-prompt",
        str(prompt),
        "--question-types",
        "open_ended",
        "--output-file",
        str(output),
    ]
    for flag, value in (
        ("--model", args.model),
        ("--model-path", args.model_path),
        ("--model-label", args.model_label),
        ("--python", args.python),
        ("--image", args.image),
    ):
        if value:
            command.extend([flag, str(value)])
    if args.dry_run:
        command.append("--dry-run")
    command.extend(extra[1:] if extra[:1] == ["--"] else extra)
    return command


def convert_results(action_rows: list[dict], qa_rows: list[dict]) -> list[dict]:
    qa_by_index = {item.get("_bridge_index"): item for item in qa_rows}
    results = []
    for index, item in enumerate(action_rows):
        if not str(item.get("action_instruction") or "").strip():
            continue
        qa_item = qa_by_index.get(index, {})
        output = dict(item)
        output["action_model_answer"] = qa_item.get("vanilla_question_model_answer", "")
        reason = qa_item.get("vanilla_question_model_reason")
        if reason:
            output["action_model_reason"] = reason
        errors = qa_item.get("errors")
        error = errors.get("vanilla_question") if isinstance(errors, dict) else ""
        if error:
            output["error"] = error
        results.append(output)
    return results


def main() -> int:
    args, extra = parse_args()
    if args.list_models:
        return subprocess.run(
            [sys.executable, str(QA_LAUNCHER), "--list-models"],
            cwd=PROJECT_ROOT,
            check=False,
        ).returncode
    if not args.model:
        raise ValueError("--model is required unless --list-models is used.")
    if not args.action_file.is_file():
        raise FileNotFoundError(f"Action file not found: {args.action_file}")
    if not args.images_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {args.images_dir}")

    action_rows = utils.read_json(args.action_file)
    if not isinstance(action_rows, list):
        raise ValueError("Action input must be a JSON list.")
    qa_rows = build_qa_rows(action_rows, args.images_dir)
    output_path = args.output_file or default_output(args.model_label, args.model)

    with tempfile.TemporaryDirectory(prefix="action_eval_") as temporary:
        temporary_dir = Path(temporary)
        questions_path = temporary_dir / "questions.json"
        prompt_path = temporary_dir / "prompt.md"
        qa_output_path = temporary_dir / "qa_output.json"
        utils.write_json(questions_path, qa_rows)
        prompt = utils.read_text(args.prompt).replace("{action_instruction}", "{question}")
        prompt_path.write_text(prompt, encoding="utf-8")

        completed = subprocess.run(
            qa_command(args, extra, questions_path, prompt_path, qa_output_path),
            cwd=PROJECT_ROOT,
            check=False,
        )
        if completed.returncode or args.dry_run:
            return completed.returncode

        evaluated = utils.read_json(qa_output_path)
        utils.write_json(output_path, convert_results(action_rows, evaluated))
        print(f"Saved: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

