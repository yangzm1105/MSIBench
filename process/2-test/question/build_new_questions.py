import argparse
import json
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "outputs"

DEFAULT_INPUT_FILES = (
    OUTPUT_DIR / "Open_ended_questions_gemini_thinking.json",
    OUTPUT_DIR / "TF_questions_gemini_thinking.json",
)
DEFAULT_OUTPUT_PREFIX = "new_"

QUESTION_REPLACEMENTS = (
    ("adv_question", "vanilla_question"),
    ("adv_tf_question", "vanilla_tf_question"),
)

ANSWER_REPLACEMENTS = (
    ("adv_tf_answer", "vanilla_tf_answer"),
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create new question JSON files by replacing adversarial questions "
            "with deceptive_phenomenon + vanilla question."
        )
    )
    parser.add_argument(
        "--input-file",
        action="append",
        dest="input_files",
        help=(
            "Question JSON file to transform. Can be passed multiple times. "
            "Defaults to the two generated question files in outputs/."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUTPUT_DIR),
        help="Directory where transformed JSON files are written.",
    )
    parser.add_argument(
        "--output-prefix",
        default=DEFAULT_OUTPUT_PREFIX,
        help='Prefix for output filenames. Default: "new_".',
    )
    return parser.parse_args()


def resolve_path(path_text, base_dir):
    path = Path(path_text)
    if path.is_absolute():
        return path
    return base_dir / path


def normalize_sentence(text):
    value = str(text or "").strip()
    if value and value[-1] not in ".?!":
        value += "."
    return value


def build_replacement_question(item, vanilla_field):
    phenomenon = (
        item.get("deceptive_phenomenon")
        or item.get("deception_phenomenon")
        or ""
    )
    vanilla_question = item.get(vanilla_field, "")

    parts = [
        normalize_sentence(phenomenon),
        str(vanilla_question or "").strip(),
    ]
    return " ".join(part for part in parts if part)


def transform_item(item):
    new_item = dict(item)

    for adv_field, vanilla_field in QUESTION_REPLACEMENTS:
        if adv_field in new_item and vanilla_field in new_item:
            new_item[adv_field] = build_replacement_question(new_item, vanilla_field)

    for adv_field, vanilla_field in ANSWER_REPLACEMENTS:
        if adv_field in new_item and vanilla_field in new_item:
            new_item[adv_field] = new_item[vanilla_field]

    return new_item


def transform_file(input_path, output_dir, output_prefix):
    data = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list: {input_path}")

    transformed = [transform_item(item) for item in data]
    output_path = output_dir / f"{output_prefix}{input_path.name}"
    output_path.write_text(
        json.dumps(transformed, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return output_path, len(transformed)


def main():
    args = parse_args()
    output_dir = resolve_path(args.output_dir, ROOT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_files = (
        [resolve_path(path, ROOT_DIR) for path in args.input_files]
        if args.input_files
        else list(DEFAULT_INPUT_FILES)
    )

    for input_path in input_files:
        output_path, count = transform_file(input_path, output_dir, args.output_prefix)
        print(f"Wrote {count} items: {output_path}", flush=True)


if __name__ == "__main__":
    main()

