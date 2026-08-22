import argparse
import json
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
TEST_ROOT = ROOT_DIR.parent
PROJECT_ROOT = TEST_ROOT.parent.parent
TEST_ACC_OUTPUT_DIR = TEST_ROOT / "test-acc" / "outputs"
TEST_RESULT_OUTPUT_DIR = ROOT_DIR / "outputs"

QUESTION_TYPES = (
    {
        "name": "vanilla_tf",
        "question_field": "vanilla_tf_question",
        "prediction_field": "vanilla_tf_question_judge_result",
    },
    {
        "name": "adv_tf",
        "question_field": "adv_tf_question",
        "prediction_field": "adv_tf_question_judge_result",
    },
    {
        "name": "vanilla_question",
        "question_field": "vanilla_question",
        "prediction_field": "vanilla_question_judge_result",
    },
    {
        "name": "adv_question",
        "question_field": "adv_question",
        "prediction_field": "adv_question_judge_result",
    },
)


def parse_args():
    parser = argparse.ArgumentParser(description="Compute accuracy for four QA test categories.")
    parser.add_argument(
        "input_file",
        help="Result JSON file. Relative names are searched in test-result/outputs and test-acc/outputs.",
    )
    parser.add_argument("--by-folder", action="store_true", help="Also print accuracy grouped by folder.")
    return parser.parse_args()


def resolve_existing_path(path_text):
    path = Path(path_text)
    if path.is_absolute():
        return path

    candidates = [
        TEST_RESULT_OUTPUT_DIR / path,
        TEST_ACC_OUTPUT_DIR / path,
        PROJECT_ROOT / path,
        Path.cwd() / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def read_json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def get_field(item, field):
    if item.get(field) not in (None, ""):
        return item.get(field)

    questions = item.get("questions")
    if isinstance(questions, dict):
        return questions.get(field)

    return None


def normalize_judge_result(value):
    if value is None:
        return ""
    text = str(value).strip().splitlines()[0].strip().strip("[]().:")
    lowered = text.lower()
    if lowered == "correct":
        return "Correct"
    if lowered == "wrong":
        return "Wrong"
    if "correct" in lowered and "wrong" not in lowered:
        return "Correct"
    if "wrong" in lowered and "correct" not in lowered:
        return "Wrong"
    return text


def evaluate_item(item, spec):
    if not get_field(item, spec["question_field"]):
        return "missing"

    prediction = get_field(item, spec["prediction_field"])
    if prediction is None or prediction == "":
        return "missing"

    normalized = normalize_judge_result(prediction)
    if normalized == "Correct":
        return "correct"
    if normalized == "Wrong":
        return "wrong"
    if normalized == "Error":
        return "error"
    return "invalid"


def new_counter():
    return {
        "correct": 0,
        "wrong": 0,
        "missing": 0,
        "missing_target": 0,
        "error": 0,
        "invalid": 0,
    }


def update_counter(counter, status):
    counter[status] += 1


def accuracy(counter):
    total = counter["correct"] + counter["wrong"]
    if total == 0:
        return None
    return counter["correct"] / total


def wrong_ratio(counter):
    total = counter["correct"] + counter["wrong"]
    if total == 0:
        return None
    return counter["wrong"] / total


def format_accuracy(counter):
    total = counter["correct"] + counter["wrong"]
    acc = accuracy(counter)
    if acc is None:
        return "n/a"
    return f"{acc:.4f} ({counter['correct']}/{total})"


def format_wrong_ratio(counter):
    total = counter["correct"] + counter["wrong"]
    ratio = wrong_ratio(counter)
    if ratio is None:
        return "n/a"
    return f"{ratio:.4f} ({counter['wrong']}/{total})"


def print_summary(title, stats):
    print(title)
    for spec in QUESTION_TYPES:
        counter = stats[spec["name"]]
        skipped = counter["missing"] + counter["missing_target"] + counter["error"] + counter["invalid"]
        print(
            f"{spec['name']}: {format_accuracy(counter)}"
            f" | wrong_ratio={format_wrong_ratio(counter)}"
            f" | wrong={counter['wrong']}"
            f" | skipped={skipped}"
            f" | missing={counter['missing']}"
            f" | missing_target={counter['missing_target']}"
            f" | error={counter['error']}"
            f" | invalid={counter['invalid']}"
        )


def main():
    args = parse_args()
    input_path = resolve_existing_path(args.input_file)
    data = read_json_file(input_path)

    stats = {spec["name"]: new_counter() for spec in QUESTION_TYPES}
    folder_stats = {}

    for item in data:
        folder = item.get("folder", "unknown")
        folder_stats.setdefault(folder, {spec["name"]: new_counter() for spec in QUESTION_TYPES})

        for spec in QUESTION_TYPES:
            status = evaluate_item(item, spec)
            update_counter(stats[spec["name"]], status)
            update_counter(folder_stats[folder][spec["name"]], status)

    print(f"Input: {input_path}")
    print(f"Items: {len(data)}")
    print_summary("Overall", stats)

    if args.by_folder:
        for folder in sorted(folder_stats):
            print()
            print_summary(f"Folder: {folder}", folder_stats[folder])


if __name__ == "__main__":
    main()

