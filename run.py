"""Single command-line entry point for all retained workflows."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from utils import ROOT


COMMANDS = {
    "label-scenario": "process/1-label/label_scenario.py",
    "label-organize": "process/1-label/move_photos.py",
    "label-sample": "process/1-label/make_test.py",
    "identify-phenomenon": "process/2-test/identify/batch_deception_phenomenon.py",
    "identify-analysis": "process/2-test/identify/batch_deception_analysis.py",
    "questions-open": "process/2-test/question/batch_open_ended_questions.py",
    "questions-tf": "process/2-test/question/batch_tf_questions.py",
    "questions-transform": "process/2-test/question/build_new_questions.py",
    "qa-api": "process/2-test/test-acc/batch_test.py",
    "qa-local": "process/2-test/test-acc/test_local_models.py",
    "qa-judge": "process/2-test/test-result/batch-llm-as-judge.py",
    "qa-metrics": "process/2-test/test-result/acc.py",
    "action-build": "process/3-action/build_action_dataset.py",
    "action-api": "process/3-action/batch_action_test.py",
    "action-local": "process/3-action/local_action_bridge.py",
    "sft-train": "process/4-mitigation/SFT/run_experiment.py",
}

SFT_TOOLS = {
    path.stem: path
    for path in sorted((ROOT / "process/4-mitigation/SFT/data/tools").glob("*.py"))
}


def print_commands() -> None:
    print("Workflows:")
    for name in COMMANDS:
        print(f"  {name}")
    print("  sft-data TOOL")
    print("\nSFT data tools:")
    for name in SFT_TOOLS:
        print(f"  {name}")


def normalized_arguments(values: list[str]) -> list[str]:
    return values[1:] if values[:1] == ["--"] else values


def resolve_script(workflow: str, arguments: list[str]) -> tuple[Path, list[str]]:
    if workflow == "sft-data":
        if not arguments:
            raise ValueError("sft-data requires a tool name. Run `python run.py list`.")
        tool, *arguments = arguments
        if tool not in SFT_TOOLS:
            raise ValueError(f"Unknown SFT data tool: {tool}")
        return SFT_TOOLS[tool], arguments

    relative = COMMANDS.get(workflow)
    if relative is None:
        raise ValueError(f"Unknown workflow: {workflow}")
    return ROOT / relative, arguments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run labeling, data construction, training, or evaluation.",
        epilog="Use `python run.py WORKFLOW --help` for workflow-specific options.",
    )
    parser.add_argument("workflow", help="Workflow name or `list`.")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.workflow == "list":
        print_commands()
        return 0

    forwarded = normalized_arguments(args.arguments)
    try:
        script, forwarded = resolve_script(args.workflow, forwarded)
    except ValueError as error:
        print(error, file=sys.stderr)
        print_commands()
        return 2

    if args.workflow == "sft-data" and forwarded == ["--help"]:
        print(f"Tool: {script.stem}")
        print("This deterministic builder has no command-line options.")
        print("Environment: requirements/data.txt")
        return 0

    command = [sys.executable, str(script), *forwarded]
    return subprocess.run(command, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
