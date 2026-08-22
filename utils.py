"""Shared utilities for the submission pipelines."""

from __future__ import annotations

import base64
import json
import os
import re
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {
    ".bmp",
    ".gif",
    ".jfif",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}

MODEL_REQUIREMENTS = {
    "internvl": "requirements/internvl.txt",
    "kimi": "requirements/kimi-vl.txt",
    "qwen3_5": "requirements/qwen3.5.txt",
    "qwen3": "requirements/qwen3-vl.txt",
}

MODEL_NAME_REQUIREMENTS = {
    "gemma3": "requirements/gemma3.txt",
    "glm-thinking": "requirements/glm.txt",
    "glm-nothink": "requirements/glm.txt",
}


def project_path(value: str | Path) -> Path:
    """Resolve a path against the anonymous submission root."""
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def requirements_for_script(script_name: str) -> str:
    """Return the isolated environment file for a model adapter."""
    normalized = script_name.lower().replace("-", "_")
    for prefix, requirement in MODEL_REQUIREMENTS.items():
        if normalized.startswith(prefix):
            return requirement
    return "requirements/base.txt"


def requirements_for_model(model_name: str, script_name: str) -> str:
    """Return the environment file for a registered local model."""
    return MODEL_NAME_REQUIREMENTS.get(
        model_name,
        requirements_for_script(script_name),
    )


def safe_relative_path(path: str | Path, roots: Iterable[Path] = ()) -> str:
    """Return a relative path and never serialize a machine-specific prefix."""
    candidate = Path(path)
    for root in (ROOT, *roots):
        try:
            return candidate.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            continue
    return candidate.name


def read_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def sanitize_name(value: str) -> str:
    """Convert a model identifier into a stable output-safe label."""
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", str(value).strip()).strip("_")
    return normalized.lower() or "unknown"


def api_credentials(profile: str | None = None) -> tuple[str, str]:
    """Read one API endpoint profile from environment variables."""
    prefix = re.sub(r"[^A-Za-z0-9_]", "_", profile or "").upper()
    base_name = f"{prefix}_BASE_URL" if prefix else "BASE_URL"
    key_name = f"{prefix}_API_KEY" if prefix else "API_KEY"
    base_url = os.getenv(base_name, "").strip()
    api_key = os.getenv(key_name, "").strip()
    if not base_url or not api_key:
        raise ValueError(f"Set {base_name} and {key_name} before API evaluation.")
    return base_url, api_key


def load_environment(path: str | Path) -> None:
    """Load an optional dotenv file without making CLI help depend on it."""
    try:
        from dotenv import load_dotenv
    except ModuleNotFoundError:
        return
    load_dotenv(path, override=True)


def encode_image(path: str | Path, max_side: int = 1024, quality: int = 85) -> str:
    """Encode a resized RGB image as an in-memory JPEG data URL."""
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB")
        scale = min(max_side / max(image.size), 1.0)
        if scale < 1:
            image = image.resize(
                (
                    max(1, round(image.width * scale)),
                    max(1, round(image.height * scale)),
                )
            )
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=quality, optimize=True)
    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"


def message_text(message: Any) -> str:
    """Extract final text without exposing provider-specific reasoning fields."""
    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ).strip()
    return str(content or "").strip()


def normalize_binary_judgment(value: Any) -> str:
    """Normalize judge output to Correct, Wrong, or Error."""
    text = str(value or "").strip().splitlines()[0].strip("[]().: `").lower()
    if text == "correct" or ("correct" in text and "wrong" not in text):
        return "Correct"
    if text == "wrong" or ("wrong" in text and "correct" not in text):
        return "Wrong"
    return "Error"


def normalize_tf_answer(value: Any) -> str:
    text = str(value or "").strip().strip("[]().: `").upper()
    if text in {"T", "TRUE"}:
        return "T"
    if text in {"F", "FALSE"}:
        return "F"
    return ""
