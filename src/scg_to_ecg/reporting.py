from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", value.strip()).strip("-")
    return cleaned or "run"


def markdown_path(output_dir: Path, name: str, parameters: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / f"{safe_name(name)}_{safe_name(parameters)}_{timestamp()}.md"


def write_markdown(output_dir: Path, name: str, parameters: str, text: str) -> Path:
    path = markdown_path(output_dir, name, parameters)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")
    return path

