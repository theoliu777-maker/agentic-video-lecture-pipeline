from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(read_text(path))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(name, default)


def env_model_list(name: str) -> tuple[str, ...]:
    """Comma-separated model IDs from environment (e.g. fallback chain)."""
    raw = env(name)
    if not raw:
        return ()
    return tuple(x.strip() for x in raw.split(",") if x.strip())
