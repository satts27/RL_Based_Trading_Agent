from __future__ import annotations

import os
from pathlib import Path


def load_backend_env(base_dir: Path | None = None) -> None:
    """Load backend/.env into os.environ without overwriting existing vars."""

    env_path = (base_dir or Path(__file__).resolve().parent) / ".env"
    if not env_path.is_file():
        return

    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def path_from_env(name: str, default: Path, base_dir: Path) -> Path:
    raw = os.getenv(name)
    if not raw:
        return default
    path = Path(raw)
    if not path.is_absolute():
        path = base_dir / path
    return path
