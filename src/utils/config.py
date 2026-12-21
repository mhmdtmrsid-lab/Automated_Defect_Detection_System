"""YAML configuration loader utility."""

from pathlib import Path
from typing import Any, Dict, Union

import yaml

from src.utils.validation import validate_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_config_path(config_path: Union[str, Path]) -> Path:
    """Resolve a config path from cwd first, then from the project root."""
    path = Path(config_path)
    if path.is_absolute() or path.is_file():
        return path
    candidate = PROJECT_ROOT / path
    return candidate if candidate.is_file() else path


def load_config(config_path: Union[str, Path] = "configs/config.yaml") -> Dict[str, Any]:
    """Load, validate, and path-resolve a YAML configuration file.

    Relative ``paths.*`` entries are resolved against the project root when
    the config lives inside the project (the normal layout), otherwise
    against the config file's directory. Running from the repo root behaves
    exactly as before, just with absolute paths.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        ValueError: If the YAML is not a mapping or fails validation.
    """
    path = _resolve_config_path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    path = path.resolve()

    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}, got {type(config).__name__}")

    validate_config(config)

    try:
        path.relative_to(PROJECT_ROOT)
        base_dir = PROJECT_ROOT
    except ValueError:
        base_dir = path.parent

    paths = config.get("paths")
    if isinstance(paths, dict):
        for key, value in list(paths.items()):
            if isinstance(value, str) and value and not Path(value).is_absolute():
                paths[key] = str((base_dir / value).resolve())

    return config
