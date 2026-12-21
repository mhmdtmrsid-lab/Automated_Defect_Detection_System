"""Shared utility modules (reproducibility, configuration).

Exports are lazy so pure-logic utilities (config/validation/results) can be
imported without torch installed; ``set_seed`` imports torch only on use.
"""

from typing import Any

__all__ = ["load_config", "set_seed"]


def __getattr__(name: str) -> Any:
    if name == "load_config":
        from src.utils.config import load_config

        return load_config
    if name == "set_seed":
        from src.utils.seed import set_seed

        return set_seed
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
