"""Load the pipeline parameters from params.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PARAMS_FILE = Path("params.yaml")


def load_params(path: str | Path = PARAMS_FILE) -> dict[str, Any]:
    """Return the content of params.yaml as a dictionary."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
