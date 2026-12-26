"""Load any YAML file into any validated Pydantic config class."""

from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel

ConfigT = TypeVar("ConfigT", bound=BaseModel)


def load_config(path: str | Path, model: type[ConfigT]) -> ConfigT:
    """Read YAML at `path` and validate it as `model`.

    Raises:
        FileNotFoundError: the file does not exist.
        pydantic.ValidationError: the contents do not match the model.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    return model.model_validate(raw)
