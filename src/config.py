import os

import yaml


def load_config(path: str | None = None) -> dict:
    path = path or os.environ.get("CONFIG_PATH", "config.yaml")
    with open(path) as f:
        return yaml.safe_load(f)