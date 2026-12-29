import tomllib
from pathlib import Path

from .models import Settings


_CONFIG_FILES = (Path("config.toml"), Path(__file__).resolve().parents[2] / "config.toml")


def load_settings() -> Settings:
    for candidate in _CONFIG_FILES:
        if candidate.exists():
            with candidate.open("rb") as handle:
                data = tomllib.load(handle)
            return Settings.model_validate(data)
    raise FileNotFoundError("config.toml was not found")


SETTINGS = load_settings()


def project_path(relative_path: str) -> Path:
    return (Path(__file__).resolve().parents[2] / relative_path).resolve()



