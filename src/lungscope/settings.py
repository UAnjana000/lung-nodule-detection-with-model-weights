"""Configuration for LungScope, loaded once from `.env` and the environment.

This is the only module that reads `.env`. Secrets are held in ``SecretStr`` so
that ``repr``, ``str`` and tracebacks never print a value; code that needs the
value calls ``get_secret_value()`` at the last moment.

Nothing in ``src/`` or ``backend/`` may hard-code the Jarvis filesystem mount point:
those paths arrive through `LUNGSCOPE_DATA_DIR`, `LUNGSCOPE_RUNS_DIR`,
`LUNGSCOPE_WEIGHTS_STAGING` and `LUNGSCOPE_STORAGE_DIR`, which
``scripts/remote_env.sh`` exports on the instance (see ``JARVIS.md``).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, computed_field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo root is three levels up from this file: src/lungscope/settings.py -> repo.
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Resolved configuration. Construct through :func:`get_settings`."""

    model_config = SettingsConfigDict(
        env_file=os.environ.get("LUNGSCOPE_ENV_FILE", str(DEFAULT_REPO_ROOT / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        # `model_*` is pydantic's own namespace; allow fields that start with it.
        protected_namespaces=(),
    )

    # --- secrets: never printed ------------------------------------------------
    hf_token: SecretStr | None = Field(default=None, description="Hugging Face token")
    wandb_api_key: SecretStr | None = Field(default=None, description="Weights & Biases key")
    lungscope_api_token: SecretStr | None = Field(
        default=None,
        description='Bearer token the frontend sends; empty means no auth (local demo only)',
    )

    # --- optional absolute path overrides -------------------------------------
    lungscope_data_dir: Path | None = None
    lungscope_storage_dir: Path | None = None
    lungscope_runs_dir: Path | None = None
    lungscope_weights_staging: Path | None = None

    # --- fixed layout ---------------------------------------------------------
    repo_root: Path = Field(default=DEFAULT_REPO_ROOT, description="Top of the repository")

    @field_validator(
        "lungscope_data_dir",
        "lungscope_storage_dir",
        "lungscope_runs_dir",
        "lungscope_weights_staging",
        "hf_token",
        "wandb_api_key",
        "lungscope_api_token",
        mode="before",
    )
    @classmethod
    def _blank_to_none(cls, value):
        """Treat an empty `.env` line as unset.

        `.env.example` ships `LUNGSCOPE_DATA_DIR=` with no value; pydantic would
        otherwise turn that into `Path('.')` and every derived path would resolve to
        the current directory.
        """
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @computed_field  # type: ignore[prop-decorator]
    @property
    def data_dir(self) -> Path:
        """Where raw and processed datasets live. Remote: the Jarvis filesystem."""
        return self.lungscope_data_dir or (self.repo_root / "data")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def storage_dir(self) -> Path:
        """Uploads and results of the backend. Gitignored everywhere."""
        return self.lungscope_storage_dir or (self.repo_root / "storage")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def runs_dir(self) -> Path:
        """Training runs and checkpoints."""
        return self.lungscope_runs_dir or (self.repo_root / "runs")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def weights_dir(self) -> Path:
        """Published weights. The backend loads only from here."""
        return self.repo_root / "model_weights"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def splits_dir(self) -> Path:
        return self.repo_root / "splits"

    # Convenience paths used by the pipeline; kept as plain properties so they do
    # not appear in serialised output.
    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def manifests_dir(self) -> Path:
        return self.data_dir / "manifests"

    @property
    def bundles_dir(self) -> Path:
        return self.data_dir / "bundles"

    def ensure_dirs(self) -> None:
        """Create the writable roots. Never called at import time."""
        for path in (self.data_dir, self.storage_dir, self.runs_dir):
            path.mkdir(parents=True, exist_ok=True)

    def __repr__(self) -> str:
        """Redacted view: secret values are never included."""
        shown = {
            "repo_root": str(self.repo_root),
            "data_dir": str(self.data_dir),
            "storage_dir": str(self.storage_dir),
            "runs_dir": str(self.runs_dir),
            "weights_dir": str(self.weights_dir),
            "hf_token": "***" if self.hf_token else None,
            "wandb_api_key": "***" if self.wandb_api_key else None,
            "lungscope_api_token": "***" if self.lungscope_api_token else None,
        }
        body = ", ".join(f"{key}={value!r}" for key, value in shown.items())
        return f"Settings({body})"

    __str__ = __repr__


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once per process."""
    return Settings()


def reload_settings() -> Settings:
    """Drop the cache and reload. Used by tests that rewrite `.env`."""
    get_settings.cache_clear()
    return get_settings()
