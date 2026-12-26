"""Environment-driven configuration. Secrets live in ``.env``, which is gitignored."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ModelProvider = Literal["google", "ollama"]


def _split(names: str) -> list[str]:
    return [name.strip() for name in names.split(",") if name.strip()]


class Settings(BaseSettings):
    """Runtime settings, loaded from the environment and then ``.env``."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    t212_api_key: SecretStr | None = None
    t212_api_secret: SecretStr | None = None
    t212_base_url: str = "https://live.trading212.com"

    # Both choices are free: Gemini's free API tier, or a local model served by Ollama.
    model_provider: ModelProvider = "google"

    google_api_key: SecretStr | None = None
    # Flash models on the free tier, comma-separated, in order of preference. A request that
    # fails on one model (overloaded, out of quota, timed out) moves on to the next. Each model
    # has its own free-tier quota. Google retires model names, or routes them to a newer model that
    # may already be in the list, so check them with `t2-3po models`
    # and override with GEMINI_MODEL.
    gemini_model: str = "gemini-3.6-flash,gemini-3.8-flash,gemini-3.5-flash-lite"
    # The free tier allows 5 requests a minute per model, so each model's requests are spaced at
    # least this far apart. 13s keeps a model under 5 a minute.
    gemini_min_interval_seconds: float = Field(default=13.0, ge=0)

    @field_validator("gemini_model")
    @classmethod
    def _names_a_model(cls, value: str) -> str:
        if not _split(value):
            raise ValueError("GEMINI_MODEL must name at least one model")
        return value

    @property
    def gemini_models(self) -> list[str]:
        """The Gemini models to try, in order, from the comma-separated ``GEMINI_MODEL``."""
        return _split(self.gemini_model)

    # A local model served by Ollama, used when MODEL_PROVIDER=ollama. Private, but much weaker.
    ollama_model: str = "qwen3:4b"
    ollama_base_url: str = "http://localhost:11434/v1"

    max_sector_weight: float = Field(default=0.30, gt=0, le=1)
    # Matches the largest max_portfolio_weight_pct in t2-d2's strategy.yaml (aggressive mode).
    max_position_weight: float = Field(default=0.175, gt=0, le=1)

    # The private folder with the stocks, strategy and thesis. A relative path starts at this app's
    # own folder. See ``source.py`` for what is used without it.
    t2_config_dir: str | None = None
    # Single files instead, only without T2_CONFIG_DIR.
    macro_thesis_file: Path | None = None
    stocks_file: Path | None = None

    # The other droids, side by side with this one (deployed or in development).
    d2_dir: Path = Path("../t2-d2")
    k2_dir: Path = Path("../t2-k2")
    bb8_dir: Path = Path("../t2-bb8")
    suggestions_dir: Path = Path("var/suggestions")
    # The month's holdings check so far, as it is spread over several days.
    holdings_dir: Path = Path("var/holdings")
    # Run reports from the last this-many days feed the advice.
    advise_lookback_days: int = Field(default=30, ge=1, le=365)
    max_suggestions: int = Field(default=5, ge=1, le=10)
    # A rejected suggestion isn't made again for this long.
    rejected_memory_days: int = Field(default=90, ge=1)

    theses_dir: Path = Path("theses")
    reports_dir: Path = Path("reports")
    proposals_dir: Path = Path("proposals")
    export_dir: Path = Path("exports")

    log_level: str = "INFO"
