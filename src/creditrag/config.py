"""Application settings, read from CREDITRAG_* environment variables and `.env`."""

from pathlib import Path
from typing import Literal

from pydantic import PositiveFloat, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CREDITRAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: Path = Path("data")
    model_dir: Path = Path("models")
    random_state: int = 42
    llm_provider: Literal["ollama", "anthropic"] = "ollama"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "hf.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF:Q4_K_M"
    # Seconds. The first request also loads the model, which is slow without a GPU.
    ollama_timeout: PositiveFloat = 300
    # Used only when llm_provider is "anthropic".
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-opus-5-5"

    @property
    def application_path(self) -> Path:
        return self.data_dir / "raw" / "application_train.csv"

    @property
    def docs_dir(self) -> Path:
        return self.data_dir / "docs"

    @property
    def questions_path(self) -> Path:
        return self.data_dir / "eval" / "questions.jsonl"

    @property
    def index_dir(self) -> Path:
        return self.model_dir / "rag"
