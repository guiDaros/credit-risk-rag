"""Application settings, read from CREDITRAG_* environment variables and `.env`."""

from pathlib import Path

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

    @property
    def application_path(self) -> Path:
        return self.data_dir / "raw" / "application_train.csv"
