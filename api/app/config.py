from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Read from environment variables. The default matches docker-compose.yml."""

    model_config = SettingsConfigDict(extra="ignore")

    database_url: str = (
        "postgresql://clausedesk:clausedesk-local@localhost:5433/clausedesk"
    )


settings = Settings()
