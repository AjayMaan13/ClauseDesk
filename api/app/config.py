from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Read from environment variables. The default matches docker-compose.yml."""

    model_config = SettingsConfigDict(extra="ignore")

    database_url: str = (
        "postgresql://clausedesk:clausedesk-local@localhost:5433/clausedesk"
    )
    openrouter_api_key: SecretStr = SecretStr("")
    session_secret: SecretStr = SecretStr("")
    demo_password: SecretStr = SecretStr("")


settings = Settings()
