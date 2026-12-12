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
    # Most the demo may spend on model calls in any rolling 24 hours (0 = no limit).
    daily_budget_usd: float = 1.0
    # True only behind a proxy you control (Azure sets X-Forwarded-For): then the
    # login limit counts the address in that header instead of the proxy's own.
    trust_proxy: bool = False


settings = Settings()
