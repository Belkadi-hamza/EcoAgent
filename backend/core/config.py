from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "EcoAgent"
    app_env: str = "development"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    llm_provider: str = "openai"
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    openai_max_tokens_per_request: int = Field(default=500, gt=0)
    max_cost_per_request: float = Field(default=0.05, gt=0)
    openai_input_cost_per_million_tokens: float = Field(default=0.15, ge=0)
    openai_output_cost_per_million_tokens: float = Field(default=0.60, ge=0)

    database_url: str | None = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
