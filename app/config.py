from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "AgentDesk API"
    debug: bool = True

    # Azure OpenAI
    azure_openai_endpoint: str | None = None
    azure_openai_api_key: str | None = None
    azure_openai_deployment: str | None = None
    azure_openai_mini_deployment: str | None = None
    azure_openai_api_version: str = "2024-02-15-preview"
    azure_openai_embedding_deployment: str | None = None

    database_url: str | None = None

    frontend_origin: str | None = None

    class Config:
        env_file = ".env"


settings = Settings()
