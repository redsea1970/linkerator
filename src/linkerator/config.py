from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, SecretStr


class Settings(BaseSettings):
    """Конфигурация приложения через переменные окружения."""
    
    # OpenAI
    openai_api_key: Optional[SecretStr] = Field(None, validation_alias="OPENAI_API_KEY")
    openai_model: str = Field("gpt-3.5-turbo", validation_alias="OPENAI_MODEL")
    
    # Краулер
    crawl_delay: float = Field(1.0, validation_alias="CRAWL_DELAY")  # politeness policy
    max_pages: int = Field(50, validation_alias="MAX_PAGES")
    request_timeout: int = Field(30, validation_alias="REQUEST_TIMEOUT")
    user_agent: str = Field(
        "LinkeratorBot/1.0 (+https://github.com/yourusername/linkerator)",
        validation_alias="USER_AGENT"
    )
    
    # Векторизатор
    embedding_model: str = Field(
        "all-MiniLM-L6-v2",
        validation_alias="EMBEDDING_MODEL"
    )
    embedding_dimension: int = Field(384, validation_alias="EMBEDDING_DIMENSION")
    
    # Графовый движок
    similarity_top_k: int = Field(5, validation_alias="SIMILARITY_TOP_K")
    similarity_threshold: float = Field(0.5, validation_alias="SIMILARITY_THRESHOLD")
    
    # Логирование
    log_level: str = Field("INFO", validation_alias="LOG_LEVEL")
    log_format: str = Field("json", validation_alias="LOG_FORMAT")
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )


# Глобальный экземпляр конфигурации
settings = Settings()
