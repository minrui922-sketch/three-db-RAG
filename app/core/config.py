"""
Pydantic Settings with layered YAML + env var configuration.

Load order (last wins):
  1. config/default.yaml — baseline defaults
  2. config/{env}.yaml — environment-specific overrides (dev/staging/prod)
  3. Environment variables — secrets and runtime overrides
"""

import os
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _load_yaml_config(env: str = "dev") -> dict[str, Any]:
    """Load and merge YAML config files: default.yaml overridden by {env}.yaml."""
    config_dir = Path(__file__).parent.parent.parent / "config"

    merged: dict[str, Any] = {}

    # Layer 1: defaults
    default_path = config_dir / "default.yaml"
    if default_path.exists():
        with open(default_path, encoding="utf-8") as f:
            merged = yaml.safe_load(f) or {}

    # Layer 2: env-specific overrides
    env_path = config_dir / f"{env}.yaml"
    if env_path.exists():
        with open(env_path, encoding="utf-8") as f:
            env_config = yaml.safe_load(f) or {}
            _deep_merge(merged, env_config)

    return merged


def _load_dotenv() -> None:
    """Load .env file from project root into os.environ.

    Does NOT override already-set environment variables.
    """
    from pathlib import Path

    env_path = Path(__file__).parent.parent.parent / ".env"
    if not env_path.exists():
        return

    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key not in os.environ:
                os.environ[key] = value


def _deep_merge(base: dict, override: dict) -> None:
    """Recursively merge override into base (mutates base)."""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def _get_nested(d: dict, *keys: str) -> Any:
    """Safely traverse nested dict. Returns None if any key is missing."""
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k, {})
    return d if d != {} else None


class AppSettings(BaseSettings):
    """Application-level settings."""
    name: str = "Enterprise RAG Q&A System"
    version: str = "1.0.0"
    debug: bool = False
    secret_key: Optional[str] = None


class ServerSettings(BaseSettings):
    """Server/uvicorn settings."""
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    timeout_seconds: int = 60


class MySQLSettings(BaseSettings):
    """MySQL connection settings."""
    host: str = "localhost"
    port: int = 3306
    user: str = "raguser"
    password: Optional[str] = None
    database: str = "rag_qa"
    pool_size: int = 20
    max_overflow: int = 40
    pool_recycle: int = 3600
    echo: bool = False

    @property
    def dsn(self) -> str:
        return (
            f"mysql+asyncmy://{self.user}:{self.password}"
            f"@{self.host}:{self.port}/{self.database}"
        )


class RedisSettings(BaseSettings):
    """Redis connection settings."""
    host: str = "localhost"
    port: int = 6379
    password: Optional[str] = None
    db: int = 0
    pool_max_connections: int = 50
    highfreq_ttl_seconds: int = 604800
    session_ttl_seconds: int = 1800
    socket_timeout: int = 5


class MilvusSettings(BaseSettings):
    """Milvus connection and collection settings."""
    host: str = "localhost"
    port: int = 19530
    collection_name: str = "doc_chunks"
    dim: int = 1024
    metric_type: str = "COSINE"
    index_type: str = "HNSW"
    index_params: dict = Field(default_factory=lambda: {"M": 16, "efConstruction": 200})
    search_params: dict = Field(default_factory=lambda: {"ef": 64, "top_k": 20})


class ClassifierSettings(BaseSettings):
    """BERT classifier settings."""
    model_path: str = "models/bert_classifier/"
    model_name: str = "bert-base-chinese"
    max_length: int = 128
    threshold: float = 0.5
    batch_size: int = 32
    device: str = "cpu"


class EmbeddingSettings(BaseSettings):
    """BGE M3 embedding settings."""
    model_name: str = "BAAI/bge-m3"
    device: str = "cpu"
    batch_size: int = 32
    normalize: bool = True


class RerankerSettings(BaseSettings):
    """BGE Reranker settings."""
    model_name: str = "BAAI/bge-reranker-v2-m3"
    device: str = "cpu"
    top_k: int = 5
    batch_size: int = 16


class LLMSettings(BaseSettings):
    """LLM provider settings."""
    provider: str = "deepseek"   # "claude", "deepseek", "openai_compatible"
    model: str = "deepseek-chat"
    api_key: Optional[str] = None  # set via LLM_API_KEY env
    base_url: str = "https://api.deepseek.com/v1"
    max_tokens: int = 1024
    temperature: float = 0.3
    system_prompt: str = (
        "你是一个企业内部问答助手。请基于提供的上下文信息，准确、简洁地回答员工的问题。"
        "如果上下文信息不足以回答问题，请明确说明。"
    )


class ChunkingSettings(BaseSettings):
    """Document chunking settings."""
    strategy: str = "recursive_character"
    chunk_size: int = 512
    chunk_overlap: int = 50
    sliding_window_size: int = 512
    sliding_stride: int = 256
    min_chunk_length: int = 100
    long_doc_threshold: int = 50000


class LoggingSettings(BaseSettings):
    """Logging settings."""
    level: str = "INFO"
    format: str = "json"
    file: Optional[str] = "logs/app.log"


class MetricsSettings(BaseSettings):
    """Prometheus metrics settings."""
    enabled: bool = False
    prometheus_port: int = 9090


class Settings(BaseSettings):
    """Top-level settings aggregating all sub-settings."""

    model_config = SettingsConfigDict(
        env_nested_delimiter="__",
        extra="ignore",
    )

    app: AppSettings = Field(default_factory=AppSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)
    mysql: MySQLSettings = Field(default_factory=MySQLSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    milvus: MilvusSettings = Field(default_factory=MilvusSettings)
    classifier: ClassifierSettings = Field(default_factory=ClassifierSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    reranker: RerankerSettings = Field(default_factory=RerankerSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    metrics: MetricsSettings = Field(default_factory=MetricsSettings)

    @classmethod
    def load(cls, env: str | None = None) -> "Settings":
        """Load settings from YAML files + env vars.

        Args:
            env: Environment name (dev/staging/prod). Defaults to APP_ENV env var or 'dev'.

        Returns:
            Settings instance with all values resolved.
        """
        # Load .env file into os.environ BEFORE reading any values
        _load_dotenv()

        env = env or os.getenv("APP_ENV", "dev")
        yaml_config = _load_yaml_config(env)

        # Build nested Settings from YAML
        settings_data: dict[str, Any] = {}
        for section_name, section_cls in [
            ("app", AppSettings),
            ("server", ServerSettings),
            ("mysql", MySQLSettings),
            ("redis", RedisSettings),
            ("milvus", MilvusSettings),
            ("classifier", ClassifierSettings),
            ("embedding", EmbeddingSettings),
            ("reranker", RerankerSettings),
            ("llm", LLMSettings),
            ("chunking", ChunkingSettings),
            ("logging", LoggingSettings),
            ("metrics", MetricsSettings),
        ]:
            yaml_section = yaml_config.get(section_name, {})
            if isinstance(yaml_section, dict):
                settings_data[section_name] = section_cls(**yaml_section)
            else:
                settings_data[section_name] = section_cls()

        settings = cls(**settings_data)

        # Layer 3: Environment variable overrides (highest priority)
        _apply_env_overrides(settings)

        return settings


def _apply_env_overrides(settings: Settings) -> None:
    """Apply environment variable overrides to the settings object."""
    env_mappings = [
        ("APP_SECRET_KEY", settings.app, "secret_key"),
        ("APP_DEBUG", settings.app, "debug"),
        ("MYSQL_HOST", settings.mysql, "host"),
        ("MYSQL_PORT", settings.mysql, "port"),
        ("MYSQL_USER", settings.mysql, "user"),
        ("MYSQL_PASSWORD", settings.mysql, "password"),
        ("MYSQL_DATABASE", settings.mysql, "database"),
        ("REDIS_HOST", settings.redis, "host"),
        ("REDIS_PORT", settings.redis, "port"),
        ("REDIS_PASSWORD", settings.redis, "password"),
        ("MILVUS_HOST", settings.milvus, "host"),
        ("MILVUS_PORT", settings.milvus, "port"),
        ("LLM_PROVIDER", settings.llm, "provider"),
        ("LLM_API_KEY", settings.llm, "api_key"),
        ("LLM_MODEL", settings.llm, "model"),
        ("LLM_BASE_URL", settings.llm, "base_url"),
        ("LLM_MAX_TOKENS", settings.llm, "max_tokens"),
        ("LLM_TEMPERATURE", settings.llm, "temperature"),
    ]

    for env_var, obj, attr in env_mappings:
        value = os.getenv(env_var)
        if value is not None:
            current = getattr(obj, attr, None)
            # Bool MUST come before int because bool is a subclass of int
            if isinstance(current, bool):
                value = value.lower() in ("true", "1", "yes")  # type: ignore[assignment]
            elif isinstance(current, int):
                value = int(value)  # type: ignore[assignment]
            setattr(obj, attr, value)


# Singleton instance — load once at startup
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Get the singleton Settings instance. Loads on first call."""
    global _settings
    if _settings is None:
        _settings = Settings.load()
    return _settings


def reload_settings(env: str | None = None) -> Settings:
    """Force reload settings (useful for tests)."""
    global _settings
    _settings = Settings.load(env=env)
    return _settings
