from pydantic_settings import BaseSettings
from typing import Literal


class Settings(BaseSettings):
    openrouter_api_key: str = ""
    llm_model: str = "qwen/qwen3-next-80b-a3b-instruct:free"
    embedding_model: str = "all-MiniLM-L6-v2"
    log_level: str = "INFO"
    wandb_project: str = "mindly-memory-agent"
    chromadb_path: str = "data/chromadb"
    sqlite_path: str = "data/memory.db"
    log_file: str = "data/log_file.log"
    max_history: int = 20
    retrieval_top_k: int = 5
    memory_importance_threshold: int = 3

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
