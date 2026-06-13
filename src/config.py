from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openrouter_api_key: str = ""
    llm_model: str = "qwen/qwen3-next-80b-a3b-instruct:free"
    log_level: str = "INFO"
    wandb_project: str = "mindly-memory-agent"
    mem0_path: str = "data/mem0"
    log_file: str = "data/log_file.log"
    max_history: int = 20
    retrieval_top_k: int = 5

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "allow"


settings = Settings()
