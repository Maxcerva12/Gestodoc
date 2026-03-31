from pydantic_settings import BaseSettings
from functools import lru_cache
import os

class Settings(BaseSettings):
    openai_api_key: str = ""
    model_name: str = "gpt-4o-mini"
    chroma_persist_dir: str = "./data/chroma"
    sqlite_db_path: str = "./data/documents.db"
    upload_dir: str = "./data/uploads"
    embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2"
    max_chunk_size: int = 1000
    chunk_overlap: int = 100
    top_k_retrieval: int = 10

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

@lru_cache()
def get_settings() -> Settings:
    return Settings()

def ensure_dirs():
    s = get_settings()
    for d in [s.chroma_persist_dir, s.upload_dir, os.path.dirname(s.sqlite_db_path)]:
        os.makedirs(d, exist_ok=True)
