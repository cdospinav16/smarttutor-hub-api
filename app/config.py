import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv()


class Config:
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    
    MAX_UPLOAD_SIZE = 50 * 1024 * 1024
    ALLOWED_EXTENSIONS = {".pdf"}
    
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    TOP_K_RETRIEVAL = 4
    
    EMBEDDING_MODEL = "text-embedding-3-small"
    LLM_MODEL = "gpt-4o-mini"
    LLM_TEMPERATURE = 0.7
    
    UPLOADS_DIR = BASE_DIR / "app" / "uploads"
    CHROMA_DB_DIR = BASE_DIR / "chroma_db"
    
    CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")
    
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")