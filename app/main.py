import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.config import Config

logging.basicConfig(
    level=getattr(logging, Config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="SmartTutor Hub API",
    version="1.0.0",
    description="Backend API for SmartTutor Hub - RAG-based academic assistant"
)

origins = Config.CORS_ORIGINS if Config.CORS_ORIGINS != ["*"] else ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True if origins != ["*"] else False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)

app.include_router(router, prefix="/api", tags=["documents"])


@app.on_event("startup")
async def startup_event():
    logger.info("Starting SmartTutor Hub API")
    Config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    Config.CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )


@app.get("/health")
async def health_check():
    return {"status": "healthy", "message": "SmartTutor Hub API is running"}


@app.get("/")
async def root():
    return {"message": "Welcome to SmartTutor Hub API"}