import logging
from typing import Optional

from langchain_openai import OpenAIEmbeddings, ChatOpenAI

from app.config import Config

logger = logging.getLogger(__name__)


def get_embedding_model():
    provider = Config.EMBEDDING_PROVIDER.lower()

    if provider == "openrouter":
        logger.info(f"Using OpenRouter embeddings: {Config.EMBEDDING_MODEL}")
        return OpenAIEmbeddings(
            model=Config.EMBEDDING_MODEL,
            openai_api_key=Config.OPENROUTER_API_KEY,
            openai_api_base="https://openrouter.ai/api/v1"
        )
    elif provider == "openai":
        logger.info(f"Using OpenAI embeddings: {Config.EMBEDDING_MODEL}")
        return OpenAIEmbeddings(
            model=Config.EMBEDDING_MODEL,
            openai_api_key=Config.OPENAI_API_KEY
        )
    else:
        raise ValueError(f"Unknown embedding provider: {provider}")


def get_llm_model():
    provider = Config.LLM_PROVIDER.lower()

    if provider == "openrouter":
        logger.info(f"Using OpenRouter LLM: {Config.LLM_MODEL}")
        return ChatOpenAI(
            model=Config.LLM_MODEL,
            temperature=Config.LLM_TEMPERATURE,
            openai_api_key=Config.OPENROUTER_API_KEY,
            openai_api_base="https://openrouter.ai/api/v1"
        )
    elif provider == "openai":
        logger.info(f"Using OpenAI LLM: {Config.LLM_MODEL}")
        return ChatOpenAI(
            model=Config.LLM_MODEL,
            temperature=Config.LLM_TEMPERATURE,
            openai_api_key=Config.OPENAI_API_KEY
        )
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")