"""LLM factory — OpenAI or Gemini via LangChain."""

from __future__ import annotations

from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel

from app.config import get_settings


@lru_cache
def get_llm(temperature: float = 0.3) -> BaseChatModel:
    """Return the configured chat model (OpenAI or Gemini)."""
    settings = get_settings()

    if settings.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not settings.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Set it in .env or switch LLM_PROVIDER=openai."
            )
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key,
            temperature=temperature,
        )

    from langchain_openai import ChatOpenAI

    if not settings.openai_api_key:
        raise ValueError(
            "OPENAI_API_KEY is missing. Set it in .env or switch LLM_PROVIDER=gemini."
        )
    return ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        temperature=temperature,
    )


def get_embeddings():
    """Return embedding model matching the configured provider."""
    settings = get_settings()

    if settings.llm_provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=settings.gemini_api_key,
        )

    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(api_key=settings.openai_api_key)
