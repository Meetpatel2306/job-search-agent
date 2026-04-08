"""
Application Configuration

Loads settings from .env file using pydantic-settings.
This is the same pattern we used in Project 1 (RAG Chatbot).
"""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """
    Settings loaded from environment variables / .env file.

    Required:
    - GROQ_API_KEY: For the LLM (already set up from Project 1)

    Optional:
    - TAVILY_API_KEY: For web_search / get_company_info tools (free 1000/mo at tavily.com)
    - max_iterations: Max ReAct loop iterations (prevents infinite loops)
    - data_dir: Where to save shortlisted jobs

    NOTE: search_jobs uses Remotive (https://remotive.com/api) which needs
    NO API key, so there's nothing to configure for it.
    """

    groq_api_key: str = ""
    jsearch_api_key: str = ""  # legacy/unused - kept so old .env doesn't break parsing
    tavily_api_key: str = ""
    max_iterations: int = 10
    data_dir: str = "./data"

    class Config:
        env_file = ".env"


settings = Settings()
