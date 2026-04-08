"""
Web Search Tool (powered by Tavily)

WHAT THIS DOES:
Searches the web for current information using Tavily API.
Tavily is an AI-optimized search engine that returns clean, summarized
results perfect for feeding into an LLM (no scraping HTML or stripping ads).

WHY TAVILY?
- Free tier: 1000 searches/month
- Returns clean, ranked text snippets (not raw HTML)
- Designed specifically for LLM agents
- Faster than scraping Google
- Legal (uses their own crawler index)

GET YOUR FREE KEY: https://tavily.com
"""

import requests
from app.core.config import settings


TAVILY_ENDPOINT = "https://api.tavily.com/search"


def web_search(query: str, max_results: int = 5) -> dict:
    """
    Search the web for the given query.

    The agent calls this tool when it needs current information that
    isn't in the LLM's training data (e.g., latest job market trends,
    company news, salary benchmarks).

    TOKEN OPTIMIZATION:
    We trim each result to title + 200-char snippet so the LLM doesn't
    drown in 50KB of HTML. This is "filter results before sending back"
    that we covered in Q&A #5.

    Args:
        query: The search query (e.g. "Python developer salary Mumbai 2026")
        max_results: How many results to return (default 5)

    Returns:
        Dict with 'query' and 'results' (list of {title, url, snippet})
    """
    if not settings.tavily_api_key or settings.tavily_api_key.startswith("your_"):
        return {
            "error": "TAVILY_API_KEY is not set. Get a free key at https://tavily.com"
        }

    try:
        response = requests.post(
            TAVILY_ENDPOINT,
            json={
                "api_key": settings.tavily_api_key,
                "query": query,
                "max_results": max_results,
                "search_depth": "basic",  # 'advanced' costs more credits
                "include_answer": False,  # we just want sources, not Tavily's summary
            },
            timeout=15,
        )
        response.raise_for_status()
        data = response.json()

        # Trim each result so we don't blow the LLM's context window
        trimmed = [
            {
                "title": r.get("title", "")[:120],
                "url": r.get("url", ""),
                "snippet": r.get("content", "")[:300],  # cap at 300 chars
            }
            for r in data.get("results", [])[:max_results]
        ]

        return {
            "query": query,
            "results": trimmed,
            "count": len(trimmed),
        }

    except requests.RequestException as e:
        return {"error": f"Web search failed: {str(e)}"}
