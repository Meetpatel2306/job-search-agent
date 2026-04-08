"""
Company Info Tool

WHAT THIS DOES:
Researches a company by combining web search results into a quick brief.
Internally just calls our web_search tool with a focused query like
"<company> overview reviews glassdoor".

WHY A SEPARATE TOOL?
The agent could just call web_search directly, but giving it a dedicated
get_company_info tool:
1. Helps the LLM understand its options at a glance
2. Lets us craft the search query in one place
3. Makes the agent's reasoning trace cleaner ("called get_company_info"
   reads better than "called web_search with query=...")
"""

from app.tools.web_search import web_search


def get_company_info(company: str) -> dict:
    """
    Research a company - reviews, size, culture, recent news.

    Builds a multi-angle web search query and returns trimmed results
    that the LLM can use to summarize the company.

    Args:
        company: Company name (e.g. "TCS", "Infosys", "Razorpay")

    Returns:
        Dict with the search query and a list of result snippets,
        OR an error dict.
    """
    # Craft a query that hits Glassdoor/LinkedIn/news indirectly via Tavily
    # We don't scrape those sites, but Tavily's index includes them.
    query = (
        f"{company} company overview reviews employee experience culture "
        f"glassdoor linkedin headquarters size"
    )

    result = web_search(query=query, max_results=5)

    if "error" in result:
        return result

    return {
        "company": company,
        "query": query,
        "info_sources": result.get("results", []),
        "count": result.get("count", 0),
    }
