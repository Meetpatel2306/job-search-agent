"""
Job Search Tool (powered by Remotive)

WHAT THIS DOES:
Searches for remote job listings using the Remotive API.

WHY REMOTIVE?
- Completely FREE - no API key, no signup, no rate limits
- Real remote jobs from real companies (Stripe, GitHub, Atlassian, etc.)
- Returns clean JSON
- Maintained, up-to-date data
- Endpoint: https://remotive.com/api/remote-jobs

LIMITATIONS:
- Remote jobs only - won't find in-office Mumbai/Bangalore listings
- Smaller dataset than LinkedIn/Indeed (~2000 active jobs at any time)
- No salary on most listings (Remotive doesn't enforce employer disclosure)

TOKEN OPTIMIZATION (Q&A #5):
Remotive returns up to 100 jobs per call, each with a long HTML description
(can be 10KB+). Sending all of that to the LLM would blow the context. So we:
1. Filter by query/location BEFORE trimming
2. Cap to num_results (default 10)
3. Strip each job to: title, company, location, salary, posted date,
   a 250-char plain-text snippet, and the apply URL
4. Strip HTML tags from the description before snippeting
"""

import re
import requests


REMOTIVE_ENDPOINT = "https://remotive.com/api/remote-jobs"
HTML_TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")


def search_jobs(
    query: str,
    location: str = "",
    page: int = 1,  # kept for API compatibility but Remotive doesn't paginate
    num_results: int = 10,
) -> dict:
    """
    Search for remote job listings matching the query.

    The agent calls this tool when the user wants to find jobs.
    Returns a TRIMMED list of jobs to keep the LLM context small.

    Args:
        query: Job role / title (e.g. "Python developer", "AI engineer")
        location: Country/region filter (e.g. "USA", "Europe", "Worldwide")
                  Note: Remotive jobs are all remote, so location is a soft filter
        page: Ignored (Remotive returns all matches in one call)
        num_results: How many jobs to return (default 10, max 50)

    Returns:
        Dict with 'query', 'count', and 'jobs' (list of trimmed job dicts)
        On error, returns {'error': '...'}
    """
    # Cap num_results to keep token usage in check
    num_results = max(1, min(num_results, 50))

    # ── Pick a SINGLE search keyword for Remotive ─────────────
    # Remotive's `search` param does substring matching but only returns
    # results for SINGLE-WORD queries. "Python developer" returns 0,
    # but "python" returns matches. We pick the most distinctive word
    # from the query (longest non-stopword) and filter the rest in Python.
    STOPWORDS = {
        "developer", "engineer", "engineering", "senior", "junior", "lead",
        "principal", "staff", "mid", "intern", "remote", "fulltime", "full",
        "time", "part", "contract", "freelance", "the", "a", "an", "and",
        "or", "for", "with", "in", "at", "of", "to",
    }
    words = [w.lower().strip() for w in query.split() if w.strip()]
    # Prefer specific tech keywords (non-stopwords); fall back to first word
    candidates = [w for w in words if w not in STOPWORDS]
    primary_keyword = candidates[0] if candidates else (words[0] if words else query)

    # All other words become a secondary in-memory filter
    extra_filters = [w for w in words if w != primary_keyword]

    try:
        response = requests.get(
            REMOTIVE_ENDPOINT,
            params={"search": primary_keyword},
            timeout=20,
            headers={
                # Some networks block the default Python user-agent
                "User-Agent": "JobSearchAgent/1.0 (educational project)",
            },
        )
        response.raise_for_status()
        data = response.json()

        raw_jobs = data.get("jobs", [])

        # ── Apply extra word filters (substring match in title or tags) ──
        # E.g. for "AI engineer" we searched 'ai' on Remotive, then here
        # we keep only jobs that ALSO mention 'engineer' somewhere relevant.
        if extra_filters:
            def matches_extras(job: dict) -> bool:
                haystack = " ".join([
                    (job.get("title", "") or ""),
                    (job.get("category", "") or ""),
                    " ".join(job.get("tags", []) or []),
                ]).lower()
                return all(f in haystack for f in extra_filters)
            raw_jobs = [j for j in raw_jobs if matches_extras(j)]

        # ── Optional location filter (case-insensitive substring match) ──
        # Remotive's 'candidate_required_location' is a string like
        # "USA Only", "Worldwide", "Europe", "Anywhere", "Asia", "EMEA".
        # We expand the user's location to include synonyms that the API uses.
        location_used = True  # default: no filter requested -> count as "applied"
        if location:
            location_used = False  # will flip to True if filter matched anything
            loc_lower = location.lower().strip()

            # Map common region inputs to all the strings Remotive may use.
            # E.g. "India" maps to ['india', 'asia', 'worldwide', 'anywhere'].
            LOCATION_ALIASES = {
                "india":     ["india", "asia", "worldwide", "anywhere", "global"],
                "asia":      ["asia", "worldwide", "anywhere", "global"],
                "usa":       ["usa", "us ", "united states", "north america", "americas", "worldwide", "anywhere"],
                "us":        ["usa", "us ", "united states", "north america", "americas", "worldwide", "anywhere"],
                "uk":        ["uk", "united kingdom", "britain", "europe", "emea", "worldwide", "anywhere"],
                "europe":    ["europe", "eu ", "emea", "worldwide", "anywhere"],
                "remote":    [""],  # any
                "worldwide": [""],  # any
                "anywhere":  [""],  # any
            }
            search_terms = LOCATION_ALIASES.get(loc_lower, [loc_lower])

            filtered = [
                j for j in raw_jobs
                if any(
                    term in (j.get("candidate_required_location", "") or "").lower()
                    for term in search_terms
                )
                or loc_lower in (j.get("company_name", "") or "").lower()
            ]

            # ── FALLBACK: if location filter killed all results, drop it ──
            # Better to return some jobs than zero. The LLM can re-rank.
            if filtered:
                raw_jobs = filtered
                location_used = True
            # else: keep raw_jobs unfiltered, location_used stays False

        # ── TRIM EACH JOB to keep LLM context small (Q&A #5) ────
        trimmed_jobs = []
        for job in raw_jobs[:num_results]:
            # Strip HTML tags from description, collapse whitespace
            raw_desc = job.get("description", "") or ""
            clean_desc = HTML_TAG_RE.sub(" ", raw_desc)
            clean_desc = WHITESPACE_RE.sub(" ", clean_desc).strip()

            trimmed_jobs.append(
                {
                    "title": job.get("title", "Unknown"),
                    "company": job.get("company_name", "Unknown"),
                    "location": job.get("candidate_required_location", "Worldwide"),
                    "category": job.get("category", ""),
                    "employment_type": job.get("job_type", "full_time"),
                    "is_remote": True,  # Remotive = all remote by definition
                    "posted": (job.get("publication_date", "") or "")[:10],
                    "salary": job.get("salary", "") or "Not disclosed",
                    # Snippet only - NOT the full description
                    "description_snippet": (
                        clean_desc[:250] + ("..." if len(clean_desc) > 250 else "")
                    ),
                    "apply_url": job.get("url", ""),
                }
            )

        return {
            "query": query,
            "location_requested": location or "any",
            "location_applied": location_used,
            "count": len(trimmed_jobs),
            "note": (
                None
                if (not location or location_used)
                else f"No jobs matched location='{location}'. Returning all worldwide remote matches instead."
            ),
            "jobs": trimmed_jobs,
        }

    except requests.RequestException as e:
        return {"error": f"Job search failed: {str(e)}"}
