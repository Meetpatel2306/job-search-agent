"""
Tool Registry - The Bridge Between LLM and Python Functions

WHAT THIS DOES:
Defines all available tools in TWO formats:

1. TOOL_SCHEMAS - JSON schemas describing the tools to the LLM.
   Groq's function-calling API uses these to know what tools exist,
   what arguments they take, and what they're for. The LLM will then
   output JSON saying "I want to call tool X with these args."

2. TOOL_FUNCTIONS - A Python dict mapping tool names to actual functions.
   When the LLM says "call search_jobs", our agent looks up the function
   here and runs it.

REMEMBER FROM Q&A #2:
The LLM does NOT actually call functions. It outputs a JSON request like:
    {"name": "search_jobs", "arguments": {"query": "Python", "location": "Mumbai"}}
Our agent code reads that, looks up "search_jobs" in TOOL_FUNCTIONS,
calls it with the args, and feeds the result back to the LLM.
"""

from app.tools.web_search import web_search
from app.tools.job_search import search_jobs
from app.tools.company_info import get_company_info
from app.tools.resume_match import resume_match
from app.tools.file_ops import save_shortlist


# ────────────────────────────────────────────────────────────────────
# TOOL SCHEMAS - These get sent to Groq's API as the `tools` parameter
# Format follows the OpenAI function-calling spec which Groq supports.
# ────────────────────────────────────────────────────────────────────

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_jobs",
            "description": (
                "Search for REMOTE job listings via Remotive (free, unlimited). "
                "Returns a trimmed list of matching remote jobs with title, company, "
                "required location (e.g. 'USA Only', 'Worldwide', 'Europe'), salary "
                "(if disclosed), and a short description. "
                "ALL JOBS ARE REMOTE - in-office jobs are NOT in this dataset. "
                "Use this when the user wants to find or filter remote job openings."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Job role or keywords (e.g. 'Python developer', 'AI engineer', 'FastAPI backend')",
                    },
                    "location": {
                        "type": "string",
                        "description": "Optional geographic restriction the job allows (e.g. 'USA', 'Europe', 'India', 'Worldwide'). Leave empty for all remote jobs.",
                    },
                    "num_results": {
                        "type": "integer",
                        "description": "How many jobs to return (default 10, max 50).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web for current information using Tavily. Use this for "
                "anything not covered by the other tools - latest news, salary ranges, "
                "industry trends, learning resources, etc."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query in plain English",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "How many results to return (max 5). Default 5.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_company_info",
            "description": (
                "Look up information about a company - reviews, size, culture, "
                "headquarters, recent news. Use this when the user asks about a "
                "specific company OR before recommending a job at that company."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "company": {
                        "type": "string",
                        "description": "The company name (e.g. 'TCS', 'Razorpay')",
                    },
                },
                "required": ["company"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "resume_match",
            "description": (
                "Analyze how well the user's saved resume (data/resume.txt) matches "
                "a given job description. Returns a 0-100 score, list of strengths, "
                "list of gaps, and an overall verdict. Use this whenever the user asks "
                "if they're a good fit for a role, or to filter jobs by relevance."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "job_description": {
                        "type": "string",
                        "description": "The job description text to compare against the resume",
                    },
                },
                "required": ["job_description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_shortlist",
            "description": (
                "Save a list of shortlisted jobs to data/shortlist.json so the user "
                "can review them later. The file is appended to, not overwritten. "
                "Use this when the user explicitly asks to save / bookmark / shortlist "
                "jobs they're interested in."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "jobs": {
                        "type": "array",
                        "description": "List of job objects (each with at minimum title, company, apply_url)",
                        "items": {"type": "object"},
                    },
                    "note": {
                        "type": "string",
                        "description": "Optional reason / context for shortlisting these jobs",
                    },
                },
                "required": ["jobs"],
            },
        },
    },
]


# ────────────────────────────────────────────────────────────────────
# TOOL FUNCTIONS - Maps the schema 'name' to the actual Python function
# The agent loop uses this to dispatch tool calls.
# ────────────────────────────────────────────────────────────────────

TOOL_FUNCTIONS = {
    "search_jobs": search_jobs,
    "web_search": web_search,
    "get_company_info": get_company_info,
    "resume_match": resume_match,
    "save_shortlist": save_shortlist,
}


def execute_tool(name: str, args: dict) -> dict:
    """
    Look up a tool by name and run it with the given arguments.

    This is the function the agent loop calls when the LLM has output
    a tool_call. It's separated out so we have ONE place that handles
    unknown tools, errors, and result formatting.

    Args:
        name: Tool name (must be a key in TOOL_FUNCTIONS)
        args: Dict of keyword arguments to pass to the tool

    Returns:
        Whatever the tool returned, OR an error dict.
    """
    if name not in TOOL_FUNCTIONS:
        return {"error": f"Unknown tool '{name}'. Available: {list(TOOL_FUNCTIONS.keys())}"}

    try:
        return TOOL_FUNCTIONS[name](**args)
    except TypeError as e:
        # The LLM passed wrong arguments
        return {"error": f"Bad arguments to {name}: {str(e)}"}
    except Exception as e:
        return {"error": f"Tool {name} crashed: {str(e)}"}
