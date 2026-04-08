"""
Job Search Agent - FastAPI Entry Point

PROJECT 2 of Meet's AI portfolio.

WHAT IS THIS?
An AI Agent that helps you find jobs, research companies, and match
your resume against job descriptions - all by autonomously calling
tools (JSearch API, Tavily web search, etc.) in a ReAct loop.

KEY DIFFERENCE FROM PROJECT 1 (RAG Chatbot):
- RAG Chatbot: ONE shot - takes a question, retrieves chunks, generates answer
- Agent: MULTI-step - reasons, calls tools, observes, reasons again, until done

HOW TO RUN:
    conda activate rag-chatbot      # reusing the env from Project 1
    cd job-search-agent
    uvicorn app.main:app --reload

Then open:
- http://localhost:8001/docs   - Swagger UI
- http://localhost:3001        - Frontend (run separately)
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router


app = FastAPI(
    title="AI Job Search Agent",
    description=(
        "An autonomous AI agent that finds jobs, researches companies, "
        "and matches your resume against opportunities. Built with FastAPI, "
        "Groq Llama 3.3, JSearch, Tavily, and the ReAct pattern."
    ),
    version="1.0.0",
)

# Allow Next.js frontend to call the API
# We use port 3001 for this project's frontend (Project 1 uses 3000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/")
async def root():
    """Root endpoint with quick info."""
    return {
        "app": "AI Job Search Agent",
        "version": "1.0.0",
        "docs": "Visit /docs for the Swagger UI",
        "endpoints": {
            "chat": "POST /api/chat - Send a message to the agent",
            "health": "GET /api/health - Health check",
            "shortlist": "GET /api/shortlist - View saved jobs",
            "resume": "GET/POST /api/resume - Get or save your resume text",
        },
    }
