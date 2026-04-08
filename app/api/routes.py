"""
API Routes for Job Search Agent

ENDPOINTS:
- POST /api/chat   - Send a message to the agent, get a final answer + reasoning steps
- GET  /api/health - Health check
- GET  /api/shortlist - Read the current shortlist.json
- POST /api/resume - Save the user's resume text to data/resume.txt
"""

import os
from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel
from app.models.schemas import ChatRequest, ChatResponse
from app.core.agent import run_agent
from app.core.config import settings


router = APIRouter(prefix="/api")


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a message to the AI Job Search Agent.

    The agent will run its ReAct loop (calling tools as needed) and
    return the final answer along with all intermediate reasoning steps.
    """
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    result = run_agent(request.message)
    return ChatResponse(**result)


@router.get("/health")
async def health():
    """Simple health check."""
    return {
        "status": "healthy",
        "message": "Job Search Agent API is running",
        "groq_configured": bool(settings.groq_api_key),
        "remotive_configured": True,  # Remotive needs no key - always available
        "tavily_configured": bool(
            settings.tavily_api_key and not settings.tavily_api_key.startswith("your_")
        ),
    }


@router.get("/shortlist")
async def get_shortlist():
    """Return the current shortlist of saved jobs."""
    import json
    file_path = os.path.join(settings.data_dir, "shortlist.json")
    if not os.path.exists(file_path):
        return {"jobs": [], "count": 0}
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            jobs = json.load(f)
        return {"jobs": jobs, "count": len(jobs)}
    except (json.JSONDecodeError, OSError) as e:
        raise HTTPException(status_code=500, detail=f"Failed to read shortlist: {e}")


class ResumeRequest(BaseModel):
    """Request body for /api/resume endpoint."""
    text: str


@router.post("/resume")
async def save_resume(request: ResumeRequest):
    """
    Save the user's resume text to data/resume.txt.

    This is what the resume_match tool reads from. The frontend lets
    the user paste their resume here without dealing with file uploads.
    """
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Resume text cannot be empty.")

    os.makedirs(settings.data_dir, exist_ok=True)
    file_path = os.path.join(settings.data_dir, "resume.txt")
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(request.text)

    return {
        "message": "Resume saved successfully",
        "file_path": file_path,
        "char_count": len(request.text),
    }


@router.get("/resume")
async def get_resume():
    """Return the currently saved resume (or empty string)."""
    file_path = os.path.join(settings.data_dir, "resume.txt")
    if not os.path.exists(file_path):
        return {"text": "", "exists": False}
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    return {"text": text, "exists": bool(text.strip())}


@router.post("/resume/upload")
async def upload_resume(file: UploadFile = File(...)):
    """
    Upload a resume file (PDF or TXT) and extract its text.

    The text is saved to data/resume.txt and used by the resume_match tool.
    PDFs are parsed with PyMuPDF (reusing Project 1's approach).
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")

    name_lower = file.filename.lower()
    if not (name_lower.endswith(".pdf") or name_lower.endswith(".txt")):
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported.",
        )

    # Read raw file bytes
    raw = await file.read()

    # Extract text based on file type
    if name_lower.endswith(".pdf"):
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(stream=raw, filetype="pdf")
            text = "\n".join(page.get_text() for page in doc)
            doc.close()
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to parse PDF: {e}")
    else:  # .txt
        try:
            text = raw.decode("utf-8", errors="replace")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to read text file: {e}")

    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="No text could be extracted from the file.",
        )

    # Save to data/resume.txt
    os.makedirs(settings.data_dir, exist_ok=True)
    file_path = os.path.join(settings.data_dir, "resume.txt")
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(text)

    return {
        "message": f"Resume extracted from {file.filename}",
        "filename": file.filename,
        "char_count": len(text),
        "preview": text[:200],
    }


@router.delete("/resume")
async def delete_resume():
    """Delete the saved resume."""
    file_path = os.path.join(settings.data_dir, "resume.txt")
    if os.path.exists(file_path):
        os.remove(file_path)
    return {"message": "Resume deleted"}
