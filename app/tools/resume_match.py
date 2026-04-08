"""
Resume Match Tool

WHAT THIS DOES:
Loads the user's resume from a local file (resume.txt) and uses the LLM
to score how well it matches a given job description, plus list strengths
and gaps.

WHY KEEP IT SIMPLE?
We could use embeddings + cosine similarity (like we did in Project 1's RAG
chatbot) to compute a numerical similarity score. But for an agent, having
the LLM directly compare text is more useful because it can EXPLAIN the
match (not just give a number). The agent's final answer will be richer.

HOW THE USER PROVIDES THEIR RESUME:
For now, the user puts their resume text in `data/resume.txt`. In a future
version we could let them upload a PDF and extract text using PyMuPDF
(reusing code from Project 1).
"""

import os
from groq import Groq
from app.core.config import settings


# Reuse the same Groq client setup from Project 1
_client = Groq(api_key=settings.groq_api_key)


def resume_match(job_description: str) -> dict:
    """
    Score how well the user's resume matches a job description.

    Reads `data/resume.txt`, sends it + the job description to the LLM,
    and asks for: an overall score, key strengths, and gaps.

    Args:
        job_description: The full or partial job description text

    Returns:
        Dict with 'score', 'strengths', 'gaps', and 'verdict'
        On error (e.g. resume.txt missing): {'error': '...'}
    """
    resume_path = os.path.join(settings.data_dir, "resume.txt")

    if not os.path.exists(resume_path):
        return {
            "error": (
                f"No resume found at {resume_path}. Please save your resume "
                f"as plain text in data/resume.txt"
            )
        }

    with open(resume_path, "r", encoding="utf-8") as f:
        resume_text = f.read()

    # Cap resume + job description to avoid blowing the context
    # Most resumes are < 5KB, but be safe
    resume_text = resume_text[:5000]
    job_description = job_description[:3000]

    prompt = f"""You are a professional career advisor. Compare the candidate's resume \
against the job description and provide an honest assessment.

CANDIDATE RESUME:
{resume_text}

JOB DESCRIPTION:
{job_description}

Respond in this EXACT format (do not add anything else):
SCORE: <number 0-100>
STRENGTHS:
- <strength 1>
- <strength 2>
- <strength 3>
GAPS:
- <gap 1>
- <gap 2>
VERDICT: <one sentence overall recommendation>"""

    try:
        response = _client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=500,
        )
        raw = response.choices[0].message.content
        return _parse_match_response(raw)

    except Exception as e:
        return {"error": f"Resume match failed: {str(e)}"}


def _parse_match_response(raw: str) -> dict:
    """
    Parse the LLM's structured response into a dict.

    The LLM was prompted to use a strict format, but we still parse
    defensively in case it deviates slightly.
    """
    score = 0
    strengths: list[str] = []
    gaps: list[str] = []
    verdict = ""

    section = None
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("SCORE:"):
            try:
                score = int("".join(c for c in line.split(":", 1)[1] if c.isdigit()))
            except (ValueError, IndexError):
                score = 0
        elif line.startswith("STRENGTHS:"):
            section = "strengths"
        elif line.startswith("GAPS:"):
            section = "gaps"
        elif line.startswith("VERDICT:"):
            section = None
            verdict = line.split(":", 1)[1].strip()
        elif line.startswith("-") and section == "strengths":
            strengths.append(line.lstrip("- ").strip())
        elif line.startswith("-") and section == "gaps":
            gaps.append(line.lstrip("- ").strip())

    return {
        "score": score,
        "strengths": strengths,
        "gaps": gaps,
        "verdict": verdict or "No verdict provided.",
    }
