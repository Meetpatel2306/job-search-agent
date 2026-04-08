"""
File Operations Tool

WHAT THIS DOES:
Lets the agent save shortlisted jobs to a local JSON file so the user
can review them later. This gives the agent the ability to PERSIST work,
which is what makes it more useful than a one-shot chatbot.

WHY JSON?
- Easy to read in any text editor
- Easy to load back into Python or JavaScript
- Survives across agent sessions (no database needed)
"""

import os
import json
from datetime import datetime
from app.core.config import settings


def save_shortlist(jobs: list[dict], note: str = "") -> dict:
    """
    Save a list of shortlisted jobs to data/shortlist.json.

    The file is APPENDED to (not overwritten), so the user builds
    up a running list across multiple agent conversations.

    Args:
        jobs: List of job dicts (each should have at least title, company, url)
        note: Optional note from the user / agent about WHY these were shortlisted

    Returns:
        Dict with 'saved' count and 'file_path'
    """
    if not jobs:
        return {"error": "No jobs provided to save."}

    os.makedirs(settings.data_dir, exist_ok=True)
    file_path = os.path.join(settings.data_dir, "shortlist.json")

    # Load existing shortlist (if any) so we APPEND, not overwrite
    existing: list[dict] = []
    if os.path.exists(file_path):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except (json.JSONDecodeError, OSError):
            existing = []

    # Wrap each new job with metadata about when it was saved
    timestamp = datetime.now().isoformat(timespec="seconds")
    new_entries = [
        {
            "saved_at": timestamp,
            "note": note,
            **job,
        }
        for job in jobs
    ]

    combined = existing + new_entries

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)

    return {
        "saved": len(new_entries),
        "total_in_shortlist": len(combined),
        "file_path": file_path,
    }
