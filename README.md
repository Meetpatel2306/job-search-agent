# AI Job Search Agent

> An autonomous AI agent that finds remote jobs, researches companies, and matches your resume against opportunities — all by reasoning step-by-step and calling real tools (Remotive, Tavily) in a ReAct loop.

![Tech](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white) ![Next.js](https://img.shields.io/badge/Next.js-000000?style=flat&logo=next.js&logoColor=white) ![Groq](https://img.shields.io/badge/Groq-Llama%204-orange?style=flat) ![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat&logo=python&logoColor=white)

---

## What makes this different from a chatbot?

| Normal Chatbot | This Agent |
|---|---|
| Takes a question → returns text | Takes a goal → reasons → calls tools → observes → reasons again |
| Knows only training data | Pulls **live data** from JSearch, Tavily, your resume |
| One-shot response | Multi-step ReAct loop (up to 10 iterations) |
| No actions | Can save shortlists, score resumes, fetch company info |

This is the **ReAct pattern** (Reason + Act) — the foundation of modern agent frameworks like LangChain Agents, AutoGPT, and Claude Code itself.

---

## Architecture

```
User: "Find me Python jobs in Mumbai and tell me which fits my resume best"
   │
   ▼
┌──────────────────────────┐
│  FastAPI /api/chat       │
└────────────┬─────────────┘
             ▼
┌──────────────────────────────────────────────┐
│  ReAct Agent Loop (max 10 iterations)        │
│                                              │
│  Iteration 1                                 │
│   ├─ THOUGHT: "I need to search for jobs"    │
│   ├─ ACTION:  search_jobs("Python","Mumbai") │
│   └─ OBSERVATION: 8 jobs found               │
│                                              │
│  Iteration 2                                 │
│   ├─ THOUGHT: "Let me score the top one     │
│   │            against the user's resume"    │
│   ├─ ACTION:  resume_match(job_description)  │
│   └─ OBSERVATION: Score 87/100               │
│                                              │
│  Iteration 3                                 │
│   └─ FINAL ANSWER: "Found 8 jobs. The best  │
│                     match is X with score   │
│                     87/100 because..."      │
└──────────────────────────────────────────────┘
```

---

## Tools the agent has

| Tool | What it does | Powered by |
|---|---|---|
| `search_jobs(query, location)` | Find jobs on LinkedIn / Indeed / Glassdoor | JSearch API (RapidAPI) |
| `web_search(query)` | General web search for current info | Tavily API |
| `get_company_info(company)` | Research a company - culture, reviews, news | Tavily (focused query) |
| `resume_match(job_description)` | Score your saved resume vs a job | Groq Llama 3.3 |
| `save_shortlist(jobs, note)` | Persist jobs to `data/shortlist.json` | Local JSON file |

---

## Setup

### 1. Backend

```bash
# Reuse the same conda env from Project 1 (it already has groq, fastapi, etc.)
conda activate rag-chatbot
cd job-search-agent
pip install -r requirements.txt
```

### 2. Get API keys (all free)

| Key | Where | Free tier |
|---|---|---|
| `GROQ_API_KEY` | https://console.groq.com (already have it) | Generous |
| `JSEARCH_API_KEY` | https://rapidapi.com/letscrape-6bRBa3QguO5/api/jsearch | ~200 req/month |
| `TAVILY_API_KEY` | https://tavily.com | 1000 searches/month |

Add them to `.env`:
```env
GROQ_API_KEY=gsk_...
TAVILY_API_KEY=your_tavily_key
```

> Note: search_jobs uses Remotive (no key required, free, unlimited).

### 3. Run

**Terminal 1** — backend (port 8000):
```bash
conda activate rag-chatbot
cd job-search-agent
uvicorn app.main:app --reload
```

**Terminal 2** — frontend (port 3000):
```bash
cd job-search-agent/frontend
npm install
npm run dev
```

Open **http://localhost:3000**

> Run only ONE project at a time — both Project 1 and Project 2 use ports 3000/8000.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/chat` | Send a message to the agent |
| `GET`  | `/api/health` | Health check + which API keys are configured |
| `GET`  | `/api/shortlist` | Read the saved shortlist |
| `POST` | `/api/resume` | Save your resume text (used by `resume_match`) |
| `GET`  | `/api/resume` | Read currently saved resume |

### Example: `POST /api/chat`

```bash
curl -X POST http://localhost:8001/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Find me 5 remote AI engineer jobs"}'
```

Response includes the **full reasoning trace** so you can see exactly how the agent worked:

```json
{
  "answer": "Here are 5 remote AI engineer jobs...",
  "iterations": 2,
  "steps": [
    { "type": "thought", "content": "I need to search for AI engineer jobs..." },
    { "type": "tool_call", "tool_name": "search_jobs", "tool_args": {"query": "AI engineer", "location": "Remote"} },
    { "type": "observation", "content": "Found 5 jobs", "tool_name": "search_jobs" },
    { "type": "final_answer", "content": "Here are 5 remote AI engineer jobs..." }
  ]
}
```

---

## Project Structure

```
job-search-agent/
├── app/
│   ├── main.py                 # FastAPI entry, CORS, routes registration
│   ├── api/
│   │   └── routes.py            # /api/chat, /api/health, /api/resume, /api/shortlist
│   ├── core/
│   │   ├── config.py            # Pydantic settings (.env loader)
│   │   └── agent.py             # ★ ReAct loop - the brain
│   ├── tools/
│   │   ├── registry.py          # Tool schemas + dispatcher (LLM ↔ Python bridge)
│   │   ├── job_search.py        # JSearch API client
│   │   ├── web_search.py        # Tavily API client
│   │   ├── company_info.py      # Wraps web_search with focused query
│   │   ├── resume_match.py      # LLM-based resume scoring
│   │   └── file_ops.py          # Shortlist persistence
│   └── models/
│       └── schemas.py           # Pydantic request/response models
├── frontend/                    # Next.js 16 (TypeScript + Tailwind)
│   └── src/app/
│       ├── page.tsx             # Chat UI with reasoning step viewer
│       └── globals.css          # Dark space theme matching Project 1
├── data/
│   ├── resume.txt               # Your resume (plain text)
│   └── shortlist.json           # Saved jobs (created when agent saves)
├── .env                         # API keys (NOT committed)
├── requirements.txt
└── README.md
```

---

## Key Concepts Used

This project covers concepts documented in `qa_learning_sessions.pdf`:

1. **AI Agent vs Chatbot** — agents use tools, chatbots just talk
2. **Function Calling** — how the LLM "calls" functions via JSON
3. **ReAct Pattern** — Thought → Action → Observation loop
4. **Tool Registry** — JSON schemas + Python dispatch table
5. **Token Optimization** — trim tool results before feeding back to LLM
6. **Lazy Singleton Caching** — reuse Groq client across requests

---

## Why this project is great for your resume

- ✅ Solves a real problem (your own job search)
- ✅ Demonstrates the ReAct pattern (the foundation of all modern agents)
- ✅ Uses 3 real APIs (Groq, JSearch, Tavily)
- ✅ Full-stack: FastAPI backend + Next.js frontend
- ✅ Shows multi-step reasoning visually (transparent to the user)
- ✅ Different from cookie-cutter "chat with PDF" projects

---

## Next steps (ideas)

- Add a `read_pdf_resume` tool that reuses Project 1's PyMuPDF code
- Add a `send_email` tool that emails the shortlist to the user
- Add a `track_application` tool with status (applied / interview / offer)
- Cache JSearch results in SQLite to save API quota
- Add streaming responses so the user sees thoughts in real-time

---

Built by Meet — Project 2 of the AI portfolio.
