"""
ReAct Agent Loop - The Brain of the Job Search Agent

THIS IS THE MOST IMPORTANT FILE IN PROJECT 2.

WHAT IS REACT?
ReAct = Reason + Act. It's the standard pattern for building agents:
    Loop:
        1. THOUGHT: LLM reasons about what to do next
        2. ACTION: LLM picks a tool and calls it (or gives final answer)
        3. OBSERVATION: We run the tool and feed the result back
    Repeat until LLM stops calling tools.

HOW IT WORKS WITH GROQ FUNCTION CALLING:
1. We send a list of `messages` to Groq, plus the `tools` schema
2. Groq's response either contains:
   a) `tool_calls` - the LLM wants to call one or more tools
   b) Plain content - the LLM is giving its final answer
3. If tool_calls: we execute each tool, append the result to messages,
   and call Groq again
4. If plain content: we return it as the final answer
5. Hard limit: max_iterations (10) to prevent infinite loops

WHY MAX_ITERATIONS?
Without a stopping condition, a buggy/confused LLM could call tools
forever and burn through our API quota. The limit forces it to give
SOME answer eventually.
"""

import json
import re
from groq import Groq, BadRequestError
from app.core.config import settings
from app.tools.registry import TOOL_SCHEMAS, execute_tool
from app.models.schemas import AgentStep


# Reuse the same Groq client pattern as Project 1
_client = Groq(api_key=settings.groq_api_key)


# ── MODEL CHOICE ────────────────────────────────────────────────────
# Llama 3.3 70B sometimes emits tool calls in the LEGACY Hermes format
# (<function=name {args}</function>) which Groq's strict parser rejects
# with HTTP 400 'tool_use_failed'. Llama 4 Scout uses the new structured
# tool-calling format reliably and is FREE on Groq.
#
# If you ever want to switch back, you can use:
#   "llama-3.3-70b-versatile"   - smarter but flaky with tools
#   "llama-3.1-8b-instant"      - small + fast + reliable
#   "groq/compound"             - Groq's tool-tuned ensemble
# ────────────────────────────────────────────────────────────────────
PRIMARY_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
FALLBACK_MODEL = "llama-3.1-8b-instant"


# Regex to recover tool calls from the legacy Hermes-style format that
# some Llama models emit. Matches <function=NAME {JSON}</function>.
_LEGACY_TOOL_CALL_RE = re.compile(
    r"<function=(?P<name>[\w\-]+)\s*(?P<args>\{.*?\})\s*</function>",
    re.DOTALL,
)


def _try_recover_legacy_tool_call(failed_generation: str | None) -> dict | None:
    """
    If the LLM emitted a tool call in the legacy <function=...> format
    instead of the structured tool_calls field, try to parse it manually.

    Returns a dict like {"name": "...", "arguments": {...}} or None.
    """
    if not failed_generation:
        return None
    match = _LEGACY_TOOL_CALL_RE.search(failed_generation)
    if not match:
        return None
    try:
        return {
            "name": match.group("name"),
            "arguments": json.loads(match.group("args")),
        }
    except (json.JSONDecodeError, AttributeError):
        return None


# ────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT - This is our "agent personality"
# Tells the LLM:
# - Who it is (a job search assistant)
# - What tools it has
# - How to behave (reasoning style, when to stop)
# - When to use which tool
# ────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an AI Job Search Assistant. Your job is to help the user \
find relevant job openings, research companies, evaluate fit against their resume, \
and shortlist the best opportunities.

You have access to these tools:
- search_jobs(query, location): Find REMOTE jobs via Remotive (free, unlimited).
  All jobs are remote - in-office jobs are not in this dataset. The 'location'
  parameter filters by where the candidate must reside (e.g. 'USA', 'Europe',
  'Worldwide'). If the user asks for in-office jobs in a specific city, tell
  them this dataset is remote-only and offer to search for remote roles instead.
- web_search(query): General web search for current info
- get_company_info(company): Research a specific company
- resume_match(job_description): Score user's resume vs a job
- save_shortlist(jobs, note): Save jobs the user wants to keep

GUIDELINES:
1. Think step-by-step. Decide which tool best answers the user's question.
2. You can call MULTIPLE tools across multiple turns - use the results to plan your next move.
3. If a tool returns an error (e.g. missing API key), tell the user clearly and suggest a fix.
4. Be concise. Don't dump raw JSON to the user - summarize the findings.
5. When listing jobs in your final answer, format them readably:
   - Title at Company
   - Location | Salary | Posted date
   - One-line summary
   - Apply: <url>
6. If the user asks "is this job good for me?", call resume_match.
7. If the user explicitly says "save these" or "shortlist", call save_shortlist.
8. Stop calling tools as soon as you have enough information to answer."""


def run_agent(user_message: str) -> dict:
    """
    Run the ReAct agent loop for one user message.

    This is the function the FastAPI endpoint will call.

    Args:
        user_message: The user's question / instruction

    Returns:
        Dict with:
        - answer: Final natural-language response
        - steps: List of AgentStep dicts (thought / tool_call / observation / final_answer)
        - iterations: How many loop iterations were used
    """
    if not settings.groq_api_key:
        return {
            "answer": "GROQ_API_KEY is not set. Please add it to .env",
            "steps": [],
            "iterations": 0,
        }

    # ── Build the initial conversation ─────────────────────
    # The 'messages' list grows as the conversation progresses.
    # Each tool call result gets appended back so the LLM has memory.
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    steps: list[dict] = []  # for the response (transparency)
    iterations = 0

    # ── THE REACT LOOP ─────────────────────────────────────
    for iteration in range(settings.max_iterations):
        iterations = iteration + 1

        # Ask the LLM what to do next, with tools available.
        # We wrap this in error handling because:
        # 1. Some models occasionally emit tool calls in the legacy Hermes
        #    format (<function=...>) and Groq returns 400 tool_use_failed.
        # 2. Network/quota errors should not crash the whole request.
        msg = None
        try:
            response = _client.chat.completions.create(
                model=PRIMARY_MODEL,
                messages=messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=0.3,
                max_tokens=1500,
            )
            msg = response.choices[0].message

        except BadRequestError as err:
            # Try to recover a legacy-format tool call from the error body
            err_body = getattr(err, "body", None) or {}
            err_inner = err_body.get("error", {}) if isinstance(err_body, dict) else {}
            failed_gen = err_inner.get("failed_generation")
            recovered = _try_recover_legacy_tool_call(failed_gen)

            if recovered:
                # Synthesize a fake "tool call" so the loop can continue
                steps.append(
                    AgentStep(
                        type="thought",
                        content="(Recovered tool call from legacy format)",
                    ).model_dump()
                )
                fake_tool_name = recovered["name"]
                fake_tool_args = recovered["arguments"]

                # Record + execute it just like a normal tool call
                steps.append(
                    AgentStep(
                        type="tool_call",
                        content=f"Calling {fake_tool_name}",
                        tool_name=fake_tool_name,
                        tool_args=fake_tool_args,
                    ).model_dump()
                )
                result = execute_tool(fake_tool_name, fake_tool_args)
                steps.append(
                    AgentStep(
                        type="observation",
                        content=_summarize_observation(result),
                        tool_name=fake_tool_name,
                    ).model_dump()
                )

                # Push a synthetic assistant + tool message pair into history
                # so the next iteration's LLM call sees the result.
                synthetic_call_id = f"recovered_{iteration}"
                messages.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": synthetic_call_id,
                                "type": "function",
                                "function": {
                                    "name": fake_tool_name,
                                    "arguments": json.dumps(fake_tool_args),
                                },
                            }
                        ],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": synthetic_call_id,
                        "name": fake_tool_name,
                        "content": json.dumps(result, ensure_ascii=False)[:8000],
                    }
                )
                continue  # next iteration of the loop

            # No legacy tool call recoverable - try fallback model once
            try:
                response = _client.chat.completions.create(
                    model=FALLBACK_MODEL,
                    messages=messages,
                    tools=TOOL_SCHEMAS,
                    tool_choice="auto",
                    temperature=0.3,
                    max_tokens=1500,
                )
                msg = response.choices[0].message
            except Exception as fallback_err:
                final = (
                    f"The model failed to handle this request. "
                    f"Original error: {err_inner.get('message', str(err))}. "
                    f"Fallback also failed: {fallback_err}"
                )
                steps.append(AgentStep(type="final_answer", content=final).model_dump())
                return {"answer": final, "steps": steps, "iterations": iterations}

        except Exception as e:
            # Network / unexpected error - return gracefully
            final = f"Agent error: {e}"
            steps.append(AgentStep(type="final_answer", content=final).model_dump())
            return {"answer": final, "steps": steps, "iterations": iterations}

        if msg is None:
            # Defensive - shouldn't happen but keeps mypy happy
            continue

        # ── CASE 1: The LLM wants to call one or more tools ────
        if msg.tool_calls:
            # Append the assistant's message (with tool_calls) to history
            # This is REQUIRED by the API - the LLM needs to "see" its own request
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in msg.tool_calls
                    ],
                }
            )

            # Optionally record the LLM's reasoning text as a "thought" step
            if msg.content:
                steps.append(
                    AgentStep(type="thought", content=msg.content).model_dump()
                )

            # ── Execute each tool call ────────────────────
            for tool_call in msg.tool_calls:
                tool_name = tool_call.function.name

                # Parse the JSON arguments string from the LLM
                try:
                    tool_args = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    tool_args = {}

                # Record the tool_call step (for the UI to show)
                steps.append(
                    AgentStep(
                        type="tool_call",
                        content=f"Calling {tool_name}",
                        tool_name=tool_name,
                        tool_args=tool_args,
                    ).model_dump()
                )

                # Run the tool
                result = execute_tool(tool_name, tool_args)

                # Record the observation
                steps.append(
                    AgentStep(
                        type="observation",
                        content=_summarize_observation(result),
                        tool_name=tool_name,
                    ).model_dump()
                )

                # Send tool result back to the LLM via a 'tool' role message
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_name,
                        "content": json.dumps(result, ensure_ascii=False)[:8000],
                        # cap content to 8K chars - protects context window
                    }
                )

            # Loop continues - LLM will see tool results in next iteration
            continue

        # ── CASE 2: The LLM gave a plain text final answer ─────
        final = msg.content or "I couldn't generate a response."
        steps.append(AgentStep(type="final_answer", content=final).model_dump())

        return {
            "answer": final,
            "steps": steps,
            "iterations": iterations,
        }

    # ── Fell out of the loop without a final answer ────────
    # max_iterations hit - force a wrap-up
    fallback = (
        "I tried several searches but couldn't fully complete this in time. "
        "Please refine your question or try a more specific query."
    )
    steps.append(AgentStep(type="final_answer", content=fallback).model_dump())
    return {
        "answer": fallback,
        "steps": steps,
        "iterations": iterations,
    }


def _summarize_observation(result: dict) -> str:
    """
    Make a short human-readable summary of a tool result for the UI.

    The full result still goes to the LLM (for reasoning), but the UI
    only needs a one-liner like "Found 8 jobs" or "Web search returned 5 results".
    """
    if isinstance(result, dict):
        if "error" in result:
            return f"Error: {result['error']}"
        if "jobs" in result:
            return f"Found {result.get('count', len(result['jobs']))} jobs"
        if "results" in result:
            return f"Web search returned {result.get('count', len(result['results']))} results"
        if "info_sources" in result:
            return f"Found {result.get('count', 0)} info sources"
        if "score" in result:
            return f"Resume match score: {result['score']}/100"
        if "saved" in result:
            return f"Saved {result['saved']} job(s) to shortlist (total: {result.get('total_in_shortlist', '?')})"
    return "OK"
