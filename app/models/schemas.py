"""
Pydantic Schemas for Job Search Agent API

These define the request and response shapes for our endpoints.
FastAPI uses them for validation, Swagger docs, and JSON serialization.
"""

from pydantic import BaseModel
from typing import Literal


class ChatRequest(BaseModel):
    """
    What the user sends when chatting with the agent.

    Fields:
        message: The user's question / instruction
                 (e.g. "Find me Python jobs in Mumbai under 5 years experience")
    """
    message: str


class AgentStep(BaseModel):
    """
    A single step in the ReAct loop.

    Used to show the user HOW the agent reasoned, not just the final answer.
    Each step is one Thought -> Action -> Observation cycle.

    Fields:
        type: What kind of step this is:
              - 'thought'      = the LLM's reasoning text
              - 'tool_call'    = the LLM decided to call a tool
              - 'observation'  = the tool returned a result
              - 'final_answer' = the LLM gave its final response
        content: The text/data for this step
        tool_name: (only for tool_call/observation) the tool name
        tool_args: (only for tool_call) the arguments passed
    """
    type: Literal["thought", "tool_call", "observation", "final_answer"]
    content: str
    tool_name: str | None = None
    tool_args: dict | None = None


class ChatResponse(BaseModel):
    """
    What the agent returns after running its ReAct loop.

    Fields:
        answer: The final natural-language answer to the user
        steps: All the intermediate steps (for transparency / debugging)
        iterations: How many ReAct loop iterations it took
    """
    answer: str
    steps: list[AgentStep]
    iterations: int
