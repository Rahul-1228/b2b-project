"""
agents/router.py

This module defines the primary routing logic for the LangGraph application.
It acts as a conditional entry point, classifying the user's question and
directing the graph's flow to the appropriate specialized agent.
"""

import logging
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from .llm import llm
from .state import AgentState

# Configure logging for the router
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - [%(funcName)s] - %(message)s')

# --- LLM-based Intent Classification ---

class RouteQuery(BaseModel):
    """Routes a user query to the most appropriate agent."""
    destination: Literal[
        "lead_agent", "analytics_agent", "recommendation_agent", "report_agent", "shap_agent", "general_agent"
    ] = Field(
        ...,
        description="The name of the agent to route the user's question to, based on the query and conversation history."
    )

# System prompt describing the agents and their responsibilities
_SYSTEM_PROMPT = """You are an expert at routing a user's question to the correct agent.
Based on the user's question and the conversation history, choose the most relevant agent from the following options:

- **lead_agent**: Use this for specific questions about individual leads or groups of leads. This includes searching for a lead by ID (e.g., "Lead_123"), or asking for lists of "hot", "warm", or "cold" leads, top leads, or leads with the largest deal size.
- **recommendation_agent**: Use this for questions asking for sales actions or recommendations, like "who should I call next?", "what should be my next action?", or "prioritize my follow-ups".
- **report_agent**: Use this for requests to generate a comprehensive, multi-section document or a business summary. Keywords include "report", "executive summary", "download report".
- **shap_agent**: Use this for questions about model explainability, feature importance, or why a specific prediction was made. Keywords include "why", "explain", "reason", "shap".
- **analytics_agent**: Use this for any business intelligence, statistical, or analytical question about the **uploaded data**. This includes questions about pipeline value, revenue, lead distribution, KPIs, country analysis, or industry trends.
- **general_agent**: Use this for general knowledge questions, definitions (e.g., "what is a lead?", "what is SHAP?"), or conversation that is NOT about analyzing the uploaded data. This is the default fallback for non-analytical questions.
"""

# Create a prompt template and the structured LLM router
_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _SYSTEM_PROMPT),
    ("human", "Conversation History:\n{conversation_history}\n\nUser Question: {user_question}")
])

_STRUCTURED_LLM_ROUTER = llm.with_structured_output(RouteQuery)
_ROUTER_CHAIN = _PROMPT | _STRUCTURED_LLM_ROUTER


def route_question(state: AgentState) -> Literal[
    "lead_agent", "analytics_agent", "recommendation_agent", "report_agent", "shap_agent", "general_agent"
]:
    """
    Classifies the user's question using an LLM and determines which agent should handle it.

    This function serves as a conditional edge in the LangGraph. It inspects the
    `user_question` and `conversation_history` in the state, uses an LLM with
    structured output to classify the intent, and selects the most appropriate
    downstream agent node.

    Args:
        state: The current state of the graph, containing the user's question and conversation history.

    Returns:
        A string literal representing the name of the next agent node to execute.
    """
    question = state["user_question"]
    history = state["conversation_history"]
    logging.info(f"--- Routing question: '{question}' ---")

    # Format history for the prompt
    formatted_history = "\n".join([f"{msg.type.upper()}: {msg.content}" for msg in history])
    if not formatted_history:
        formatted_history = "No history yet."

    try:
        # Invoke the LLM-based router chain
        result = _ROUTER_CHAIN.invoke({
            "user_question": question,
            "conversation_history": formatted_history
        })
        destination = result.destination
        logging.info(f"Decision: LLM routed to '{destination}'. Intent: {destination.replace('_', ' ').title()}.")
        return destination
    except Exception as e:
        # Fallback in case of LLM error (e.g., API issue, parsing failure)
        logging.error(f"LLM routing failed: {e}. Falling back to general_agent.", exc_info=True)
        return "general_agent"