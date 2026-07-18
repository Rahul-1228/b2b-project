"""
agents/recommendation_agent.py

This module defines the recommendation agent for the LangGraph application.
As a Senior AI Sales Consultant, this agent's role is to analyze scored leads
and provide concrete, actionable sales recommendations.

It uses an LLM to interpret the user's request and provide either a full
prioritized list or a targeted subset of recommendations.
"""

import logging
from typing import Any, Dict, List, Literal

import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from .state import AgentState
from .llm import llm

# Configure logging for the agent
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - [%(funcName)s] - %(message)s')

# --- 1. Core Recommendation Logic ---

def _generate_recommendation(lead: pd.Series) -> Dict[str, Any]:
    """
    Analyzes a single lead and generates a structured recommendation with a reason.

    Args:
        lead: A pandas Series representing a single lead's data.

    Returns:
        A dictionary containing the recommendation and justification.
    """
    prob = lead.get('Conversion Probability', 0)
    momentum = lead.get('Hawkes Intensity', 0)
    prospect_id = lead.get('Prospect ID', 'N/A')
    do_not_email = str(lead.get('Do Not Email', 'No')).lower() == 'yes'
    do_not_call = str(lead.get('Do Not Call', 'No')).lower() == 'yes'

    if do_not_email or do_not_call:
        return {
            "prospect_id": prospect_id,
            "recommendation": "Closed Lost",
            "reason": "Lead has opted out of communication. Respect their preference to maintain compliance and a clean pipeline."
        }

    if prob >= 0.80:
        return {
            "prospect_id": prospect_id,
            "recommendation": "Call Immediately",
            "reason": f"Extremely high conversion probability ({prob:.1%}) and strong engagement (Momentum: {momentum:.1f}). This is a top-priority lead."
        }
    elif 0.60 <= prob < 0.80:
        return {
            "prospect_id": prospect_id,
            "recommendation": "Schedule Demo",
            "reason": f"High conversion probability ({prob:.1%}). The lead is qualified and likely receptive to a product demonstration."
        }
    elif 0.40 <= prob < 0.60:
        return {
            "prospect_id": prospect_id,
            "recommendation": "Follow-up Email",
            "reason": f"Moderate conversion probability ({prob:.1%}). A targeted email with case studies or value propositions can increase interest."
        }
    elif 0.20 <= prob < 0.40:
        return {
            "prospect_id": prospect_id,
            "recommendation": "Nurture Campaign",
            "reason": f"Lower conversion probability ({prob:.1%}). Add to an automated nurture sequence to build awareness and engagement over time."
        }
    else:  # prob < 0.20
        return {
            "prospect_id": prospect_id,
            "recommendation": "Low Priority",
            "reason": f"Very low conversion probability ({prob:.1%}). Monitor for future engagement but allocate sales resources to higher-potential leads."
        }

# --- 2. Tool Selection using Pydantic and LLM ---

class RecommendationType(BaseModel):
    """The type of sales recommendation to generate."""
    recommendation_type: Literal[
        "full_priority_list", "highest_opportunity", "risky_leads"
    ] = Field(..., description="The type of recommendation list to generate based on the user's query.")

_TOOL_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an expert at understanding a sales manager's request for action items.
Choose the type of recommendation list that best fits the user's query.

Recommendation Types:
- **full_priority_list**: Use for general requests like "what should I do?", "who should I call next?", "prioritize my follow-ups", or "give me my sales actions". This is the default.
- **highest_opportunity**: Use for requests focused on the *best* leads, "top opportunities", or "highest potential".
- **risky_leads**: Use for requests about "at-risk" leads, "low-priority" leads, or leads that should be de-prioritized.
"""),
    ("human", "User Question: {user_question}")
])

_TOOL_CHAIN = _TOOL_PROMPT | llm.with_structured_output(RecommendationType)

# --- 3. Agent Execution ---

def recommendation_agent(state: AgentState) -> Dict[str, Any]:
    """A LangGraph agent that provides actionable sales recommendations using LLM-guided filtering."""
    logging.info("--- Executing Recommendation Agent ---")
    try:
        df = state["uploaded_dataframe"]
        question = state["user_question"]

        required_cols = ['Conversion Probability', 'Prospect ID']
        if not all(col in df.columns for col in required_cols):
            raise KeyError(f"DataFrame is missing one of the required columns for recommendations: {required_cols}")

        # Generate recommendations for all leads first
        recommendations = [ _generate_recommendation(row) for _, row in df.iterrows() ]

        # Use LLM to decide how to filter/present the list
        tool_call = _TOOL_CHAIN.invoke({"user_question": question})
        rec_type = tool_call.recommendation_type
        logging.info(f"LLM selected recommendation type: '{rec_type}'")

        # Filter the list based on the selected type
        if rec_type == "highest_opportunity":
            final_recommendations = [
                r for r in recommendations if r['recommendation'] in ["Call Immediately", "Schedule Demo"]
            ]
            message = "Here are the highest-opportunity leads that require immediate action."
        elif rec_type == "risky_leads":
            final_recommendations = [
                r for r in recommendations if r['recommendation'] in ["Low Priority", "Closed Lost"]
            ]
            message = "Here are the lowest-priority or at-risk leads."
        else: # full_priority_list
            final_recommendations = recommendations
            message = f"Generated {len(recommendations)} sales recommendations, prioritized for action."

        # Sort the final list by priority
        priority_order = {"Call Immediately": 0, "Schedule Demo": 1, "Follow-up Email": 2, "Nurture Campaign": 3, "Low Priority": 4, "Closed Lost": 5}
        final_recommendations.sort(key=lambda x: priority_order.get(x['recommendation'], 99))

        structured_response = {
            "data": final_recommendations,
            "message": message,
            "type": "json_recommendations"
        }
        return {"intermediate_result": structured_response}

    except KeyError as e:
        logging.error(f"Missing required column for recommendations: {e}", exc_info=True)
        error_message = f"I can't generate recommendations because a required data column is missing: {e}. Please ensure the data is scored correctly."
        return {"intermediate_result": {"data": None, "message": error_message, "type": "error"}}
    except Exception as e:
        logging.error(f"An unexpected error occurred in the recommendation agent: {e}", exc_info=True)
        error_message = f"An unexpected error occurred while generating recommendations: {e}"
        return {"intermediate_result": {"data": None, "message": error_message, "type": "error"}}