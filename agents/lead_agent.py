"""
agents/lead_agent.py

This module defines the lead analysis agent for the LangGraph application.
This agent is responsible for handling direct queries about leads, such as
retrieving top leads, filtering by status, or searching for specific leads.

It uses an LLM with structured output to select the appropriate tool from
`tools.py` and then executes it.
"""

import logging
import re
from typing import Any, Dict, Optional, Literal

import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from . import tools
from .llm import llm
from .state import AgentState

# Configure logging for the agent
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - [%(funcName)s] - %(message)s')


# --- 1. Tool Selection using Pydantic and LLM ---

class LeadTool(BaseModel):
    """A tool to answer questions about specific leads or groups of leads."""
    tool_name: Literal[
        "get_top_leads", "get_hot_leads", "get_warm_leads", "get_cold_leads",
        "get_company_summary", "get_highest_probability", "get_largest_deal", "general_query"
    ] = Field(..., description="The name of the tool to use.")
    prospect_id: Optional[str] = Field(None, description="The prospect ID (e.g., 'Lead_123') for a specific lead search.")
    n_results: int = Field(10, description="The number of results to return for list-based queries.")

_TOOL_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an expert at selecting the right tool to answer a user's question about sales leads.
Choose the most appropriate tool from the available options based on the user's query.

Available Tools:
- **get_top_leads**: Use for general requests for "top", "best", or "highest-scoring" leads.
- **get_hot_leads**: Use for requests specifically about "hot" leads.
- **get_warm_leads**: Use for requests specifically about "warm" leads.
- **get_cold_leads**: Use for requests specifically about "cold" or "low-priority" leads.
- **get_company_summary**: Use when the user asks for details, a summary, or to search for a *specific* lead by its ID (e.g., "Lead_123"). You MUST extract the `prospect_id`.
- **get_highest_probability**: Use for questions about leads most likely to convert.
- **get_largest_deal**: Use for questions about leads with the highest potential revenue or deal size.
- **general_query**: Use as a fallback if no other tool is a clear match.
"""),
    ("human", "User Question: {user_question}")
])

_TOOL_CHAIN = _TOOL_PROMPT | llm.with_structured_output(LeadTool)

# --- 2. Agent Execution ---

def lead_analysis_agent(state: AgentState) -> Dict[str, Any]:
    """A LangGraph agent node that performs analysis on lead data using LLM-powered tool selection."""
    logging.info("--- Executing Lead Analysis Agent ---")
    try:
        question = state["user_question"]
        df = state["uploaded_dataframe"]

        # Use LLM to decide which tool to use
        tool_call = _TOOL_CHAIN.invoke({"user_question": question})
        tool_name = tool_call.tool_name
        logging.info(f"LLM selected tool: '{tool_name}' with params: {tool_call.dict()}")

        result_data: Optional[Any] = None
        message: str = ""
        response_type: str = "dataframe"

        # --- Execute the selected tool ---
        if tool_name == "get_hot_leads":
            result_data = tools.get_hot_leads(df).to_dict(orient='records')
            message = f"Here are the top {tool_call.n_results} hot leads."
        elif tool_name == "get_warm_leads":
            result_data = tools.get_warm_leads(df).to_dict(orient='records')
            message = f"Here are the top {tool_call.n_results} warm leads."
        elif tool_name == "get_cold_leads":
            result_data = tools.get_cold_leads(df).to_dict(orient='records')
            message = "Here are some of the cold and medium-priority leads."
        elif tool_name == "get_top_leads":
            result_data = tools.get_top_leads(df, n=tool_call.n_results).to_dict(orient='records')
            message = f"Here are the top {tool_call.n_results} leads, ranked by their lead score."
        elif tool_name == "get_highest_probability":
            result_data = df.sort_values("Conversion Probability", ascending=False).head(tool_call.n_results).to_dict(orient='records')
            message = f"Here are the top {tool_call.n_results} leads with the highest conversion probability."
        elif tool_name == "get_largest_deal":
            result_data = df.sort_values("Expected Revenue", ascending=False).head(tool_call.n_results).to_dict(orient='records')
            message = f"Here are the top {tool_call.n_results} leads with the largest expected deal value."
        elif tool_name == "get_company_summary":
            prospect_id = tool_call.prospect_id or re.search(r'([Ll]ead_\d+)', question)
            if prospect_id:
                # If regex object, get the string
                pid = prospect_id.group(1) if hasattr(prospect_id, 'group') else prospect_id
                company_data = tools.get_company_summary(df, pid)
                if company_data:
                    result_data = company_data
                    message = f"Here is the summary for {pid}."
                    response_type = "dict"
                else:
                    message = f"Sorry, I could not find any data for Prospect ID: {pid}."
                    response_type = "message"
            else:
                message = "I can search for a company, but I need a Prospect ID (e.g., 'search for Lead_123')."
                response_type = "message"
        else: # general_query
            logging.warning(f"Lead analysis agent could not handle the question with a specific tool: '{question}'. Passing to fallback.")
            # Silently trigger the fallback in the graph.
            return {"intermediate_result": {"data": None, "message": "", "type": "passthrough"}}

        # --- Format the output for the state ---
        structured_response = {
            "data": result_data,
            "message": message,
            "type": response_type
        }

        return {"intermediate_result": structured_response}

    except KeyError as e:
        logging.error(f"Missing required column for analysis: {e}", exc_info=True)
        error_message = f"I can't answer that because the required data column is missing: {e}. Please ensure the data is scored correctly."
        return {"intermediate_result": {"data": None, "message": error_message, "type": "error"}}
    except Exception as e:
        logging.error(f"An unexpected error occurred in the lead analysis agent: {e}", exc_info=True)
        error_message = f"An unexpected error occurred while analyzing the leads: {e}"
        return {"intermediate_result": {"data": None, "message": error_message, "type": "error"}}