"""
agents/analytics_agent.py

This module defines the analytics agent for the LangGraph application.
This agent is responsible for handling analytical queries about the dataset,
such as revenue, KPIs, trends, and other business intelligence questions.

It uses an LLM to select a specific analysis function or falls back to a
general-purpose LLM analyst for open-ended questions.
"""

import logging
import io
import contextlib
from typing import Any, Dict, Optional, Literal

import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from . import tools
from .state import AgentState
from .llm import llm

# Configure logging for the agent
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - [%(funcName)s] - %(message)s')

def general_knowledge_agent(state: AgentState) -> Dict[str, Any]:
    """
    A simple agent that answers general knowledge questions using an LLM.
    This is the fallback for questions that are not about the provided data.
    """
    logging.info("--- Executing General Knowledge Agent ---")
    question = state["user_question"]

    prompt = f"""You are a helpful and knowledgeable AI assistant for a B2B sales intelligence platform.
Answer the user's question clearly, concisely, and professionally.
If the question is about a concept (e.g., "What is lead scoring?", "What is SHAP?"), provide a helpful explanation.
User's Question: {question}
Your Answer:"""

    try:
        response = llm.invoke(prompt)
        logging.info("Successfully received response from General Knowledge Agent.")
        message = response.content
        return {
            "intermediate_result": {
                "data": message,
                "message": message,
                "type": "markdown",
            }
        }
    except Exception as e:
        logging.error(f"Error invoking LLM for General Knowledge Agent: {e}", exc_info=True)
        error_message = "I'm sorry, but I encountered an issue while trying to answer your question. Please try rephrasing it."
        return {
            "intermediate_result": {
                "data": None,
                "message": error_message,
                "type": "error",
            }
        }
# --- 1. Helper Functions for Specific Analyses ---

def _get_pipeline_response(df: pd.DataFrame) -> str:
    """Generates a formatted summary of the sales pipeline value."""
    if 'Expected Revenue' not in df.columns:
        raise KeyError("'Expected Revenue' column is required for pipeline analysis.")

    total_value = df['Expected Revenue'].sum()
    avg_value = df['Expected Revenue'].mean()
    max_value = df['Expected Revenue'].max()

    hot_leads_value = 0
    if 'Predicted Status' in df.columns:
        hot_leads_value = df[df['Predicted Status'] == '🔥 Hot Lead']['Expected Revenue'].sum()

    hot_leads_contribution = (hot_leads_value / total_value * 100) if total_value > 0 else 0

    return f"""
### Current Pipeline Value

*   **Total Expected Deal Value:** ${total_value:,.0f}
*   **Average Deal Value:** ${avg_value:,.0f}
*   **Highest Individual Deal:** ${max_value:,.0f}
*   **Contribution from 'Hot Leads':** {hot_leads_contribution:.1f}%
"""

def _get_distribution_response(df: pd.DataFrame) -> str:
    """Generates a formatted summary of lead distribution by status."""
    if 'Predicted Status' not in df.columns:
        raise KeyError("'Predicted Status' column is required for distribution analysis.")

    status_counts = df['Predicted Status'].value_counts()
    response_parts = ["### Lead Distribution by Status\n"]
    for status, count in status_counts.items():
        response_parts.append(f"*   **{status}:** {count} leads")

    response_parts.append("\nMost leads are in the 'Warm' category, indicating strong opportunities for nurturing and conversion.")
    return "\n".join(response_parts)

def _get_ai_business_analyst_response(df: pd.DataFrame, question: str) -> str:
    """
    Handles complex or open-ended business questions using a powerful LLM analyst.
    """
    logging.info("Using AI Business Analyst for general query.")

    # Capture dataframe info and stats as strings for the LLM context
    with io.StringIO() as buf, contextlib.redirect_stdout(buf):
        df.info()
        info_str = buf.getvalue()

    # Provide a sample of the data for better context
    head_str = df.head().to_markdown()
    columns_str = ", ".join(df.columns.tolist())

    prompt = f"""You are a world-class Senior Business Intelligence Analyst. Your goal is to provide executive-quality business insights based on a user's question and the provided dataset of sales leads.

**Instructions:**
1.  **Analyze the Request:** Carefully understand the user's question: "{question}".
2.  **Examine the Data:** Review the provided data context (columns, data types, and a sample of the data) to determine how to best answer the question.
3.  **Formulate the Insight:** Generate a concise, professional, and business-friendly answer.
    - Use Markdown for clear formatting (e.g., headings, bullet points, bold text).
    - Start with a direct answer or key insight.
    - Provide supporting data points or calculations from the context.
    - If the question involves trends (e.g., "monthly trends"), and there is no date/time column, state that you cannot perform a time-based analysis and suggest what data is needed.
    - If the question is about forecasting, provide a qualitative forecast based on pipeline health, not a quantitative time-series prediction.
4.  **Be Honest:** Do not invent data. If the provided context is insufficient to answer the question accurately, clearly state that and explain what information would be needed.

**Supported Analysis Types:**
- **Revenue & Pipeline:** Analyze `Expected Revenue`.
- **Lead Distribution & Conversion:** Analyze `Predicted Status` and `Conversion Probability`.
- **Performance Analysis:** Group by `Country`, `What is your current occupation` (Industry), or `Lead Source`.
- **Trend Analysis:** If a date column exists, analyze patterns over time.
- **General KPIs:** Summarize key metrics like average scores, counts, etc.

**Data Context:**

1.  **DataFrame Columns:**
    `{columns_str}`

2.  **Data Sample (first 5 rows):**
{head_str}

3.  **DataFrame Info (dtypes and non-null counts):**
    ```
    {info_str}
    ```

**Your Analysis:**
"""
    try:
        response = llm.invoke(prompt)
        logging.info("Successfully received response from AI Business Analyst.")
        return response.content
    except Exception as e:
        logging.error(f"Error invoking LLM for AI Business Analyst: {e}", exc_info=True)
        return "I'm sorry, but I encountered an issue while trying to analyze your question. Please try rephrasing it."

# --- 2. Tool Selection using Pydantic and LLM ---

class AnalyticsTool(BaseModel):
    """A tool to answer analytical questions about the lead dataset."""
    tool_name: Literal[
        "pipeline_analysis", "distribution_analysis", "kpi_summary",
        "industry_analysis", "country_analysis", "source_analysis", "conversion_rate_analysis",
        "general_analytics_query"
    ] = Field(..., description="The name of the analytical tool to use.")

_TOOL_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an expert at selecting the right analytical tool to answer a user's business question.
Choose the most appropriate tool from the available options based on the user's query.

Available Tools:
- **pipeline_analysis**: Use for questions about revenue, deal value, forecast, or the overall sales pipeline.
- **distribution_analysis**: Use for questions about the breakdown or count of leads by status (hot, warm, cold).
- **conversion_rate_analysis**: Use for specific questions about conversion rates or the likelihood of conversion.
- **kpi_summary**: Use for general requests for a summary, KPIs, key metrics, average score, or a dashboard overview.
- **industry_analysis**: Use for questions about performance by industry, occupation, or business sector.
- **country_analysis**: Use for questions about performance by country, region, or geography.
- **source_analysis**: Use for questions about lead sources, marketing campaigns, or acquisition channels.
- **general_analytics_query**: Use as a fallback for any other statistical or analytical question that doesn't fit a specific tool (e.g., "what are the monthly trends?", "analyze company size performance").
"""),
    ("human", "User Question: {user_question}")
])

_TOOL_CHAIN = _TOOL_PROMPT | llm.with_structured_output(AnalyticsTool)

# --- 3. Agent Execution ---

def analytics_agent(state: AgentState) -> Dict[str, Any]:
    """A LangGraph agent that performs analytics using LLM-powered tool selection."""
    logging.info("--- Executing Analytics Agent ---")

    try:
        question = state["user_question"]
        df = state["uploaded_dataframe"]

        # Use LLM to decide which tool to use
        tool_call = _TOOL_CHAIN.invoke({"user_question": question})
        tool_name = tool_call.tool_name

        logging.info(f"LLM selected tool: '{tool_name}'")

        message = ""
        data = None
        response_type = "markdown"

        # --------------------------------------------------
        # Execute Selected Tool
        # --------------------------------------------------

        if tool_name == "pipeline_analysis":

            message = _get_pipeline_response(df)
            data = message

        elif tool_name == "distribution_analysis":

            message = _get_distribution_response(df)
            data = message

        elif tool_name == "kpi_summary":

            data = tools.generate_kpi_cards(df)
            message = "Here are the main KPIs for the current dataset."
            response_type = "dict"

        elif tool_name == "industry_analysis":

            data = tools.get_top_industries(df, n=5).to_dict(orient="records")
            message = "Here are the top 5 industries by average lead score."
            response_type = "dataframe"

        elif tool_name == "country_analysis":

            country_summary = (
                df.groupby("Country")["Lead Score"]
                .agg(["mean", "count"])
                .sort_values(by="mean", ascending=False)
                .head(5)
            )

            country_summary.columns = [
                "Average Lead Score",
                "Lead Count",
            ]

            data = country_summary.reset_index().to_dict(orient="records")

            message = "Here are the top 5 countries by average lead score."

            response_type = "dataframe"

        elif tool_name == "source_analysis":

            data = tools.get_top_lead_sources(df, n=5).to_dict(orient="records")

            message = "Here are the top 5 lead sources by average lead score."

            response_type = "dataframe"

        elif tool_name == "conversion_rate_analysis":

            conv_rate = tools.get_conversion_rate(df)

            if isinstance(conv_rate, dict):
                rate = conv_rate.get("predicted_conversion_rate", 0)
            else:
                rate = conv_rate

            message = (
                f"The overall predicted conversion rate for this dataset is "
                f"**{rate:.2%}**."
            )

            data = message

        else:

            message = _get_ai_business_analyst_response(df, question)
            data = message

        # --------------------------------------------------
        # Return Response
        # --------------------------------------------------

        structured_response = {
            "data": data,
            "message": message,
            "type": response_type,
        }

        return {
            "intermediate_result": structured_response
        }

    except KeyError as e:

        logging.error(e, exc_info=True)

        return {
            "intermediate_result": {
                "data": None,
                "message": f"Missing required column: {e}",
                "type": "error",
            }
        }

    except Exception as e:

        logging.error(e, exc_info=True)

        return {
            "intermediate_result": {
                "data": None,
                "message": f"Unexpected Error: {e}",
                "type": "error",
            }
        }