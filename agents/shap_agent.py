"""
agents/shap_agent.py

This module defines the SHAP explainability agent.
This agent is responsible for answering "why" questions about model predictions.
It uses SHAP (SHapley Additive exPlanations) to break down a prediction and
an LLM to provide a human-readable, business-friendly explanation.
"""

import logging
import re
from typing import Any, Dict, Optional, Literal, Tuple

import pandas as pd
import shap
import matplotlib.pyplot as plt
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from .llm import llm
from .state import AgentState

# Configure logging for the agent
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - [%(funcName)s] - %(message)s')

RC_PARAMS = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "figure.facecolor":  "none",
    "axes.facecolor":    "none",
    "savefig.facecolor": "none",
    "text.color":        "#F8FAFC",
    "axes.labelcolor":   "#94A3B8",
    "xtick.color":       "#94A3B8",
    "ytick.color":       "#F8FAFC",
    "axes.edgecolor":    (1.0, 1.0, 1.0, 0.2),
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.titlesize":    14,
    "axes.labelsize":    11,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
}

# --- 1. Tool Selection using Pydantic and LLM ---

class ShapTool(BaseModel):
    """Selects the right SHAP visualization or explanation for a given lead."""
    tool_name: Literal["text_explanation", "waterfall_plot", "feature_importance_plot"] = Field(
        ...,
        description="The type of SHAP analysis to perform. 'text_explanation' for a business summary, 'waterfall_plot' for a waterfall chart, 'feature_importance_plot' for a bar chart of feature impacts."
    )
    prospect_id: Optional[str] = Field(
        None,
        description="The prospect ID (e.g., 'Lead_123') mentioned in the query. Extract it if present."
    )

_TOOL_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an expert at selecting the correct SHAP analysis tool based on a user's question about model explainability.

- **text_explanation**: Use for general questions like "why is this lead hot?", "explain this prediction", or questions about "confidence". This provides a business-friendly text summary.
- **waterfall_plot**: Use for specific requests for a "waterfall plot" or a visual breakdown of the prediction.
- **feature_importance_plot**: Use for requests about "feature importance", "key drivers", or "what features mattered most". This provides a bar chart.

If a Prospect ID (e.g., 'Lead_123') is mentioned, extract it."""),
    ("human", "User Question: {user_question}")
])
_TOOL_CHAIN = _TOOL_PROMPT | llm.with_structured_output(ShapTool)

def _parse_prospect_id(question: str) -> Optional[str]:
    """Parses a prospect ID (e.g., 'Lead_123') from the user's question."""
    match = re.search(r'([Ll]ead_\d+)', question)
    if match:
        prospect_id = match.group(1)
        logging.info(f"Parsed Prospect ID '{prospect_id}' from question.")
        return prospect_id
    return None

# --- 2. SHAP Calculation and Plotting Helpers ---

def _get_shap_explanation(state: AgentState, prospect_id: str) -> Optional[Tuple[Dict[str, Any], shap.Explanation]]:
    """
    Generates SHAP values and a summary dictionary for a specific lead.

    Returns:
        A tuple containing (summary_dict, raw_shap_values_object), or None on error.
    """
    df = state["uploaded_dataframe"]
    artifacts = state["artifacts"]

    model_pipeline = artifacts.get("model")
    explainer = artifacts.get("explainer")
    feature_names = artifacts.get("columns")

    if not all([model_pipeline, explainer, feature_names]):
        logging.error("SHAP artifacts (model, explainer, columns) not found in state.")
        return None

    lead_row = df[df['Prospect ID'] == prospect_id]
    if lead_row.empty:
        logging.warning(f"Prospect ID {prospect_id} not found in DataFrame.")
        return None

    preprocessor = model_pipeline.named_steps['preprocessor']
    transformed_lead = preprocessor.transform(lead_row)

    shap_values = explainer(transformed_lead)

    # Create a DataFrame for easier analysis
    shap_df = pd.DataFrame(
        shap_values.values,
        columns=feature_names
    ).T.reset_index()
    shap_df.columns = ['feature', 'shap_value']
    shap_df['abs_shap_value'] = shap_df['shap_value'].abs()
    shap_df = shap_df.sort_values(by='abs_shap_value', ascending=False)

    summary_dict = {
        "base_value": shap_values.base_values[0],
        "prediction": model_pipeline.predict_proba(lead_row)[0, 1],
        "top_features": shap_df.head(5).to_dict(orient='records')
    }
    return summary_dict, shap_values

def _create_feature_importance_plot(shap_values: shap.Explanation) -> plt.Figure:
    """Creates a bar plot of local feature importances."""
    with plt.rc_context(RC_PARAMS):
        fig, ax = plt.subplots()
        shap.plots.bar(shap_values[0], max_display=10, show=False)
        ax.set_title("Top Feature Impacts for this Lead")
        ax.grid(False)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0)
        plt.tight_layout()
    return fig

# --- 3. LLM Explanation Chain ---
_EXPLANATION_PROMPT = ChatPromptTemplate.from_messages([("system", """You are a Senior Data Scientist explaining a machine learning model's prediction to a non-technical sales manager.
Use the provided SHAP analysis to create a clear, concise, and business-focused explanation.

- Start by stating the final prediction confidence (lead score).
- Explain the 'base value' as the average starting point for any lead.
- Describe the top 3-4 features that had the biggest impact (positive or negative) on the score.
- For each feature, explain *what* it is and *why* it pushed the score up or down in simple business terms.
- Conclude with a one-sentence summary of why the lead received its score.

Example: "The model is 75% confident this is a hot lead. Starting from an average score, their 'Total Time on Website' significantly boosted their score, showing high engagement. However, their 'Occupation' being 'Student' slightly lowered it. Overall, the high engagement is the key reason for the high score."
"""), ("human", "Please explain the prediction for Prospect ID: {prospect_id}.\n\nSHAP Analysis:\n{shap_summary}")])

_EXPLANATION_CHAIN = _EXPLANATION_PROMPT | llm

# --- 4. Agent Execution ---

def shap_agent(state: AgentState) -> Dict[str, Any]:
    """
    A LangGraph agent that explains model predictions using SHAP, with multiple output formats.
    """
    logging.info("--- Executing SHAP Explainability Agent ---")
    question = state["user_question"]

    try:
        # Use LLM to select tool and parse prospect_id
        tool_call = _TOOL_CHAIN.invoke({"user_question": question})
        tool_name = tool_call.tool_name
        prospect_id = tool_call.prospect_id or _parse_prospect_id(question)  # Fallback with regex

        if not prospect_id:
            message = "To explain a prediction, I need a Prospect ID. For example, 'Why was Lead_123 scored as hot?'"
            return {"intermediate_result": {"data": None, "message": message, "type": "message"}}

        # Get both the summary dict and the raw SHAP values object
        shap_result = _get_shap_explanation(state, prospect_id)
        if shap_result is None:
            message = f"Sorry, I could not generate an explanation for {prospect_id}. The ID might be invalid or model artifacts are missing."
            return {"intermediate_result": {"data": None, "message": message, "type": "error"}}

        shap_summary, shap_values = shap_result

        # Route to the correct tool implementation
        if tool_name == "text_explanation":
            response = _EXPLANATION_CHAIN.invoke({"prospect_id": prospect_id, "shap_summary": str(shap_summary)})
            return {"intermediate_result": {"data": response.content, "message": f"Here is the prediction explanation for {prospect_id}:", "type": "markdown"}}

        elif tool_name == "waterfall_plot":
            with plt.rc_context(RC_PARAMS):
                fig, ax = plt.subplots(figsize=(8, 8))
                shap.plots.waterfall(shap_values[0], max_display=12, show=False)
                ax = plt.gca()
                ax.grid(False)
                ax.set_xlabel("Impact on model output (SHAP value)", fontsize=11)
                ax.tick_params(axis='y', length=0)
                ax.spines['left'].set_visible(False)
                ax.spines['bottom'].set_color((1.0, 1.0, 1.0, 0.2))
                plt.tight_layout()
            plt.close(fig)
            return {"intermediate_result": {"data": fig, "message": f"Here is the SHAP waterfall plot for {prospect_id}.", "type": "chart"}}

        elif tool_name == "feature_importance_plot":
            fig = _create_feature_importance_plot(shap_values)
            plt.close(fig)  # Close the global figure
            return {"intermediate_result": {"data": fig, "message": f"Here are the key feature impacts for {prospect_id}.", "type": "chart"}}

        else:
            # Fallback if tool name is somehow invalid
            logging.warning(f"SHAP agent could not determine the correct tool for the query: '{question}'. Passing to fallback.")
            return {"intermediate_result": {"data": None, "message": "", "type": "passthrough"}}

    except Exception as e:
        logging.error(f"An unexpected error occurred in the SHAP agent: {e}", exc_info=True)
        error_message = "An unexpected error occurred while generating the explanation."
        return {"intermediate_result": {"data": None, "message": error_message, "type": "error"}}