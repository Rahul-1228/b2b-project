"""
agents/report_agent.py

This module defines the reporting agent for the LangGraph application.
As a Senior Business Intelligence Engineer, this agent's role is to synthesize
the analyzed lead data into different types of human-readable reports and prepare
data for multi-format export (PDF, Excel).

It uses an LLM to select a report type and then assembles the report from
modular components.
"""

import logging
from typing import Any, Dict, List, Literal, Tuple

import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from . import tools
from .state import AgentState
from .llm import llm

# Configure logging for the agent
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - [%(funcName)s] - %(message)s')

# --- 1. AI Summary & Report Section Builders ---

def _get_ai_report_analyst_summary(df: pd.DataFrame, report_title: str) -> str:
    """Uses an LLM to generate a high-level, executive-quality summary for a report."""
    logging.info(f"Generating AI Analyst summary for report: {report_title}")
    head_str = df.head().to_markdown()
    kpis = tools.generate_kpi_cards(df)

    prompt = f"""You are a world-class Senior Business Intelligence Analyst writing the introductory summary for a report titled "{report_title}".
Your audience is senior leadership. Be concise, insightful, and data-driven.

**Instructions:**
1.  Start with a powerful opening sentence that summarizes the key takeaway.
2.  In 2-3 paragraphs, elaborate on the most critical findings from the provided data context.
3.  Highlight key numbers from the KPIs (e.g., total leads, hot leads, pipeline value).
4.  Mention the most significant trend or segment performance (e.g., "The 'Technology' sector continues to be our strongest performer...").
5.  Conclude with a forward-looking statement or a key strategic implication.
6.  Do NOT use markdown headings (like ##). This is a text-only summary section.

**Data Context:**
- **Key KPIs:** {kpis}
- **Data Sample:**
{head_str}

**Your AI-Generated Summary:**
"""
    try:
        response = llm.invoke(prompt)
        return response.content
    except Exception as e:
        logging.error(f"Error invoking LLM for AI report summary: {e}", exc_info=True)
        return "An error occurred while generating the AI summary."

def _build_kpi_section(df: pd.DataFrame) -> Tuple[str, pd.DataFrame]:
    """Builds the KPI section, returning Markdown and a DataFrame for export."""
    kpis = tools.generate_kpi_cards(df)
    conv_rate = tools.get_conversion_rate(df).get('predicted_conversion_rate', 0)
    
    kpi_data = {
        "Metric": ["Total Leads", "Hot Leads", "Warm Leads", "Average Lead Score", "Predicted Conv. Rate", "Est. Pipeline Value"],
        "Value": [kpis['Total Leads'], kpis['Hot Leads'], kpis['Warm Leads'], kpis['Avg. Lead Score'], f"{conv_rate:.2%}", kpis['Est. Pipeline Value']]
    }
    kpi_df = pd.DataFrame(kpi_data)

    markdown = f"## Key Performance Indicators (KPIs)\n{kpi_df.to_markdown(index=False, headers=['Metric', 'Value'])}"
    return markdown, kpi_df

def _build_revenue_section(df: pd.DataFrame) -> Tuple[str, pd.DataFrame]:
    """Builds the revenue section, returning Markdown and a DataFrame for export."""
    revenue_by_status = df.groupby('Predicted Status')['Expected Revenue'].sum().sort_values(ascending=False).reset_index()
    
    markdown_df = revenue_by_status.copy()
    markdown_df['Expected Revenue'] = markdown_df['Expected Revenue'].apply(lambda x: f"${x:,.0f}")
    
    markdown = f"## Revenue Forecast by Lead Status\n{markdown_df.to_markdown(index=False)}"
    return markdown, revenue_by_status

def _build_segmentation_section(df: pd.DataFrame) -> Tuple[str, Dict[str, pd.DataFrame]]:
    """Builds the segmentation analysis section, returning Markdown and DataFrames for export."""
    top_industries_df = tools.get_top_industries(df, n=5)
    top_industries_df['Lead Score'] = top_industries_df['Lead Score'].round(1)
    
    country_summary_df = df.groupby('Country')['Lead Score'].agg(['mean', 'count']).sort_values(by='mean', ascending=False).head(5)
    country_summary_df.columns = ['Average Lead Score', 'Lead Count']
    country_summary_df = country_summary_df.reset_index()

    markdown = f"""## Segmentation Analysis
### Top 5 Industries by Average Lead Score
{top_industries_df.to_markdown(index=False)}

### Top 5 Countries by Average Lead Score
{country_summary_df.to_markdown(index=False)}
"""
    excel_data = {
        "Top Industries": top_industries_df,
        "Top Countries": country_summary_df
    }
    return markdown, excel_data

def _build_top_leads_section(df: pd.DataFrame, n: int = 10) -> Tuple[str, pd.DataFrame]:
    """Builds the top leads section, returning Markdown and a DataFrame for export."""
    top_leads_df = tools.get_top_leads(df, n=n)
    display_cols = ['Prospect ID', 'Lead Score', 'Predicted Status', 'Expected Revenue', 'Recommended Action']
    
    if top_leads_df.empty:
        return f"## Top {n} High-Priority Leads\nNo leads found.", pd.DataFrame(columns=display_cols)

    top_leads_df_display = top_leads_df[display_cols].copy()
    
    markdown_df = top_leads_df_display.copy()
    markdown_df['Expected Revenue'] = markdown_df['Expected Revenue'].apply(lambda x: f"${x:,.0f}")
    
    markdown = f"## Top {n} High-Priority Leads\n{markdown_df.to_markdown(index=False)}"
    return markdown, top_leads_df_display

def _build_recommendations_section(df: pd.DataFrame) -> Tuple[str, pd.DataFrame]:
    """Builds the recommendations section, returning Markdown and a DataFrame for export."""
    action_counts = df['Recommended Action'].value_counts().reset_index()
    action_counts.columns = ['Action', 'Count']
    summary_table = action_counts.to_markdown(index=False)
    
    markdown = f"""## Strategic Recommendations
### Recommended Actions Summary
{summary_table}

**Strategic Focus:**
- **Immediate Action:** Address all leads marked for 'Call Immediately' and 'Schedule Demo' within 24 hours to capitalize on high intent.
- **Nurturing:** Enroll leads in the 'Follow-up Email' and 'Nurture Campaign' segments into automated workflows.
- **Review:** Periodically review 'Low Priority' leads for any changes in engagement that might warrant re-evaluation.
"""
    return markdown, action_counts
# --- 2. Tool Selection using Pydantic and LLM ---

class ReportType(BaseModel):
    """The type of report to generate."""
    report_type: Literal[
        "executive_summary", "sales_report", "full_business_report"
    ] = Field(..., description="The type of report to generate based on the user's query.")

_TOOL_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an expert at understanding a user's request for a business report.
Choose the type of report that best fits the user's query.

Report Types:
- **executive_summary**: Use for high-level requests from leadership (e.g., "CEO report", "give me the summary", "management report", "quick overview"). This should be concise.
- **sales_report**: Use for requests from a sales team or manager (e.g., "weekly sales report", "sales report", "action items report"). This should focus on actionable leads and recommendations.
- **full_business_report**: Use for comprehensive requests (e.g., "generate a full report", "monthly report", "detailed business summary"). This includes all sections.
"""),
    ("human", "User Question: {user_question}")
])

_TOOL_CHAIN = _TOOL_PROMPT | llm.with_structured_output(ReportType)

# --- 3. Agent Execution ---

def report_agent(state: AgentState) -> Dict[str, Any]:
    """
    A LangGraph agent node that generates a full business intelligence report.
    It generates a markdown report and structured data for multi-format export.

    Args:
        state: The current state of the graph, containing the scored dataframe.

    Returns:
        A dictionary with the `intermediate_result` key, containing the
        complete report data (markdown, excel sheets, title).
    """
    logging.info("--- Executing Report Agent ---")
    try:
        df = state["uploaded_dataframe"]
        question = state["user_question"]

        required_cols = [
            'Lead Score', 'Predicted Status', 'Expected Revenue',
            'What is your current occupation', 'Prospect ID', 'Recommended Action',
            'Conversion Probability'
        ]
        if not all(col in df.columns for col in required_cols):
            raise KeyError(f"DataFrame is missing one or more required columns for report generation: {required_cols}")

        # Use LLM to decide which report to build
        tool_call = _TOOL_CHAIN.invoke({"user_question": question})
        report_type = tool_call.report_type
        logging.info(f"LLM selected report type: '{report_type}'")

        # --- Generate all data and markdown sections ---
        report_parts: List[str] = []
        excel_sheets: Dict[str, pd.DataFrame] = {}
        
        kpi_md, kpi_df = _build_kpi_section(df)
        excel_sheets["KPIs"] = kpi_df
        
        top_leads_md, top_leads_df = _build_top_leads_section(df, n=15)
        excel_sheets["Top Leads"] = top_leads_df
        
        recs_md, recs_df = _build_recommendations_section(df)
        excel_sheets["Recommendations"] = recs_df
        
        # --- Assemble the report from modular sections ---
        report_parts: List[str] = []
        report_title = "Business Intelligence Report"
        ai_summary = ""

        if report_type == "executive_summary":
            report_title = "Executive Summary"
            ai_summary = _get_ai_report_analyst_summary(df, report_title)
            report_parts.append(f"## AI-Generated Summary\n{ai_summary}")
            report_parts.append(kpi_md)
            
        elif report_type == "sales_report":
            report_title = "Sales Action Report"
            report_parts.append(top_leads_md)
            report_parts.append(recs_md)
            
        else: # full_business_report
            report_title = "Full Business Intelligence Report"
            ai_summary = _get_ai_report_analyst_summary(df, report_title)
            
            revenue_md, revenue_df = _build_revenue_section(df)
            excel_sheets["Revenue by Status"] = revenue_df
            
            segment_md, segment_dfs = _build_segmentation_section(df)
            excel_sheets.update(segment_dfs)
            
            report_parts.append(f"## AI-Generated Summary\n{ai_summary}")
            report_parts.append(kpi_md)
            report_parts.append(revenue_md)
            report_parts.append(segment_md)
            report_parts.append(top_leads_md)
            report_parts.append(recs_md)

        final_report_md = f"# {report_title}\n\n" + "\n\n".join(report_parts)
        structured_response = {
            "data": {
                "markdown": final_report_md,
                "excel_sheets": excel_sheets,
                "title": report_title,
                "ai_summary": ai_summary
            },
            "message": f"Successfully generated the {report_title}. You can now download it in different formats.",
            "type": "report"
        }
        return {"intermediate_result": structured_response}

    except KeyError as e:
        logging.error(f"Missing required column for report generation: {e}", exc_info=True)
        error_message = f"I can't generate the report because a required data column is missing: {e}. Please ensure the data is fully scored."
        return {"intermediate_result": {"data": None, "message": error_message, "type": "error"}}
    except Exception as e:
        logging.error(f"An unexpected error occurred in the report agent: {e}", exc_info=True)
        error_message = f"An unexpected error occurred while generating the report: {e}"
        return {"intermediate_result": {"data": None, "message": error_message, "type": "error"}}