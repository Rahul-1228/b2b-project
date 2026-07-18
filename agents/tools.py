"""
agents/tools.py

This module provides a collection of data analysis and manipulation functions
designed to be used as tools by LangGraph agents. These functions operate on a
pre-processed and scored pandas DataFrame, which is expected to be part of the
agent's state.

Each function is designed to be a self-contained, reusable tool that performs a
specific analytical task, such as filtering leads, calculating KPIs, or
summarizing data. They include error handling, logging, and clear documentation
to ensure they are robust and easy to integrate into an agentic workflow.
"""

import logging
from typing import Any, Dict, List, Optional

import pandas as pd

# --- Standard logging setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - [%(funcName)s] - %(message)s')


def _handle_error(e: Exception, required_cols: Optional[List[str]] = None) -> None:
    """Generic error handler for tools."""
    if isinstance(e, KeyError):
        logging.error(f"Missing required column: {e}. The DataFrame might not have been scored or is missing expected fields.")
    elif isinstance(e, ZeroDivisionError):
        logging.error("Division by zero occurred, likely due to an empty DataFrame.")
    else:
        logging.error(f"An unexpected error occurred: {e}")
    if required_cols:
        logging.info(f"This tool requires the following columns: {required_cols}")


def get_top_leads(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """
    Retrieves the top N leads based on their 'Lead Score'.

    Args:
        df: The scored leads DataFrame.
        n: The number of top leads to return.

    Returns:
        A DataFrame containing the top N leads, or an empty DataFrame on error.
    """
    required_cols = ['Lead Score']
    logging.info(f"Getting top {n} leads.")
    try:
        if not all(col in df.columns for col in required_cols):
            raise KeyError(f"Missing one of required columns: {required_cols}")
        return df.sort_values("Lead Score", ascending=False).head(n)
    except Exception as e:
        _handle_error(e, required_cols)
        return pd.DataFrame()


def get_hot_leads(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filters the DataFrame to return only 'Hot Leads'.

    Args:
        df: The scored leads DataFrame.

    Returns:
        A DataFrame containing only leads with 'Predicted Status' as '🔥 Hot Lead',
        or an empty DataFrame on error.
    """
    required_cols = ['Predicted Status']
    logging.info("Filtering for hot leads.")
    try:
        if not all(col in df.columns for col in required_cols):
            raise KeyError(f"Missing one of required columns: {required_cols}")
        return df[df['Predicted Status'] == '🔥 Hot Lead']
    except Exception as e:
        _handle_error(e, required_cols)
        return pd.DataFrame()


def get_warm_leads(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filters the DataFrame to return only 'Warm Leads'.

    Args:
        df: The scored leads DataFrame.

    Returns:
        A DataFrame containing only leads with 'Predicted Status' as '📈 Warm Lead',
        or an empty DataFrame on error.
    """
    required_cols = ['Predicted Status']
    logging.info("Filtering for warm leads.")
    try:
        if not all(col in df.columns for col in required_cols):
            raise KeyError(f"Missing one of required columns: {required_cols}")
        return df[df['Predicted Status'] == '📈 Warm Lead']
    except Exception as e:
        _handle_error(e, required_cols)
        return pd.DataFrame()


def get_cold_leads(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filters the DataFrame to return 'Medium' and 'Cold' leads.

    Args:
        df: The scored leads DataFrame.

    Returns:
        A DataFrame containing leads with 'Predicted Status' as '✉️ Medium Lead'
        or '🧊 Cold Lead', or an empty DataFrame on error.
    """
    required_cols = ['Predicted Status']
    logging.info("Filtering for cold and medium leads.")
    try:
        if not all(col in df.columns for col in required_cols):
            raise KeyError(f"Missing one of required columns: {required_cols}")
        return df[df['Predicted Status'].isin(['✉️ Medium Lead', '🧊 Cold Lead'])]
    except Exception as e:
        _handle_error(e, required_cols)
        return pd.DataFrame()


def get_top_industries(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """
    Calculates the average lead score for each industry and returns the top N.

    Args:
        df: The scored leads DataFrame.
        n: The number of top industries to return.

    Returns:
        A DataFrame with 'What is your current occupation' and 'Lead Score'
        for the top N industries, or an empty DataFrame on error.
    """
    required_cols = ['What is your current occupation', 'Lead Score']
    logging.info(f"Getting top {n} industries by average lead score.")
    try:
        if not all(col in df.columns for col in required_cols):
            raise KeyError(f"Missing one of required columns: {required_cols}")
        return df.groupby('What is your current occupation')['Lead Score'].mean().sort_values(ascending=False).head(n).reset_index()
    except Exception as e:
        _handle_error(e, required_cols)
        return pd.DataFrame()


def get_top_lead_sources(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """
    Calculates the average lead score for each lead source and returns the top N.

    Args:
        df: The scored leads DataFrame.
        n: The number of top lead sources to return.

    Returns:
        A DataFrame with 'Lead Source' and 'Lead Score' for the top N sources,
        or an empty DataFrame on error.
    """
    required_cols = ['Lead Source', 'Lead Score']
    logging.info(f"Getting top {n} lead sources by average lead score.")
    try:
        if not all(col in df.columns for col in required_cols):
            raise KeyError(f"Missing one of required columns: {required_cols}")
        return df.groupby('Lead Source')['Lead Score'].mean().sort_values(ascending=False).head(n).reset_index()
    except Exception as e:
        _handle_error(e, required_cols)
        return pd.DataFrame()


def get_expected_revenue(df: pd.DataFrame) -> Dict[str, float]:
    """
    Calculates the total expected revenue from all leads in the DataFrame.

    Args:
        df: The scored leads DataFrame, which must contain an 'Expected Revenue' column.

    Returns:
        A dictionary with the total expected revenue, or {'total_expected_revenue': 0.0} on error.
    """
    required_cols = ['Expected Revenue']
    logging.info("Calculating total expected revenue.")
    try:
        if not all(col in df.columns for col in required_cols):
            raise KeyError(f"Missing one of required columns: {required_cols}")
        total_revenue = df['Expected Revenue'].sum()
        return {'total_expected_revenue': total_revenue}
    except Exception as e:
        _handle_error(e, required_cols)
        return {'total_expected_revenue': 0.0}


def get_pipeline_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Provides a summary of the sales pipeline, including lead counts by status.

    Args:
        df: The scored leads DataFrame.

    Returns:
        A dictionary summarizing the pipeline, or an empty dictionary on error.
    """
    required_cols = ['Predicted Status']
    logging.info("Generating sales pipeline summary.")
    try:
        if not all(col in df.columns for col in required_cols):
            raise KeyError(f"Missing one of required columns: {required_cols}")
        status_counts = df['Predicted Status'].value_counts().to_dict()
        summary = {
            "total_leads": len(df),
            "leads_by_status": status_counts
        }
        return summary
    except Exception as e:
        _handle_error(e, required_cols)
        return {}


def get_conversion_rate(df: pd.DataFrame) -> Dict[str, float]:
    """
    Calculates the predicted conversion rate based on probabilities.
    A lead is considered a predicted conversion if its probability is >= 0.5.

    Args:
        df: The scored leads DataFrame.

    Returns:
        A dictionary with the predicted conversion rate, or {'predicted_conversion_rate': 0.0} on error.
    """
    required_cols = ['Conversion Probability']
    logging.info("Calculating predicted conversion rate.")
    try:
        if not all(col in df.columns for col in required_cols):
            raise KeyError(f"Missing one of required columns: {required_cols}")
        if df.empty:
            return {'predicted_conversion_rate': 0.0}
        predicted_conversions = (df['Conversion Probability'] >= 0.5).sum()
        rate = predicted_conversions / len(df)
        return {'predicted_conversion_rate': rate}
    except Exception as e:
        _handle_error(e, required_cols)
        return {'predicted_conversion_rate': 0.0}


def get_company_summary(df: pd.DataFrame, prospect_id: str) -> Optional[Dict[str, Any]]:
    """
    Retrieves a detailed summary for a single company/lead by its Prospect ID.

    Args:
        df: The scored leads DataFrame.
        prospect_id: The unique identifier for the lead.

    Returns:
        A dictionary containing the lead's data, or None if not found or on error.
    """
    required_cols = ['Prospect ID']
    logging.info(f"Getting summary for Prospect ID: {prospect_id}")
    try:
        if not all(col in df.columns for col in required_cols):
            raise KeyError(f"Missing one of required columns: {required_cols}")
        lead_data = df[df['Prospect ID'] == prospect_id]
        if lead_data.empty:
            logging.warning(f"No lead found with Prospect ID: {prospect_id}")
            return None
        return lead_data.iloc[0].to_dict()
    except Exception as e:
        _handle_error(e, required_cols)
        return None


def search_company(df: pd.DataFrame, prospect_id: str) -> pd.DataFrame:
    """Alias for get_company_summary, but returns a DataFrame."""
    required_cols = ['Prospect ID']
    logging.info(f"Searching for Prospect ID: {prospect_id}")
    try:
        if 'Prospect ID' not in df.columns:
            raise KeyError("Missing required column: 'Prospect ID'")
        lead_data = df[df['Prospect ID'] == prospect_id]
        if lead_data.empty:
            logging.warning(f"No lead found with Prospect ID: {prospect_id}")
        return lead_data
    except Exception as e:
        _handle_error(e, required_cols)
        return pd.DataFrame()


def filter_by_country(df: pd.DataFrame, country: str) -> pd.DataFrame:
    """Filters the DataFrame by a specific country."""
    return df[df['Country'] == country]


def filter_by_industry(df: pd.DataFrame, industry: str) -> pd.DataFrame:
    """Filters the DataFrame by a specific industry ('What is your current occupation')."""
    return df[df['What is your current occupation'] == industry]


def filter_by_priority(df: pd.DataFrame, priority: str) -> pd.DataFrame:
    """Filters the DataFrame by priority (e.g., 'Hot', 'Warm', 'Cold')."""
    return df[df['Predicted Status'].str.contains(priority, case=False, na=False)]


def top_recommendations(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Gets the most frequent recommended actions."""
    return df['Recommended Action'].value_counts().head(n).reset_index()


def generate_kpi_cards(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generates a dictionary of key performance indicators (KPIs) for the dashboard.

    Args:
        df: The scored leads DataFrame.

    Returns:
        A dictionary of KPIs, or a default dictionary on error.
    """
    required_cols = ['Predicted Status', 'Lead Score', 'Expected Revenue']
    logging.info("Generating KPI cards.")
    try:
        if not all(col in df.columns for col in required_cols):
            raise KeyError(f"Missing one of required columns: {required_cols}")
        status_counts = df['Predicted Status'].value_counts()
        return {
            "Total Leads": len(df),
            "Hot Leads": status_counts.get("🔥 Hot Lead", 0),
            "Warm Leads": status_counts.get("📈 Warm Lead", 0),
            "Avg. Lead Score": f"{df['Lead Score'].mean():.1f}",
            "Est. Pipeline Value": f"${df['Expected Revenue'].sum():,.0f}"
        }
    except Exception as e:
        _handle_error(e, required_cols)
        return {
            "Total Leads": 0, "Hot Leads": 0, "Warm Leads": 0,
            "Avg. Lead Score": "N/A", "Est. Pipeline Value": "$0"
        }