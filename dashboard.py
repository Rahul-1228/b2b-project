"""
dashboard.py
AI-Powered B2B Lead Scoring and Sales Intelligence System

This Streamlit application serves as the front-end for the lead scoring system.
It allows users to upload their own lead data in a CSV file and receive
real-time predictions and actionable insights.

Run: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import joblib
import shap
import os
import re
import numpy as np
import logging
import plotly.express as px
import time
import matplotlib.pyplot as plt
import base64
from io import BytesIO
import zipfile
from typing import Dict, Any, List, Optional, Tuple

# --- LangGraph Agent Imports ---
from agents.graph import run_graph
from agents.pdf_utils import create_pdf_report
from agents.llm import llm
from langchain_core.messages import AIMessage, HumanMessage

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Optional Dependency Imports ---
try:
    from pptx import Presentation
    from pptx.util import Inches, Pt
    PPTX_AVAILABLE = True
except ImportError:
    PPTX_AVAILABLE = False

KALEIDO_AVAILABLE = True # Will be checked later

# --- 1. Page Configuration & Constants ----------------------------------------
st.set_page_config(
    page_title="SR Analytics | AI Lead Intelligence",
    page_icon="S",
    layout="wide",
)

MODEL_FILE = "best_model.joblib"
COLUMNS_FILE = "model_feature_columns.joblib"
EXPLAINER_FILE = "shap_explainer.joblib"

REQUIRED_COLUMNS = [
    'Lead Origin', 'Lead Source', 'Do Not Email', 'Do Not Call',
    'TotalVisits', 'Total Time Spent on Website', 'Page Views Per Visit',
    'Last Activity', 'Country', 'Specialization', 'How did you hear about X Education',
    'What is your current occupation', 'What matters most to you in choosing a course',
    'Search', 'Digital Advertisement', 'Through Recommendations', 'A free copy of Mastering The Interview'
]

ICONS = {
    "users": """<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>""",
    "flame": """<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3-1.072-2.143-.224-4.054 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0c0-1.153.433-2.294 1-3a2.5 2.5 0 0 0 2.5 2.5z"/></svg>""",
    "dollar-sign": """<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>""",
    "crosshair": """<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="22" y1="12" x2="18" y2="12"/><line x1="6" y1="12" x2="2" y2="12"/><line x1="12" y1="6" x2="12" y2="2"/><line x1="12" y1="22" x2="12" y2="18"/></svg>""",
    "circle-dot": """<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="1"/></svg>""",
    "bot": """<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 8V4H8"/><rect width="16" height="12" x="4" y="8" rx="2"/><path d="M2 14h2"/><path d="M20 14h2"/><path d="M15 13v2"/><path d="M9 13v2"/></svg>""",
    "database": """<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>""",
    "brain-circuit": """<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 5a3 3 0 1 0-5.993.129M12 5a3 3 0 1 1 5.993.129M15 13a3 3 0 1 0-5.993.129M15 13a3 3 0 1 1 5.993.129M6.007 13.129A3 3 0 1 0 9 18a3 3 0 0 0-3-4.871Z"/><path d="M6.007 13.129A3 3 0 1 1 9 8a3 3 0 0 1-3 4.871Z"/><path d="M9 8h1"/><path d="M9 18h1"/><path d="M14 13h1"/><path d="M12 5h-1"/><path d="m14.5 10.5-1-1"/><path d="m9.5 15.5-1-1"/><path d="m12 19-1-1"/><path d="m12 7-1-1"/></svg>""",
    "user": """<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>""",
    "file-text": """<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/><line x1="10" y1="9" x2="8" y2="9"/></svg>""",
    "hash": """<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="4" y1="9" x2="20" y2="9"/><line x1="4" y1="15" x2="20" y2="15"/><line x1="10" y1="3" x2="8" y2="21"/><line x1="16" y1="3" x2="14" y2="21"/></svg>""",
    "bar-chart-2": """<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>""",
    "check-circle-2": """<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22c5.523 0 10-4.477 10-10S17.523 2 12 2 2 6.477 2 12s4.477 10 10 10z"/><path d="m9 12 2 2 4-4"/></svg>""",
    "upload-cloud": """<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242"/><path d="M12 12v9"/><path d="m16 16-4-4-4 4"/></svg>""",
}

POWER_BI_STYLE_LAYOUT = {
    "font_family": "Segoe UI, Arial, sans-serif",
    "font_color": "#F8FAFC",
    "title_font_size": 18,
    "legend_font_size": 12,
    "xaxis": {
        "gridcolor": "rgba(255, 255, 255, 0.05)",
        "linecolor": "rgba(255, 255, 255, 0.2)",
        "zerolinecolor": "rgba(255, 255, 255, 0.2)",
        "title_standoff": 15,
        "automargin": True,
    },
    "yaxis": {
        "gridcolor": "rgba(255, 255, 255, 0.05)",
        "linecolor": "rgba(255, 255, 255, 0.2)",
        "zerolinecolor": "rgba(255, 255, 255, 0.2)",
        "title_standoff": 15,
        "automargin": True,
    },
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "legend": {
        "bgcolor": "rgba(0,0,0,0)",
        "bordercolor": "rgba(255, 255, 255, 0.1)",
        "borderwidth": 0,
        "orientation": "h",
        "yanchor": "bottom",
        "y": 1.02,
        "xanchor": "right",
        "x": 1,
        "font_size": 11,
    },
    "margin": {"l": 70, "r": 40, "t": 80, "b": 70},
    "hoverlabel": {
        "bgcolor": "#0F172A",
        "bordercolor": "rgba(255, 255, 255, 0.2)",
        "font_family": "Segoe UI, Arial, sans-serif",
    },
    "height": 450,
}
# --- 2. Artifact Loading & Caching --------------------------------------------
@st.cache_resource
def load_artifacts() -> Optional[Dict[str, Any]]:
    """Loads all necessary model artifacts, handling potential errors."""
    artifacts = {}
    try:
        artifacts["model"] = joblib.load(MODEL_FILE)
        artifacts["columns"] = joblib.load(COLUMNS_FILE)
        artifacts["explainer"] = joblib.load(EXPLAINER_FILE)
        logging.info("All model artifacts loaded successfully.")
        return artifacts
    except FileNotFoundError as e:
        st.error(f"**Critical Error:** Could not find a required model file: `{e.filename}`.")
        st.warning("Please ensure the model has been trained by running `train_model.py` in the project root.")
        return None

@st.cache_data
def convert_df_to_csv(df: pd.DataFrame) -> bytes:
    """Converts a DataFrame to a CSV file for downloading."""
    return df.to_csv(index=False).encode('utf-8')

# --- 3. Data Processing & Business Logic --------------------------------------
def validate_dataframe(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Checks if the uploaded dataframe contains all required columns."""
    missing_cols = list(set(REQUIRED_COLUMNS) - set(df.columns))
    return not missing_cols, missing_cols

def get_recommendation(probability: float) -> Tuple[str, str]:
    """Returns a lead status and recommended action based on conversion probability."""
    if probability >= 0.80: return "Hot Lead", "Call Immediately"
    if 0.60 <= probability < 0.80: return "Warm Lead", "Schedule Demo"
    if 0.40 <= probability < 0.60: return "Medium Lead", "Marketing Email"
    return "Cold Lead", "Nurture Campaign"

def calculate_momentum_score(df: pd.DataFrame) -> pd.Series:
    """Creates a 'Hawkes Intensity' proxy score based on user activity."""
    time_spent = df.get('Total Time Spent on Website', 0)
    visits = df.get('TotalVisits', 0)
    # Normalize and combine, handling division by zero
    momentum = (np.log1p(time_spent) * 5) + (np.log1p(visits) * 2)
    # Scale to 0-100
    if momentum.max() > 0:
        return (momentum / momentum.max()) * 100
    return pd.Series(0, index=df.index)

def run_prediction_pipeline(df: pd.DataFrame, artifacts: Dict[str, Any], avg_deal_size: int) -> Optional[pd.DataFrame]:
    """Runs the full prediction pipeline on user-uploaded data using the trained model pipeline."""
    df_cleaned = df.copy()
    df_cleaned.replace('Select', np.nan, inplace=True)

    model_pipeline = artifacts["model"]
    # The pipeline handles all preprocessing. We just pass the raw (but validated) dataframe.
    probabilities = model_pipeline.predict_proba(df_cleaned)[:, 1]

    results_df = df.copy()
    if 'Prospect ID' not in results_df.columns:
        results_df['Prospect ID'] = [f"Lead_{i+1}" for i in range(len(results_df))]
        
    results_df['Lead Score'] = (probabilities * 100).round(1)
    results_df['Conversion Probability'] = probabilities
    status_action = results_df['Conversion Probability'].apply(get_recommendation)
    results_df['Predicted Status'], results_df['Recommended Action'] = zip(*status_action)
    results_df['Hawkes Intensity'] = calculate_momentum_score(results_df)
    results_df['Expected Revenue'] = results_df['Conversion Probability'] * avg_deal_size

    return results_df.sort_values("Lead Score", ascending=False)

# --- 4. UI Components ---------------------------------------------------------

def display_kpi_cards(df: pd.DataFrame):
    """Displays four modern, custom-styled KPI cards in a Salesforce style."""
    with st.container(): # This container is just for grouping, columns handle layout
        # --- Data Calculation ---
        total_leads = len(df)
        hot_leads = df['Predicted Status'].str.contains('Hot').sum()
        expected_revenue = df['Expected Revenue'].sum()
        conv_rate = df[df['Conversion Probability'] >= 0.5].shape[0] / df.shape[0] if not df.empty else 0

        # --- Trend Simulation (for visual purposes) ---
        # In a real app, this would come from historical data comparison
        total_leads_trend = 12.5
        hot_leads_trend = -5.2
        revenue_trend = 21.0
        conv_rate_trend = 1.1

        if expected_revenue >= 1_000_000:
            revenue_str = f"${expected_revenue/1_000_000:.2f}M"
        else:
            revenue_str = f"${expected_revenue/1_000:.1f}K"

        kpis = [
            {"icon": ICONS["users"], "title": "Total Leads", "value": f"{total_leads:,}", "trend": total_leads_trend},
            {"icon": ICONS["flame"], "title": "Hot Leads", "value": f"{hot_leads:,}", "trend": hot_leads_trend},
            {"icon": ICONS["dollar-sign"], "title": "Expected Revenue", "value": revenue_str, "trend": revenue_trend},
            {"icon": ICONS["crosshair"], "title": "Conversion Rate", "value": f"{conv_rate:.1%}", "trend": conv_rate_trend},
        ]

        cols = st.columns(4)
        for i, kpi in enumerate(kpis):
            with cols[i]:
                trend_color = "var(--success-color)" if kpi['trend'] > 0 else "var(--danger-color)"
                trend_icon = "▲" if kpi['trend'] > 0 else "▼" # You can also use SVG icons here
                st.markdown(
                    f"""
                    <div class="kpi-card-new">
                        <div class="kpi-icon-new">{kpi['icon']}</div>
                        <div class="kpi-title-new">{kpi['title']}</div>
                        <div class="kpi-value-new">{kpi['value']}</div>
                        <div class="kpi-trend-container">
                            <span class="kpi-trend" style="color: {trend_color};">
                                {trend_icon} {abs(kpi['trend']):.1f}%
                            </span>
                             vs last period
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

def display_header(df: Optional[pd.DataFrame] = None):
    """Displays the custom header with logo, title, and status block."""
    record_count = f"{len(df):,}" if df is not None else 'N/A'
    st.markdown(f"""
    <div class="header-container-new">
        <div class="header-left">
            <p class="brand-title-new">SR Analytics</p>
            <h1 class="main-title-new">AI B2B Lead Intelligence Platform</h1>
            <p class="sub-title-new">Enterprise Sales Intelligence & Revenue Optimization</p>
        </div>
        <div class="header-right">
            <div class="status-grid">
                <div class="status-card-new">
                    <div class="status-label"><span class="online">{ICONS['circle-dot']}</span> AI Status</div>
                    <div class="status-value">Online</div>
                </div>
                <div class="status-card-new">
                    <div class="status-label">{ICONS['database']} Records</div>
                    <div class="status-value">{record_count}</div>
                </div>
                <div class="status-card-new">
                    <div class="status-label">{ICONS['bot']} Model</div>
                    <div class="status-value">Lead Scoring v2.0</div>
                </div>
                <div class="status-card-new">
                    <div class="status-label">{ICONS['brain-circuit']} Engine</div>
                    <div class="status-value">Groq LLM + ML</div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

def display_main_table(df: pd.DataFrame):
    """Renders the main, styled dataframe of leads with status badges."""
    df_display = df.copy()

    # Create a cleaner status for the badge display, removing the emoji
    df_display['Status Badge'] = df_display['Predicted Status']

    def style_status_badge(val):
        """Applies CSS to a cell to make it look like a status badge."""
        status = val.split(" ")[0]  # Hot, Warm, etc.

        color_map = {
            "Hot":    {"bg": "rgba(239, 68, 68, 0.15)", "text": "#F87171"},
            "Warm":   {"bg": "rgba(245, 158, 11, 0.15)", "text": "#FBBF24"},
            "Medium": {"bg": "rgba(59, 130, 246, 0.15)", "text": "#60A5FA"},
            "Cold":   {"bg": "rgba(107, 114, 128, 0.15)", "text": "#9CA3AF"}
        }
        style = color_map.get(status, {"bg": "transparent", "text": "inherit"})

        # This styles the <td> element. We can't create a true "badge" inside,
        # but we can make the cell itself look like a status indicator.
        return f'background-color: {style["bg"]}; color: {style["text"]}; font-weight: 600; border-radius: 6px; text-align: center;'

    display_cols = {
        'Prospect ID': 'Lead ID', 'What is your current occupation': 'Occupation', 'Country': 'Country',
        'Lead Score': 'Score', 'Conversion Probability': 'P(Conv)', 'Hawkes Intensity': 'Momentum',
        'Status Badge': 'Status', 'Recommended Action': 'Next Action'
    }

    # Select and rename columns for display
    df_to_show = df_display[display_cols.keys()].rename(columns=display_cols)

    with st.container():
        styled_df = (
            df_to_show.style
            .map(style_status_badge, subset=['Status'])
            .format({'Score': '{:.1f}', 'P(Conv)': '{:.1%}', 'Momentum': '{:.0f}'})
        )
        st.dataframe(styled_df, use_container_width=True, height=400)

def format_chat_for_export(chat_history: List[Dict[str, Any]]) -> str:
    """Formats the chat history into a Markdown string for export."""
    export_string = "# B2B Sales AI Assistant - Conversation\n\n"
    for msg in chat_history:
        role = "👤 User" if msg["role"] == "user" else "🤖 Assistant"
        export_string += f"**{role}:**\n{msg['content']}\n\n"
    return export_string

def stream_text_response(text: str):
    """Yields words from a text string with a small delay to simulate typing."""
    for word in text.split():
        yield word + " "
        time.sleep(0.02)

def svg_to_data_uri(svg: str) -> str:
    """Converts an SVG string to a data URI."""
    encoded_svg = base64.b64encode(svg.encode("utf-8")).decode("utf-8")
    return f"data:image/svg+xml;base64,{encoded_svg}"

def create_excel_report(sheets: Dict[str, pd.DataFrame]) -> bytes:
    """Creates an Excel report from a dictionary of DataFrames."""
    output = BytesIO()
    # openpyxl is the engine for .xlsx files
    try:
        writer = pd.ExcelWriter(output, engine='openpyxl')
    except ImportError:
        st.warning("`openpyxl` is not installed. Excel export may not work. Please run `pip install openpyxl`.")
        return b""
    with writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    return output.getvalue()

def _format_text_for_ppt(content: Any) -> str:
    """
    Cleans and formats text content for PowerPoint slides.
    - Converts dictionaries to a key-value string.
    - Removes basic Markdown syntax (bold, headings) while preserving structure.
    """
    if isinstance(content, dict):
        return "\n".join([f"{key.replace('_', ' ').title()}: {value}" for key, value in content.items()])

    text = str(content)
    # Remove bold/italic markers
    text = text.replace("**", "").replace("__", "")
    # Handle headings (remove hashes, add newline)
    text = re.sub(r'^#+\s+', '', text, flags=re.MULTILINE)
    # Standardize bullet points
    text = re.sub(r'^\s*[\*\-]\s*', '• ', text, flags=re.MULTILINE)
    return text

def create_ppt_report(report_data: Dict[str, Any]) -> bytes:
    """
    Creates a PowerPoint presentation from report data.
    This function is designed to be robust by avoiding direct placeholder indexing
    and using text boxes for content. It handles basic Markdown formatting.

    NOTE: Requires `pip install python-pptx`
    """
    if not PPTX_AVAILABLE:
        # This will be caught by the calling function which will display a message.
        raise ImportError("python-pptx is not installed. Cannot create PowerPoint report.")

    try:
        prs = Presentation()
        prs.slide_width = Inches(16)
        prs.slide_height = Inches(9)

        # --- Title Slide ---
        blank_slide_layout = prs.slide_layouts[6] # Blank layout
        slide = prs.slides.add_slide(blank_slide_layout)

        title_box = slide.shapes.add_textbox(Inches(1), Inches(2.5), Inches(14), Inches(2))
        tf = title_box.text_frame
        tf.text = report_data.get('title', "AI Business Report")
        p = tf.paragraphs[0]
        p.font.bold = True
        p.font.size = Pt(44)

        subtitle_box = slide.shapes.add_textbox(Inches(1), Inches(4.5), Inches(14), Inches(1))
        tf = subtitle_box.text_frame
        tf.text = "Generated by the B2B AI Sales Intelligence System"
        p = tf.paragraphs[0]
        p.font.size = Pt(24)

        # --- AI Summary Slide ---
        if report_data.get("ai_summary"):
            title_only_layout = prs.slide_layouts[5]
            slide = prs.slides.add_slide(title_only_layout)
            slide.shapes.title.text = "AI-Generated Executive Summary"

            content_box = slide.shapes.add_textbox(Inches(1), Inches(1.5), Inches(14), Inches(6.5))
            tf = content_box.text_frame
            tf.text = _format_text_for_ppt(report_data["ai_summary"])
            tf.word_wrap = True
            for paragraph in tf.paragraphs:
                paragraph.font.size = Pt(14)

        # --- KPI Table Slide ---
        kpi_df = report_data.get('excel_sheets', {}).get('KPIs')
        if kpi_df is not None and not kpi_df.empty:
            title_only_layout = prs.slide_layouts[5]
            slide = prs.slides.add_slide(title_only_layout)
            slide.shapes.title.text = "Key Performance Indicators"

            rows, cols = kpi_df.shape[0] + 1, kpi_df.shape[1]
            table = slide.shapes.add_table(rows, cols, Inches(1), Inches(1.5), Inches(14), Inches(0.8 * rows)).table

            for col_idx, col_name in enumerate(kpi_df.columns):
                table.cell(0, col_idx).text = col_name
                table.cell(0, col_idx).text_frame.paragraphs[0].font.bold = True

            for row_idx, row_data in enumerate(kpi_df.itertuples(index=False)):
                for col_idx, cell_value in enumerate(row_data):
                    table.cell(row_idx + 1, col_idx).text = str(cell_value)

        ppt_buffer = BytesIO()
        prs.save(ppt_buffer)
        return ppt_buffer.getvalue()

    except Exception as e:
        logging.error(f"Failed to create PowerPoint report: {e}", exc_info=True)
        raise

def create_charts_zip(df: pd.DataFrame) -> bytes:
    """
    Creates a zip file containing all dashboard charts as PNG images.
    NOTE: Requires `pip install kaleido`
    """
    global KALEIDO_AVAILABLE
    zip_buffer = BytesIO()
    try:
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zipf:
            # Generate and write each chart
            fig1 = px.histogram(df, x="Lead Score", nbins=20, title="Lead Score Distribution", template="plotly_dark")
            fig1.update_layout(**POWER_BI_STYLE_LAYOUT, hovermode='x')
            zipf.writestr("lead_score_distribution.png", fig1.to_image(format="png"))

            fig2 = px.pie(df, names='Recommended Action', title='Distribution of Recommended Actions', hole=0.3, template="plotly_dark")
            fig2.update_traces(textposition='inside', textinfo='percent+label')
            pie_layout_args = {**POWER_BI_STYLE_LAYOUT}
            pie_layout_args['legend'] = {**pie_layout_args['legend'], 'orientation': 'v', 'x': 1.1, 'y': 0.5, 'yanchor': 'middle', 'xanchor': 'left'}
            fig2.update_layout(**pie_layout_args, hovermode='closest')
            zipf.writestr("recommended_actions_pie.png", fig2.to_image(format="png"))
            # Add more charts as needed from the `display_charts` function
    except ValueError as e:
        if "requires the kaleido package" in str(e):
            KALEIDO_AVAILABLE = False
            logging.warning("Kaleido not found for chart export. Please run `pip install kaleido`.")
        # Do not re-raise, just return empty buffer
    zip_buffer.seek(0)
    return zip_buffer.getvalue()

def display_export_center():
    """Renders the Export Center UI for downloading data and reports."""
    st.subheader("Export Center")
    st.markdown("<p class='secondary-text' style='text-align: center; max-width: 700px; margin: 0 auto 2rem auto;'>Download your scored leads, generated reports, and other assets in various formats for analysis and presentation.</p>", unsafe_allow_html=True)

    # --- Primary Report Downloads ---
    st.markdown("<h5>Primary Reports</h5>", unsafe_allow_html=True)
    if 'export_report_data' not in st.session_state:
        st.info("No report has been generated yet. Ask the AI Sales Assistant to 'generate a full business report' to enable downloads.")
    else:
        report_data = st.session_state.export_report_data
        title = report_data.get("title", "report")
        safe_title = "".join(c for c in title if c.isalnum() or c in " _-").rstrip()

        cols = st.columns(4)
        with cols[0]:
            st.markdown(f"""<div class="export-card">{ICONS['file-text']}<h5>PDF Report</h5><p>A professional document for formal reporting and sharing.</p>""", unsafe_allow_html=True)
            try:
                pdf_bytes = create_pdf_report(report_data["markdown"], title)
                st.download_button("Download PDF", pdf_bytes, f"{safe_title}.pdf", "application/pdf", use_container_width=True)
            except ImportError:
                st.button("Download PDF", help="PDF export disabled. Install `fpdf2`.", disabled=True, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with cols[1]:
            st.markdown(f"""<div class="export-card">{ICONS['database']}<h5>Excel Workbook</h5><p>All report data in sheets for deep-dive analysis.</p>""", unsafe_allow_html=True)
            excel_bytes = create_excel_report(report_data.get("excel_sheets", {}))
            if excel_bytes:
                st.download_button("Download Excel", excel_bytes, f"{safe_title}.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
            else:
                st.button("Download Excel", help="No data available for Excel export.", disabled=True, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with cols[2]:
            st.markdown(f"""<div class="export-card">{ICONS['bar-chart-2']}<h5>PowerPoint Deck</h5><p>A slide deck with key insights for presentations.</p>""", unsafe_allow_html=True)
            if PPTX_AVAILABLE:
                ppt_bytes = create_ppt_report(report_data)
                st.download_button("Download PPT", ppt_bytes, f"{safe_title}.pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation", use_container_width=True)
            else:
                st.button("Download PPT", help="PPTX export disabled. Install `python-pptx`.", disabled=True, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with cols[3]:
            st.markdown(f"""<div class="export-card">{ICONS['hash']}<h5>Scored Leads (CSV)</h5><p>The complete dataset with all scores and predictions.</p>""", unsafe_allow_html=True)
            csv_bytes = convert_df_to_csv(st.session_state.results_df)
            st.download_button("Download CSV", csv_bytes, "predicted_leads.csv", "text/csv", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

    # --- Secondary Asset Downloads ---
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<h5>Other Assets</h5>", unsafe_allow_html=True)
    cols = st.columns(4)
    with cols[0]:
        st.markdown(f"""<div class="export-card">{ICONS['hash']}<h5>Scored Leads (CSV)</h5><p>The complete dataset with all scores and predictions.</p>""", unsafe_allow_html=True)
        csv_bytes = convert_df_to_csv(st.session_state.results_df)
        st.download_button("Download CSV", csv_bytes, "predicted_leads.csv", "text/csv", use_container_width=True, key="export_predicted_csv")
        st.markdown("</div>", unsafe_allow_html=True)

    with cols[1]:
        st.markdown(f"""<div class="export-card">{ICONS['bar-chart-2']}<h5>All Charts (ZIP)</h5><p>All dashboard charts exported as PNG images.</p>""", unsafe_allow_html=True)
        charts_zip = create_charts_zip(st.session_state.results_df)
        if KALEIDO_AVAILABLE and charts_zip:
            st.download_button("Download ZIP", charts_zip, "dashboard_charts.zip", "application/zip", use_container_width=True, key="export_charts_zip")
        else:
            st.button("Download ZIP", help="Chart export disabled. Install `kaleido`.", disabled=True, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with cols[2]:
        st.markdown(f"""<div class="export-card">{ICONS['bot']}<h5>Chat History (MD)</h5><p>A markdown file of the full AI assistant conversation.</p>""", unsafe_allow_html=True)
        if st.session_state.get("chat_messages"):
            export_data = format_chat_for_export(st.session_state.chat_messages)
            st.download_button("Download MD", data=export_data, file_name="conversation.md", mime="text/markdown", use_container_width=True, key="export_conversation")
        else:
            st.button("Download MD", help="No chat history to export.", disabled=True, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

def display_ai_summary(df: pd.DataFrame):
    """Generates and displays a high-level AI summary of the data for the main dashboard."""
    st.subheader("AI Executive Summary")
    with st.container(border=True, height=250):
        with st.spinner("💡 Generating AI-powered insights..."):
            kpis = {
                "Total Leads": len(df),
                "Hot Leads": df['Predicted Status'].str.contains('Hot').sum(),
                "Pipeline Value": f"${df['Expected Revenue'].sum():,.0f}"
            }
            prompt = f"""As a senior business analyst, provide a 2-paragraph executive summary based on this data for a dashboard.
            Focus on the most critical insight a busy executive needs to know. Be concise and data-driven.
            Do not use markdown headings.
            Key KPIs: {kpis}
            Top 5 Lead Occupations: {df['What is your current occupation'].value_counts().nlargest(5).index.tolist()}
            Your summary:"""
            try:
                response = llm.invoke(prompt)
                st.markdown(response.content)
            except Exception as e:
                logging.error(f"Dashboard AI summary generation failed: {e}")
                st.warning("Could not generate AI summary at this time.")

def display_overview_section(df: pd.DataFrame):
    """Renders the main overview section with top leads and AI summary."""
    try:
        col1, col2 = st.columns([2, 1])
        with col1:
            st.subheader("Top Priority Leads")
            display_main_table(df.head(20))
        with col2:
            st.subheader("AI Executive Summary")
            display_ai_summary(df) # This function already has a container
    except Exception as e:
        st.error(f"An error occurred while displaying the overview: {e}")
        logging.error(f"Overview tab error: {e}", exc_info=True)

def display_performance_section(df: pd.DataFrame, artifacts: Dict[str, Any]):
    """Renders the Performance Deep Dive tab."""
    try:
        st.subheader("Performance Segmentation")
        with st.container(border=True):
            col1, col2 = st.columns(2)
            with col1:
                industry_analysis = df.groupby('What is your current occupation')['Lead Score'].mean().sort_values(ascending=False).head(10)
                if not industry_analysis.empty:
                    fig = px.bar(industry_analysis, y=industry_analysis.index, x='Lead Score', orientation='h', title='Top 10 Occupations by Avg. Lead Score', template="plotly_dark", color_discrete_sequence=[POWER_BI_STYLE_LAYOUT['hoverlabel']['bordercolor']])
                    bar_layout_args = {**POWER_BI_STYLE_LAYOUT}
                    bar_layout_args['yaxis'] = {**bar_layout_args['yaxis'], 'categoryorder': 'total ascending', 'title': None}
                    bar_layout_args['xaxis'] = {**bar_layout_args['xaxis'], 'title': "Average Lead Score"}
                    fig.update_layout(**bar_layout_args, hovermode='y unified')
                    st.plotly_chart(fig, use_container_width=True, theme="streamlit")
            with col2:
                country_analysis = df.groupby('Country')['Lead Score'].mean().sort_values(ascending=False).head(10)
                if not country_analysis.empty:
                    fig = px.bar(country_analysis, y=country_analysis.index, x='Lead Score', orientation='h', title='Top 10 Countries by Avg. Lead Score', template="plotly_dark", color_discrete_sequence=[POWER_BI_STYLE_LAYOUT['hoverlabel']['bordercolor']])
                    bar_layout_args = {**POWER_BI_STYLE_LAYOUT}
                    bar_layout_args['yaxis'] = {**bar_layout_args['yaxis'], 'categoryorder': 'total ascending', 'title': None}
                    bar_layout_args['xaxis'] = {**bar_layout_args['xaxis'], 'title': "Average Lead Score"}
                    fig.update_layout(**bar_layout_args, hovermode='y unified')
                    st.plotly_chart(fig, use_container_width=True, theme="streamlit")

        with st.container(border=True):
            st.subheader("Lead Activity Heatmap")
            try:
                # Check for sufficient diversity to generate a heatmap
                has_country_diversity = df['Country'].nunique() > 1
                has_occupation_diversity = df['What is your current occupation'].nunique() > 1

                if has_country_diversity and has_occupation_diversity:
                    # Generate the heatmap as normal
                    heatmap_data = df.pivot_table(index='Country', columns='What is your current occupation', values='Lead Score', aggfunc='mean').fillna(0)
                    fig = px.imshow(heatmap_data, text_auto=".0f", aspect="auto", title="Heatmap of Average Lead Score by Country and Occupation", template="plotly_dark", color_continuous_scale="Blues")
                    fig.update_layout(**POWER_BI_STYLE_LAYOUT, hovermode='closest', height=600)
                    st.plotly_chart(fig, use_container_width=True, theme="streamlit")
                else:
                    # Display the professional fallback
                    st.info("Dataset does not contain enough Country and Occupation diversity to generate a meaningful heatmap. Displaying Lead Score Distribution as a fallback.")

                    # Generate a fallback visualization (Lead Score Distribution)
                    fig_fallback = px.histogram(df, x="Lead Score", nbins=30, title="Fallback: Lead Score Distribution", template="plotly_dark")
                    fig_fallback.update_layout(**POWER_BI_STYLE_LAYOUT, hovermode='x')
                    st.plotly_chart(fig_fallback, use_container_width=True, theme="streamlit")

            except Exception as e:
                logging.error(f"Error generating heatmap or fallback chart: {e}", exc_info=True)
                st.error("An unexpected error occurred while trying to render this chart.")

    except Exception as e:
        st.error(f"An error occurred during the deep dive analysis: {e}")
        logging.error(f"Deep dive tab error: {e}", exc_info=True)

def display_forecast_section(df: pd.DataFrame):
    """Renders the Revenue & Forecast tab, handling potential data errors gracefully."""
    st.subheader("Revenue Trend & Forecast")
    with st.container(border=True):
        try:
            if 'Created Date' not in df.columns:
                st.warning("Forecast cannot be generated because the uploaded dataset does not contain a 'Created Date' column.")
                return

            if 'Expected Revenue' not in df.columns:
                st.warning("Forecast cannot be generated because the 'Expected Revenue' column is missing.")
                return

            df_forecast = df.copy()
            df_forecast["Created Date"] = pd.to_datetime(df_forecast["Created Date"], errors="coerce")
            df_forecast.dropna(subset=["Created Date"], inplace=True)

            if df_forecast.empty:
                st.warning("No valid dates available for forecasting.")
                return

            revenue_trend = df_forecast.set_index('Created Date').resample('W')['Expected Revenue'].sum().reset_index()

            if revenue_trend.empty:
                st.warning("Not enough data to generate a weekly trend forecast.")
                return

            fig = px.area(revenue_trend, x='Created Date', y='Expected Revenue', title='Weekly Expected Revenue Trend', template='plotly_dark', labels={"Expected Revenue": "Est. Revenue"})
            fig.update_layout(**POWER_BI_STYLE_LAYOUT, hovermode='x unified')
            fig.update_traces(line_color=f"rgb({int('3B', 16)}, {int('82', 16)}, {int('F6', 16)})", fillcolor=f"rgba({int('3B', 16)}, {int('82', 16)}, {int('F6', 16)}, 0.2)")

            # Simple Linear Forecast
            if len(revenue_trend) > 1:
                from sklearn.linear_model import LinearRegression
                import plotly.graph_objects as go
                
                revenue_trend['time'] = np.arange(len(revenue_trend.index))
                X = revenue_trend[['time']]
                y = revenue_trend['Expected Revenue']
                
                model = LinearRegression()
                model.fit(X, y)
                
                future_time = np.arange(len(revenue_trend), len(revenue_trend) + 4)
                future_dates = pd.date_range(start=revenue_trend['Created Date'].max(), periods=5, freq='W')[1:]
                forecast = model.predict(future_time.reshape(-1, 1))

                fig.add_trace(go.Scatter(x=future_dates, y=forecast, mode='lines', name='Forecast', line=dict(dash='dash', color='rgba(255,255,255,0.7)')))
            
            st.plotly_chart(fig, use_container_width=True, theme="streamlit")

        except Exception as e:
            st.error(f"Forecast Error: {e}")
            logging.exception(e)

def display_shap_section(df: pd.DataFrame, artifacts: Dict[str, Any]):
    """
    Displays an interactive SHAP explanation for a selected lead.
    This function correctly preprocesses a single data row using the trained
    pipeline before passing it to the SHAP explainer.
    """
    try:
        st.subheader("Explainable AI: Lead Score Analysis")

        if df.empty or 'Prospect ID' not in df.columns:
            st.warning("No leads available to analyze.")
            return

        selected_lead_id = st.selectbox("Select a lead to analyze:", df['Prospect ID'], key="shap_lead_selector")
        if not selected_lead_id:
            return

        # 1. Get the single row of data for the selected lead
        selected_lead_row = df[df['Prospect ID'] == selected_lead_id].iloc[[0]]
        if selected_lead_row.empty:
            st.error(f"Could not find lead with ID: {selected_lead_id}")
            return

        model_pipeline = artifacts["model"]
        explainer = artifacts["explainer"]
        transformed_feature_names = artifacts["columns"]

        # 2. Isolate only the original feature columns the model was trained on.
        # We get this directly from the trained pipeline for robustness, preventing
        # output columns (like 'Lead Score') from being passed to the preprocessor.
        try:
            original_feature_names = model_pipeline.feature_names_in_
            original_features_df = selected_lead_row[original_feature_names]
        except (AttributeError, KeyError) as e:
            st.warning(f"Could not prepare data for SHAP analysis. Error selecting features: {e}")
            return

        # 3. Use the pipeline's preprocessor to transform the data into the numeric
        # format that the SHAP explainer expects.
        try:
            preprocessor = model_pipeline.named_steps['preprocessor']
            transformed_lead_data = preprocessor.transform(original_features_df)
        except Exception as e:
            st.warning(f"Failed to preprocess data for SHAP analysis. Error: {e}")
            logging.error(f"SHAP preprocessing failed: {e}", exc_info=True)
            return

        # 4. Calculate SHAP values and assign the correct feature names for plotting.
        shap_values = explainer(transformed_lead_data)
        shap_values.feature_names = transformed_feature_names

        with st.container(border=True):
            col1, col2 = st.columns([2, 1])
            
            # Set Matplotlib style for dark theme
            rc_params = {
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
                "ytick.labelsize":   11,
            }

            with col1:
                with plt.rc_context(rc_params):
                    fig, ax = plt.subplots(figsize=(8, 8))
                    st.markdown(f"**SHAP Analysis for {selected_lead_id}**")
                    shap.plots.waterfall(shap_values[0], max_display=12, show=False)
                    ax = plt.gca()
                    ax.grid(False)
                    ax.set_xlabel("Impact on model output (SHAP value)", fontsize=11)
                    ax.tick_params(axis='y', length=0)
                    ax.spines['left'].set_visible(False)
                    ax.spines['bottom'].set_color((1.0, 1.0, 1.0, 0.2))
                    plt.tight_layout()
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

            with col2:
                shap_df = pd.DataFrame({
                    'feature': shap_values.feature_names,
                    'shap_value': shap_values.values[0]
                }).sort_values('shap_value', key=abs, ascending=False)

                st.markdown("##### Key Score Drivers")

                top_positive = shap_df[shap_df['shap_value'] > 0].iloc[0] if not shap_df[shap_df['shap_value'] > 0].empty else None
                top_negative = shap_df[shap_df['shap_value'] < 0].iloc[0] if not shap_df[shap_df['shap_value'] < 0].empty else None

                if top_positive is not None:
                    st.success(f"**Top Positive Driver:** {str(top_positive['feature']).replace('_', ' = ').title()}")

                if top_negative is not None:
                    st.error(f"**Top Negative Driver:** {str(top_negative['feature']).replace('_', ' = ').title()}")

    except Exception as e:
        st.error(f"Could not generate SHAP explanation: {e}")
        logging.error(f"SHAP explanation error: {e}", exc_info=True)

def display_footer():
    """Displays the custom footer."""
    st.markdown("""
    <div class="footer">
        <div class="footer-section">
            <p class="footer-brand">SR Analytics</p>
            <p class="footer-desc">AI Powered Lead Intelligence Platform</p>
        </div>
        <div class="footer-section">
            <p class="footer-title">Developed By</p>
            <p>Selva Rahul | SKCET</p>
        </div>
        <div class="footer-section">
            <p class="footer-title">Powered By</p>
            <p>Groq | LangGraph | Scikit-Learn | Streamlit</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

# --- 5. Main Application Body -------------------------------------------------

def display_chatbot_interface():
    """Renders the enhanced AI Sales Assistant chatbot interface."""
    from datetime import datetime

    # --- UI for Chat Controls ---
    col1, col2 = st.columns([5, 1])
    st.subheader("AI Sales Assistant")

    # --- Chat History Container ---
    chat_container = st.container(height=600, border=False)

    # Initialize chat history
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {"role": "assistant", "content": "Hi! I'm your AI Sales Assistant. How can I help you with your leads today?", "timestamp": datetime.now().strftime("%H:%M")}
        ]

    # --- Input Handling (from text input or suggestion buttons) ---
    # This logic runs first to capture input and immediately rerun, making the UI feel responsive.
    def set_user_prompt(text):
        st.session_state.user_prompt = text

    # Check for suggestion button click
    if 'user_prompt' in st.session_state and st.session_state.user_prompt:
        prompt = st.session_state.user_prompt
        st.session_state.user_prompt = None  # Consume the prompt
        st.session_state.chat_messages.append({"role": "user", "content": prompt, "timestamp": datetime.now().strftime("%H:%M")})
        st.rerun()

    # User input handling
    if prompt := st.chat_input("Ask your AI assistant..."):
        st.session_state.chat_messages.append({"role": "user", "content": prompt, "timestamp": datetime.now().strftime("%H:%M")})
        st.rerun()

    # --- Display conversation and generate responses ---
    with chat_container:
        bot_avatar = svg_to_data_uri(ICONS['bot'])
        user_avatar = svg_to_data_uri(ICONS['user'])
        # Display chat messages from history
        for message in st.session_state.chat_messages:
            avatar_icon = bot_avatar if message["role"] == "assistant" else user_avatar
            with st.chat_message(message["role"], avatar=avatar_icon):
                st.markdown(message["content"])
                if "data" in message and message["data"] is not None:
                    response_type = message.get("type")
                    if response_type in ["dataframe", "json_recommendations"]:
                        st.dataframe(pd.DataFrame(message["data"]))
                    elif response_type == "dict":
                        st.json(message["data"])
                    elif response_type == "chart" and message["data"] is not None:
                        st.pyplot(message["data"])
                
                if "timestamp" in message:
                    st.markdown(f"<div class='chat-timestamp'>{message['timestamp']}</div>", unsafe_allow_html=True)

        # Generate and display AI response if the last message is from the user
        if st.session_state.chat_messages[-1]["role"] == "user":
            with st.chat_message("assistant", avatar=bot_avatar):
                with st.spinner("Thinking..."):
                    user_prompt = st.session_state.chat_messages[-1]["content"]
                    history = [
                        HumanMessage(content=msg["content"]) if msg["role"] == "user"
                        else AIMessage(content=str(msg.get("content", "")))
                        for msg in st.session_state.chat_messages[:-1]
                    ]
                    initial_state = {
                        "user_question": user_prompt, "uploaded_dataframe": st.session_state.results_df,
                        "conversation_history": history, "artifacts": load_artifacts(), "selected_agent": "",
                        "intermediate_result": {}, "final_response": "", "charts": None,
                        "lead_id": None, "filters": None, "report_type": None,
                    }
                    final_state = run_graph(initial_state)

                result = final_state.get("intermediate_result", {})
                response_message = result.get("message", "I'm sorry, I couldn't process that request.")
                response_data = result.get("data")
                response_type = result.get("type", "message")

                content_to_display = response_message
                if response_type == "report":
                    content_to_display = f"**{response_data['title']}**\n\n" + response_data["ai_summary"]
                    st.session_state.export_report_data = response_data
                elif response_type == "markdown":
                    content_to_display = response_data
                
                st.write_stream(stream_text_response(content_to_display))

                if response_type == "report":
                    st.info("The full report has been generated. You can view and download it from the '🗂️ Export Center' tab.")
                    response_data["markdown_for_history"] = response_data["markdown"]
                elif response_data is not None and response_type not in ["markdown", "message"]:
                    if response_type in ["dataframe", "json_recommendations"]: st.dataframe(pd.DataFrame(response_data))
                    elif response_type == "dict": st.json(response_data)
                    elif response_type == "chart": st.pyplot(response_data)

                final_content_for_history = content_to_display
                if response_type == "report": final_content_for_history = response_data["markdown_for_history"]

                assistant_timestamp = datetime.now().strftime("%H:%M")
                st.session_state.chat_messages.append({
                    "role": "assistant", "content": final_content_for_history, "data": response_data, 
                    "type": response_type, "timestamp": assistant_timestamp
                })
                st.markdown(f"<div class='chat-timestamp'>{assistant_timestamp}</div>", unsafe_allow_html=True)

    # --- Suggested Questions (displayed at the start of a conversation) ---
    if len(st.session_state.chat_messages) <= 1:
        st.markdown("<div class='suggestions-container'>", unsafe_allow_html=True)
        suggestions = ["List my top 5 hot leads", "Why is Lead_123 a good prospect?", "Generate a full business report"]
        cols = st.columns(len(suggestions))
        for i, suggestion in enumerate(suggestions):
            cols[i].button(suggestion, on_click=set_user_prompt, args=[suggestion], use_container_width=True, key=f"sug_{i}")
        st.markdown("</div>", unsafe_allow_html=True)

def main():
    """Main function to run the Streamlit application."""
    artifacts = load_artifacts()
    if not artifacts:
        st.error("Application is not configured. Please contact the system administrator.")
        return

    # --- Main Dashboard Application ---
    st.markdown("""
    <style>
    :root {
        --primary-color: #3B82F6;
        --success-color: #10B981;
        --warning-color: #F59E0B;
        --danger-color: #EF4444;
        --background-color: #0F172A;
        --card-color: #1E293B;
        --border-color: rgba(255, 255, 255, 0.08);
        --text-color: #F8FAFC;
        --secondary-text-color: #94A3B8;
        --input-bg-color: #283447;
        --hover-bg-color: rgba(255, 255, 255, 0.05);
        --active-bg-color: rgba(255, 255, 255, 0.08);
        --border-radius: 12px;
        --shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1);
        --shadow-lg: 0 10px 15px -3px rgb(0 0 0 / 0.1), 0 4px 6px -4px rgb(0 0 0 / 0.1);
    }

    /* --- Global & Typography --- */
    .stApp { 
        background-color: var(--background-color); 
        font-family: 'Inter', 'Segoe UI', Arial, sans-serif;
    }
    /* Subtle background pattern */
    .stApp::before {
        content: '';
        position: fixed;
        top: 0; left: 0; right: 0; bottom: 0;
        background-image: radial-gradient(circle at 1px 1px, rgba(255,255,255,0.04) 1px, transparent 0);
        background-size: 24px 24px;
        z-index: -1;
    }
    .main .block-container { padding: 0 2rem 2rem 2rem; }
    h1, h2, h3, h4, h5, h6 { color: var(--text-color); font-weight: 600; }
    p, li, .st-emotion-cache-1qg05j4, .st-emotion-cache-1b0udgb { color: var(--secondary-text-color); }
    .secondary-text { color: var(--secondary-text-color); font-size: 14px; margin-bottom: 1rem; }

    /* --- New Header Design --- */
    .header-container-new {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 30px 2rem;
        gap: 80px;
        border-bottom: 1px solid var(--border-color);
        margin: -1rem -2rem 1.5rem -2rem;
        background-color: var(--background-color);
    }
    .header-left { flex-shrink: 0; }
    .brand-title-new {
        font-size: 18px;
        font-weight: 700;
        letter-spacing: 0.5px;
        color: #4F8CFF;
        margin: 0 0 8px 0;
    }
    .main-title-new {
        font-size: 44px;
        font-weight: 800;
        line-height: 1.15;
        color: white;
        margin: 0;
    }
    .sub-title-new {
        font-size: 18px;
        font-weight: 400;
        color: #9CA3AF;
        margin: 8px 0 0 0;
    }
    .header-right { flex-shrink: 0; }
    .status-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 16px;
    }
    .status-card-new {
        width: 160px;
        height: 70px;
        border-radius: 14px;
        background: #1B2435;
        border: 1px solid rgba(255,255,255,.08);
        padding: 12px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .status-label {
        font-size: 12px;
        color: #8B95A7;
        margin-bottom: 4px;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    .status-value {
        font-size: 18px;
        font-weight: 700;
        color: white;
    }

    /* --- Sidebar --- */
    [data-testid="stSidebar"] {
        background-color: var(--background-color); /* Match app background for integrated feel */
        border-right: 1px solid var(--border-color);
    }
    .st-emotion-cache-16txtl3 { /* Main sidebar container div */
        padding: 1.5rem 1rem;
    }
    [data-testid="stSidebar"] h5 {
        color: var(--secondary-text-color);
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.75rem;
    }
    .sidebar-divider {
        margin: 1.5rem 0;
        border: none;
        border-top: 1px solid var(--border-color);
    }
    /* Professional Upload Box */
    [data-testid="stFileUploader"] {
        border: 2px dashed var(--border-color);
        background-color: rgba(255, 255, 255, 0.02);
        border-radius: var(--border-radius);
        padding: 1.25rem 1rem;
        text-align: center;
        transition: all 0.2s ease;
    }
    [data-testid="stFileUploader"]:hover {
        background-color: rgba(59, 130, 246, 0.05);
        border-color: var(--primary-color);
    }
    [data-testid="stFileUploader"] p {
        color: var(--secondary-text-color);
        font-size: 0.9rem;
    }
    /* Status Cards */
    .sidebar-status-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.75rem;
    }
    .status-card {
        background-color: var(--card-color);
        border: 1px solid var(--border-color);
        border-radius: 8px; /* Smaller radius for small cards */
        padding: 0.75rem;
        transition: border-color 0.2s ease;
    }
    .status-card-value { font-size: 0.9rem; font-weight: 600; color: var(--text-color); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

    /* --- KPI Cards (Salesforce Style) --- */
    .kpi-card {
        background-color: var(--card-color);
        border-radius: var(--border-radius);
        padding: 1rem;
        box-shadow: var(--shadow);
        transition: all 0.2s ease-in-out;
        border: 1px solid var(--border-color);
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }    
    .kpi-card-new {
        background-color: var(--card-color);
        border-radius: var(--border-radius);
        padding: 1.25rem;
        box-shadow: var(--shadow);
        transition: all 0.2s ease-in-out;
        border: 1px solid var(--border-color);
        height: 100%;
    }
    .kpi-card-new:hover {
        transform: translateY(-4px);
        box-shadow: var(--shadow-lg);
        border-color: var(--primary-color);
    }
    .kpi-icon-new { margin-bottom: 0.75rem; }
    .kpi-title-new { font-size: 0.9rem; color: var(--secondary-text-color); margin-bottom: 0.25rem; }
    .kpi-value-new { font-size: 2rem; font-weight: 600; color: var(--text-color); line-height: 1; margin-bottom: 0.75rem;}
    .kpi-trend-container { font-size: 0.8rem; color: var(--secondary-text-color); }
    .kpi-trend { font-weight: 600; }

    /* --- Tabs (Pill/Segmented Control Style) --- */
    div[data-testid="stTabs"] > div:first-child {
        background-color: #283447; /* Slightly darker than card for contrast */
        border-radius: 10px;
        padding: 4px;
        display: inline-flex;
        margin-bottom: 1.5rem;
    }
    div[data-testid="stTabs"] button {
        color: var(--secondary-text-color);
        padding: 0.6rem 1.25rem;
        border-radius: 8px;
        margin: 0;
        background: transparent;
        border: none;
        transition: all 0.2s ease-in-out;
        font-weight: 500;
    }
    div[data-testid="stTabs"] button:hover:not([aria-selected="true"]), div[data-testid="stTabs"] button:focus {
        background-color: var(--hover-bg-color);
        color: var(--text-color);
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        background-color: var(--primary-color);
        color: var(--text-color);
        font-weight: 600;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1), 0 1px 2px rgba(0,0,0,0.2);
    }

    /* --- Chat Interface (ChatGPT Style) --- */
    /* Main container for chat history */
    div[data-testid="stVerticalBlock"] > div[style*="height"] > div[data-testid="stVerticalBlock"] {
        background-color: var(--card-color);
        border-radius: var(--border-radius);
        padding: 1rem;
        border: 1px solid var(--border-color);
    }
    /* User message bubble */
    div[data-testid="stChatMessage"]:has(span[data-testid="chat-avatar-user"]) {
        display: flex;
        flex-direction: row-reverse;
    }
    div[data-testid="stChatMessage"]:has(span[data-testid="chat-avatar-user"]) .st-emotion-cache-4oy321 {
        background-color: var(--primary-color);
        border-bottom-right-radius: 2px;
    }
    /* Assistant message bubble */
    div[data-testid="stChatMessage"]:has(span[data-testid="chat-avatar-assistant"]) .st-emotion-cache-4oy321 {
        background-color: #283447; /* Slightly different from card bg */
        border-bottom-left-radius: 2px;
    }
    /* Chat input box */
    div[data-testid="stChatInput"] { background-color: transparent; border: none; }
    div[data-testid="stChatInput"] > div {
        background-color: var(--card-color);
        border: 1px solid var(--border-color);
        border-radius: var(--border-radius);
    }

    /* --- General Content Cards (for st.container(border=True)) --- */
    div[data-testid="stVerticalBlock"] div[data-testid="stContainer"] { background-color: var(--card-color); border-radius: var(--border-radius); padding: 1.5rem; border: 1px solid var(--border-color); transition: all 0.2s ease-in-out; margin-bottom: 1.5rem; }
    div[data-testid="stVerticalBlock"] div[data-testid="stContainer"]:hover { border-color: rgba(59, 130, 246, 0.5); }

    /* --- Footer --- */
    .footer { margin-top: 4rem; padding: 2rem 1rem; background-color: var(--background-color); border-top: 1px solid var(--border-color); display: flex; justify-content: space-around; text-align: center; flex-wrap: wrap; gap: 1rem; }
    .footer-section { flex: 1; min-width: 200px; }
    .footer-brand { font-size: 1.1rem; font-weight: bold; color: var(--text-color); margin: 0; }
    .footer-desc { font-size: 0.9rem; color: var(--secondary-text-color); margin: 0.25rem 0; }
    .footer-title { font-weight: bold; color: var(--text-color); margin-bottom: 0.5rem; }
    .footer p { margin: 0.25rem 0; font-size: 0.85rem; color: var(--secondary-text-color); }

    /* --- Export Center Cards --- */
    .export-card {
        background-color: var(--card-color);
        border: 1px solid var(--border-color);
        border-radius: var(--border-radius);
        padding: 1.25rem;
        text-align: center;
        height: 100%;
        display: flex;
        flex-direction: column;
        transition: all 0.2s ease;
    }
    .export-card:hover { border-color: var(--primary-color); background-color: var(--hover-bg-color); }
    .export-card svg { width: 28px; height: 28px; stroke: var(--primary-color); margin-bottom: 1rem; }
    .export-card h5 { margin-bottom: 0.5rem; font-size: 1rem; }
    .export-card p { font-size: 0.85rem; color: var(--secondary-text-color); flex-grow: 1; margin-bottom: 1.5rem; }
    .export-card .stButton { margin-top: auto; }

    /* --- Empty State --- */
    .empty-state { text-align: center; padding: 4rem 2rem; background-color: var(--card-color); border-radius: var(--border-radius); border: 1px solid var(--border-color); }
    .empty-state h2 { color: var(--text-color); }
    .empty-state p { color: var(--secondary-text-color); max-width: 600px; margin: 0.5rem auto; }

    /* --- Icon Styling --- */
    .kpi-icon svg {
        width: 24px;
        height: 24px;
        stroke: var(--text-color);
    }
    .status-item .status-icon {
        display: inline-block;
        width: 16px;
        height: 16px;
        vertical-align: -3px;
        margin-right: 6px;
    }
    .status-item .status-icon svg {
        width: 100%;
        height: 100%;
        stroke: var(--secondary-text-color);
    }
    .status-item .status-icon.online svg {
        fill: var(--success-color);
        stroke: var(--success-color);
    }
    .status-card-icon {
        margin-bottom: 0.5rem;
    }
    .status-card-icon svg {
        width: 24px;
        height: 24px;
        stroke: var(--secondary-text-color);
    }
    .kpi-icon-new svg { width: 28px; height: 28px; stroke: var(--primary-color); }
    .status-card-icon svg {
        width: 24px;
        height: 24px;
        stroke: var(--secondary-text-color);
    }
    .empty-state-icon { margin-bottom: 1rem; }
    .empty-state-icon svg { width: 48px; height: 48px; stroke: var(--primary-color); stroke-width: 1.5; }
    </style>
    <style>
    /* --- Streamlit Component Overrides --- */

    /* Buttons */
    [data-testid="stButton"] button {
        background-color: var(--card-color);
        border: 1px solid var(--border-color);
        color: var(--secondary-text-color);
        font-weight: 600;
        transition: all 0.2s ease;
        border-radius: 8px;
    }
    [data-testid="stButton"] button:hover {
        border-color: var(--primary-color);
        color: var(--text-color);
        background-color: var(--hover-bg-color);
    }
    [data-testid="stButton"] button:focus {
        box-shadow: 0 0 0 2px var(--background-color), 0 0 0 4px var(--primary-color);
        border-color: var(--primary-color);
        color: var(--text-color);
    }
    [data-testid="stDownloadButton"] button {
        background-color: var(--primary-color);
        color: white;
        border: 1px solid var(--primary-color);
    }
    [data-testid="stDownloadButton"] button:hover {
        filter: brightness(1.1);
    }

    /* Inputs */
    [data-testid="stNumberInput"] input, [data-testid="stSelectbox"] > div {
        background-color: var(--input-bg-color);
        border: 1px solid var(--border-color);
        border-radius: 8px;
        color: var(--text-color);
    }
    [data-testid="stNumberInput"] input:focus, [data-testid="stSelectbox"] > div:focus-within {
        border-color: var(--primary-color);
        box-shadow: 0 0 0 2px var(--background-color), 0 0 0 4px var(--primary-color);
    }
    div[data-testid="stChatInput"] textarea { background-color: transparent; color: var(--text-color); }

    /* Alerts (Success, Error, etc.) */
    [data-testid="stAlert"] {
        border-radius: var(--border-radius);
        border: 1px solid;
        padding: 1rem 1.25rem;
    }
    [data-testid="stAlert"][data-baseweb="notification-positive"] {
        background-color: rgba(16, 185, 129, 0.1);
        border-color: var(--success-color);
        color: var(--success-color);
    }
    [data-testid="stAlert"][data-baseweb="notification-negative"] {
        background-color: rgba(239, 68, 68, 0.1);
        border-color: var(--danger-color);
        color: var(--danger-color);
    }
    [data-testid="stAlert"][data-baseweb="notification-warning"] {
        background-color: rgba(245, 158, 11, 0.1);
        border-color: var(--warning-color);
        color: var(--warning-color);
    }
    [data-testid="stAlert"][data-baseweb="notification-info"] {
        background-color: rgba(59, 130, 246, 0.1);
        border-color: var(--primary-color);
        color: var(--primary-color);
    }
    </style>
    <style>
    /* --- Dataframe Improvements --- */
    [data-testid="stDataFrame"] {
        border: 1px solid var(--border-color);
        border-radius: var(--border-radius);
        overflow: hidden; /* Ensures children respect the border radius */
    }
    /* Sticky Header */
    [data-testid="stDataFrame"] thead th {
        background-color: #283447; /* Slightly different from card for emphasis */
        color: var(--text-color);
        font-weight: 600;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        padding: 1rem 0.75rem;
        border-bottom: 2px solid var(--border-color);
        text-align: left;
        position: sticky;
        top: 0;
        z-index: 1;
    }
    /* Alternating Row Colors & Hover */
    [data-testid="stDataFrame"] tbody tr {
        transition: background-color 0.2s ease;
        border-bottom: 1px solid var(--border-color);
    }
    [data-testid="stDataFrame"] tbody tr:last-child {
        border-bottom: none;
    }
    [data-testid="stDataFrame"] tbody tr:nth-child(even) {
        background-color: rgba(255, 255, 255, 0.02);
    }
    [data-testid="stDataFrame"] tbody tr:hover {
        background-color: rgba(59, 130, 246, 0.1); /* Use primary color with alpha */
    }
    /* Cell Styling */
    [data-testid="stDataFrame"] tbody td {
        padding: 0.75rem;
        color: var(--secondary-text-color);
        vertical-align: middle;
    }
    /* Make first column (ID) slightly bolder */
    [data-testid="stDataFrame"] tbody td:first-child {
        color: var(--text-color);
        font-weight: 500;
    }

    /* --- Chat Bubble Overrides --- */
    .st-emotion-cache-4oy321 {
        font-size: 1rem;
        padding: 0.75rem 1.25rem;
        border-radius: var(--border-radius);
        color: var(--text-color);
        max-width: 85%;
        width: fit-content;
    }
    .chat-timestamp {
        font-size: 11px;
        color: var(--secondary-text-color);
        margin-top: 0.25rem;
        opacity: 0.7;
    }
    div[data-testid="stChatMessage"]:has(span[data-testid="chat-avatar-user"]) .chat-timestamp { text-align: right; padding-right: 10px; }
    div[data-testid="stChatMessage"]:has(span[data-testid="chat-avatar-assistant"]) .chat-timestamp { text-align: left; padding-left: 10px; }
    </style>
    """, unsafe_allow_html=True)

    # --- Header ---
    display_header(st.session_state.get('results_df'))

    # --- Sidebar for Upload and Configuration ---
    with st.sidebar:
        st.markdown("<h5>Configuration</h5>", unsafe_allow_html=True)
        avg_deal_size = st.number_input("Average Deal Size ($)", min_value=100, value=5000, step=100)

        st.markdown("<hr class='sidebar-divider'>", unsafe_allow_html=True)
        st.markdown("<h5>Upload Leads</h5>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Upload a CSV file containing your lead data.", type="csv", label_visibility="collapsed")

        if 'results_df' in st.session_state:
            df = st.session_state.results_df
            st.markdown("<hr class='sidebar-divider'>", unsafe_allow_html=True)
            st.markdown("<h5>Dataset Status</h5>", unsafe_allow_html=True)
            st.markdown(f"""
            <div class="sidebar-status-grid">
                <div class="status-card">
                    <div class="status-card-icon">{ICONS['file-text']}</div>
                    <span class="status-card-label">Filename</span>
                    <span class="status-card-value" title="{st.session_state.get('uploaded_filename', 'N/A')}">{st.session_state.get('uploaded_filename', 'N/A')}</span>
                </div>
                <div class="status-card">
                    <div class="status-card-icon">{ICONS['hash']}</div>
                    <span class="status-card-label">Rows</span>
                    <span class="status-card-value">{df.shape[0]:,}</span>
                </div>
                <div class="status-card">
                    <div class="status-card-icon">{ICONS['bar-chart-2']}</div>
                    <span class="status-card-label">Columns</span>
                    <span class="status-card-value">{df.shape[1]}</span>
                </div>
                <div class="status-card">
                    <div class="status-card-icon">{ICONS['check-circle-2']}</div>
                    <span class="status-card-label">Scored</span>
                    <span class="status-card-value">Complete</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<hr class='sidebar-divider'>", unsafe_allow_html=True)
            st.markdown("<h5>Controls</h5>", unsafe_allow_html=True)
            if st.button("Clear Chat History", use_container_width=True):
                st.session_state.chat_messages = []
                if 'user_prompt' in st.session_state:
                    del st.session_state['user_prompt']
                st.rerun()

    # --- Main Panel Logic ---
    if uploaded_file:
        # Process a new file upload and store the results in session_state
        if 'results_df' not in st.session_state or st.session_state.get('uploaded_filename') != uploaded_file.name:
            try:
                user_df = pd.read_csv(uploaded_file)
                is_valid, missing_cols = validate_dataframe(user_df)

                if not is_valid:
                    st.error(f"**File Error:** The uploaded CSV is missing required columns. Please add the following and re-upload:")
                    st.warning(f"`{', '.join(missing_cols)}`")
                    if 'results_df' in st.session_state: del st.session_state.results_df
                else:
                    progress_text = "Scoring leads and generating insights..."
                    bar = st.progress(0, text=progress_text)
                    for percent_complete in range(100):
                        time.sleep(0.01)
                        bar.progress(percent_complete + 1, text=progress_text)
                        # This is the new, correct logic
                        results_df = run_prediction_pipeline(user_df, artifacts, avg_deal_size)

                        # Add proxy date for trend analysis if not present
                        if 'Created Date' not in results_df.columns:
                            today = pd.to_datetime('today').date()
                            days_to_subtract = np.random.randint(0, 90, size=len(results_df))
                            results_df['Created Date'] = [today - pd.to_timedelta(d, unit='d') for d in days_to_subtract]

                        # Save for export center
                        st.session_state.processed_df = user_df

                        # Store results in session state
                        st.session_state.results_df = results_df
                        st.session_state.uploaded_filename = uploaded_file.name

                        # Reset chat and other states when a new file is uploaded
                        if 'chat_messages' in st.session_state: del st.session_state.chat_messages
                        if 'export_report_data' in st.session_state: del st.session_state.export_report_data

                    bar.empty()
                    st.success("Lead Scoring Completed Successfully!")

            except Exception as e:
                st.error(f"An error occurred while processing the file: {e}")
                logging.error(f"File processing error: {e}")
                if 'results_df' in st.session_state: del st.session_state.results_df

    # Display content if data is already processed and in session_state
    if 'results_df' in st.session_state:
        # --- Main Page Layout (Single Scrolling Page) ---
        
        # Navigation Tabs (for quick scrolling, not for hiding content)
        # This is a conceptual navigation, not a functional tab group.
        # For a true single-page app, we'd use anchors, but Streamlit doesn't support them well.
        # We will use tabs for sectioning as it's the closest Streamlit equivalent.
        
        tab_names = ["Overview", "Performance", "Explainable AI", "Forecast", "AI Assistant", "Export Center"]
        selected_tab = st.radio("Navigation", tab_names, horizontal=True, label_visibility="collapsed")

        # Display KPIs above all sections
        display_kpi_cards(st.session_state.results_df)
        st.markdown("<hr class='sidebar-divider' style='margin: 2rem 0;'>", unsafe_allow_html=True)

        # Display content based on "tab" selection
        if selected_tab == "Overview":
            display_overview_section(st.session_state.results_df)
        elif selected_tab == "Performance":
            display_performance_section(st.session_state.results_df, artifacts)
        elif selected_tab == "Explainable AI":
            display_shap_section(st.session_state.results_df, artifacts)
        elif selected_tab == "Forecast":
            display_forecast_section(st.session_state.results_df)
        elif selected_tab == "AI Assistant":
            display_chatbot_interface()
        elif selected_tab == "Export Center":
            display_export_center()

        display_footer()

    else:
        # Initial welcome screen when no file is uploaded
        st.markdown("""
        <div class="empty-state">
            <div class="empty-state-icon">{ICONS['upload-cloud']}</div>
            <h2>Welcome to the AI Lead Intelligence Platform</h2>
            <p>Unlock actionable insights from your sales data. To begin, please upload your leads dataset in CSV format using the sidebar on the left.</p>
            <br>
            <p>Ensure your file contains the required columns for accurate scoring.</p>
        </div>
        """, unsafe_allow_html=True)
        display_footer()

if __name__ == "__main__":
    main()
