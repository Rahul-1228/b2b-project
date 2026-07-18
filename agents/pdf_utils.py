"""
pdf_utils.py
AI-Powered B2B Lead Scoring and Sales Intelligence System

This module provides utility functions for creating PDF reports from text content.
It is designed to be Unicode-safe for use with the fpdf2 library by cleaning
and replacing unsupported characters before rendering. It is compatible with
Python 3.8+ and the latest version of fpdf2.
"""

import io
import logging
from typing import Dict

try:
    from fpdf import FPDF
except ImportError:
    # This allows the application to run, but PDF features will be disabled.
    # The dashboard will handle this gracefully by catching the ImportError.
    FPDF = None

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- 1. Constants and Mappings ---

# Dictionary for replacing common Unicode/emoji characters with PDF-friendly text.
# fpdf2's standard fonts (e.g., Arial, Courier) have limited character support.
# This mapping ensures the PDF generation does not fail on common dashboard icons
# by replacing them with descriptive text.
REPLACEMENT_MAP: Dict[str, str] = {
    "🔥": "[HOT]",
    "📈": "[TREND]",
    "📉": "[DROP]",
    "✉️": "[EMAIL]",
    "🧊": "[COLD]",
    "🚀": "[APP]",
    "⚙️": "[CONFIG]",
    "📤": "[UPLOAD]",
    "🗂️": "[EXPORT]",
    "🤖": "[AI]",
    "👤": "[USER]",
    "📥": "[DOWNLOAD]",
    "💹": "[FORECAST]",
    "📊": "[CHART]",
    "✅": "[OK]",
    "❌": "[NO]",
    "⭐": "*",
    "•": "-",
    "🟢": "[HIGH]",
    "🟡": "[MEDIUM]",
    "🔴": "[LOW]",
    "💰": "$",
}

# --- 2. Helper Functions ---

def clean_pdf_text(text: str) -> str:
    """
    Cleans a string to make it safe for PDF generation with standard fonts.

    This function performs two main actions:
    1. Replaces known unsupported emojis and symbols with text representations
       from the REPLACEMENT_MAP.
    2. Removes any remaining characters that cannot be encoded in 'latin-1',
       which is a safe subset for PDF standard fonts.

    Args:
        text: The input string to clean.

    Returns:
        A cleaned string, safe for use in the PDF.
    """
    if not isinstance(text, str):
        return ""

    # Replace known characters from the map
    for old, new in REPLACEMENT_MAP.items():
        text = text.replace(old, new)

    # Remove any remaining unsupported characters by encoding and decoding.
    # The 'ignore' flag will discard any character that doesn't fit in latin-1.
    return text.encode("latin-1", "ignore").decode("latin-1")


# --- 3. Main PDF Generation Function ---

def create_pdf_report(markdown: str, title: str = "AI Sales Report") -> bytes:
    """
    Creates a PDF report from a Markdown-like string using fpdf2.

    This function is Unicode-safe by pre-processing all text to replace or
    remove unsupported characters before rendering. It supports basic Markdown
    syntax like headings (#, ##, ###), list items (* or -), and tables (for
    monospaced text).

    Args:
        markdown: A string containing the content of the report, with simple
                  Markdown formatting.
        title: The main title of the PDF document.

    Returns:
        The generated PDF as a bytes object.

    Raises:
        ImportError: If the fpdf2 library is not installed.
        Exception: For other errors during PDF generation.
    """
    if FPDF is None:
        raise ImportError("fpdf2 is not installed. Cannot create PDF report. Please run `pip install fpdf2`.")

    try:
        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)

        # --- Title ---
        pdf.set_font("Arial", "B", 18)
        pdf.cell(0, 10, clean_pdf_text(title), 0, 1, "C")
        pdf.ln(10)

        # --- Body (with simple Markdown parsing) ---
        cleaned_markdown = clean_pdf_text(markdown)
        for line in cleaned_markdown.split('\n'):
            pdf.set_font("Arial", "", 11)

            if line.startswith('# '):
                pdf.set_font("Arial", "B", 16)
                pdf.multi_cell(0, 8, line.replace('# ', ''), ln=1)
                pdf.ln(4)
            elif line.startswith('## '):
                pdf.set_font("Arial", "B", 14)
                pdf.multi_cell(0, 7, line.replace('## ', ''), ln=1)
                pdf.ln(3)
            elif line.startswith('### '):
                pdf.set_font("Arial", "B", 12)
                pdf.multi_cell(0, 6, line.replace('### ', ''), ln=1)
                pdf.ln(2)
            elif line.startswith('* ') or line.startswith('- '):
                content = line.lstrip('* ').lstrip('- ')
                pdf.multi_cell(0, 5, f"  - {content}", ln=1)
            elif '|' in line and '---' not in line:
                pdf.set_font("Courier", "", 9)
                pdf.multi_cell(0, 5, line, ln=1)
            else:
                pdf.multi_cell(0, 5, line, ln=1)

        with io.BytesIO() as output:
            pdf.output(output)
            logging.info(f"Successfully created PDF report titled '{title}'.")
            return output.getvalue()

    except Exception as e:
        logging.error(f"Failed to create PDF report: {e}", exc_info=True)
        raise