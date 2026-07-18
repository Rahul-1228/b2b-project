"""
utils/preprocess.py

Preprocess uploaded Lead Scoring CSV before prediction.
"""

import pandas as pd
import numpy as np

REQUIRED_COLUMNS = [
    "Lead Origin",
    "Lead Source",
    "Do Not Email",
    "Do Not Call",
    "TotalVisits",
    "Total Time Spent on Website",
    "Page Views Per Visit",
    "Last Activity",
    "Country",
    "Specialization",
    "How did you hear about X Education",
    "What is your current occupation",
    "What matters most to you in choosing a course",
    "Search",
    "Magazine",
    "Newspaper Article",
    "X Education Forums",
    "Newspaper",
    "Digital Advertisement",
    "Through Recommendations",
    "Receive More Updates About Our Courses",
    "Tags",
    "Lead Quality",
    "Update me on Supply Chain Content",
    "Get updates on DM Content",
    "Lead Profile",
    "City",
    "Asymmetrique Activity Index",
    "Asymmetrique Profile Index",
    "Asymmetrique Activity Score",
    "Asymmetrique Profile Score",
    "I agree to pay the amount through cheque",
    "A free copy of Mastering The Interview",
    "Last Notable Activity"
]


def preprocess_uploaded_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean uploaded dataframe.
    """

    # Remove duplicate leads
    df = df.drop_duplicates()

    # Replace 'Select'
    df.replace("Select", np.nan, inplace=True)

    # Add missing columns if necessary
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    # Fill numeric values
    numeric_cols = [
        "TotalVisits",
        "Total Time Spent on Website",
        "Page Views Per Visit"
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

    # Fill categorical values
    for col in df.columns:
        if df[col].dtype == object:
            mode = df[col].mode()
            if len(mode) > 0:
                df[col] = df[col].fillna(mode[0])
            else:
                df[col] = df[col].fillna("Unknown")

    return df