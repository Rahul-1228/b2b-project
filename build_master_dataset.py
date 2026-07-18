"""
build_cleaned_dataset.py

WORKFLOW:
This is a one-time utility script for the developer.

It loads the raw Kaggle dataset, performs initial cleaning and imputation,
and saves the result to the 'outputs' folder for reference and analysis.

This script is NOT part of the main user-facing application pipeline.
The main pipeline (train_model.py and dashboard.py) performs this
preprocessing in-memory.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import os

RAW_DATA_FILE = Path("sales_data/Lead Scoring.csv")
OUTPUT_DIR = Path("outputs")
CLEANED_DATA_FILE = OUTPUT_DIR / "cleaned_kaggle_data.csv"


def main():
    """Loads, cleans, and saves the Kaggle dataset."""
    if not RAW_DATA_FILE.exists():
        print(f"ERROR: Raw data file not found at '{RAW_DATA_FILE}'")
        print("Please ensure 'Lead Scoring.csv' is in the 'sales_data' directory.")
        return

    print(f"Loading raw data from '{RAW_DATA_FILE}'...")
    df = pd.read_csv(RAW_DATA_FILE)

    print("Cleaning and preprocessing data...")
    df.replace('Select', np.nan, inplace=True)

    cols_to_drop = [
        'Asymmetrique Activity Index', 'Asymmetrique Profile Index',
                     'Asymmetrique Activity Score', 'Asymmetrique Profile Score',
                     'Lead Quality', 'Lead Profile', 'Lead Number', 'Magazine',
                     'Receive More Updates About Our Courses',
                     'Update me on Supply Chain Content', 'Get updates on DM Content'
    ]
    df.drop(columns=cols_to_drop, inplace=True)

    # Impute categorical columns with mode
    for col in ['Specialization', 'How did you hear about X Education', 'What is your current occupation',
                'What matters most to you in choosing a course', 'Country', 'City']:
        df[col].fillna(df[col].mode()[0], inplace=True)

    # Impute numerical columns with median
    for col in ['TotalVisits', 'Page Views Per Visit']:
        df[col].fillna(df[col].median(), inplace=True)

    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)

    # Create output directory if it doesn't exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Saving cleaned data to '{CLEANED_DATA_FILE}'...")
    df.to_csv(CLEANED_DATA_FILE, index=False)
    print(f"Successfully saved {len(df)} rows.")


if __name__ == "__main__":
    main()
