"""
prediction/predictor.py

Loads the trained ML pipeline and predicts lead conversion.
"""

import joblib
import pandas as pd
from pathlib import Path

# Project root
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Load model artifacts
MODEL = joblib.load(BASE_DIR / "best_model.joblib")


def predict_leads(df: pd.DataFrame) -> pd.DataFrame:
    """
    Predict lead conversion using trained pipeline.
    """

    result = df.copy()

    # Predict class (0 / 1)
    predictions = MODEL.predict(df)

    # Predict probability
    probabilities = MODEL.predict_proba(df)[:, 1]

    result["Prediction Probability"] = probabilities.round(4)

    result["Lead Score"] = (probabilities * 100).round(1)

    result["Predicted Status"] = [
        "Hot Lead" if p >= 0.80
        else "Warm Lead" if p >= 0.50
        else "Cold Lead"
        for p in probabilities
    ]

    result["Recommendation"] = [
        "Call Immediately" if p >= 0.80
        else "Send Follow-up Email" if p >= 0.50
        else "Nurture Campaign"
        for p in probabilities
    ]

    # Expected deal value (example calculation)
    if "Total Time Spent on Website" in result.columns:
        result["Expected Deal Value"] = (
            probabilities
            * result["Total Time Spent on Website"]
            * 15
        ).round(2)
    else:
        result["Expected Deal Value"] = (probabilities * 10000).round(2)

    return result