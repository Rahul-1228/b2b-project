"""
AI-Powered B2B Lead Scoring and Sales Intelligence System

This Streamlit application serves as the front-end for the lead scoring system.
It allows users to upload their own lead data in a CSV file and receive
real-time predictions and actionable insights.

Workflow for the user:
1. Upload a CSV file containing lead information.
2. The app validates, preprocesses, and scores the leads using a pre-trained model.
3. The dashboard displays analytics, lead scores, and recommended actions.
4. Users can explore individual lead predictions with SHAP for explainability.
5. The scored data can be downloaded for use in other systems (e.g., CRM).
"""

import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import os
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Page Configuration ---
st.set_page_config(
    page_title="AI Lead Scoring & Sales Intelligence",
    page_icon="🚀",
    layout="wide"
)

# --- Constants and Artifact Loading ---
MODEL_FILE = "best_model.joblib"
COLUMNS_FILE = "model_feature_columns.joblib"
EXPLAINER_FILE = "shap_explainer.joblib"

# Define the minimum required columns for user uploads
REQUIRED_COLUMNS = [
    'Lead Origin', 'Lead Source', 'Do Not Email', 'Do Not Call',
    'TotalVisits', 'Total Time Spent on Website', 'Page Views Per Visit',
    'Last Activity', 'Country', 'Specialization', 'How did you hear about X Education',
    'What is your current occupation', 'What matters most to you in choosing a course',
    'Search', 'Digital Advertisement', 'Through Recommendations', 'A free copy of Mastering The Interview'
]

@st.cache_resource
def load_artifacts():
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

def preprocess_for_prediction(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocesses uploaded data to match the model's training format."""
    df_processed = df.copy()
    df_processed.replace('Select', np.nan, inplace=True)

    # Impute with the same strategy as training
    for col in ['Specialization', 'How did you hear about X Education', 'What is your current occupation',
                'What matters most to you in choosing a course', 'Country', 'City']:
        if col in df_processed.columns:
            # Use a common placeholder for unseen data
            mode_val = "Unknown"
            df_processed[col].fillna(mode_val, inplace=True)

    for col in ['TotalVisits', 'Page Views Per Visit']:
        if col in df_processed.columns:
            median_val = 0  # Use a safe default for unseen data
            df_processed[col].fillna(median_val, inplace=True)

    return df_processed

def get_recommendation(probability: float) -> str:
    """Returns a recommended action based on conversion probability."""
    if probability >= 0.80:
        return "🔥 Hot Lead – Call Immediately"
    elif 0.60 <= probability < 0.80:
        return "📈 Schedule Product Demo"
    elif 0.40 <= probability < 0.60:
        return "✉️ Send Marketing Email"
    else:
        return "🌱 Nurture Lead"

@st.cache_data
def convert_df_to_csv(df: pd.DataFrame) -> bytes:
    """Converts a DataFrame to a CSV file for downloading."""
    return df.to_csv(index=False).encode('utf-8')

# --- Main Application ---
st.title("🚀 AI Lead Scoring & Sales Intelligence System")

artifacts = load_artifacts()

if artifacts:
    st.sidebar.header("Upload Your Leads")
    uploaded_file = st.sidebar.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        try:
            user_df = pd.read_csv(uploaded_file)
            st.sidebar.success(f"Successfully uploaded `{uploaded_file.name}` with {len(user_df)} leads.")

            # --- 1. Validation ---
            missing_cols = set(REQUIRED_COLUMNS) - set(user_df.columns)
            if missing_cols:
                st.error(f"**File Error:** The uploaded CSV is missing required columns. Please add the following columns and re-upload: `{', '.join(missing_cols)}`")
            else:
                # --- 2. Preprocessing & Prediction ---
                processed_df = preprocess_for_prediction(user_df)
                
                # The model is a pipeline, so we can predict directly
                model_pipeline = artifacts["model"]
                probabilities = model_pipeline.predict_proba(processed_df)[:, 1]
                predictions = (probabilities >= 0.5).astype(int)

                # --- 3. Feature Engineering ---
                results_df = user_df.copy()
                results_df['Lead Score'] = (probabilities * 100).round(1)
                results_df['Conversion Probability'] = probabilities
                results_df['Predicted Converted'] = predictions
                results_df['Recommended Action'] = results_df['Conversion Probability'].apply(get_recommendation)

                # --- 4. Dashboard Analytics ---
                st.header("📈 Dashboard Analytics")
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Total Uploaded Leads", len(results_df))
                col2.metric("Predicted Conversions", results_df['Predicted Converted'].sum())
                col3.metric("Avg. Lead Score", f"{results_df['Lead Score'].mean():.1f}")
                hot_leads_count = (results_df['Recommended Action'] == "🔥 Hot Lead – Call Immediately").sum()
                col4.metric("🔥 Hot Leads", hot_leads_count)

                st.subheader("Top 10 Hot Leads")
                st.dataframe(
                    results_df.sort_values("Lead Score", ascending=False).head(10)[
                        ['Lead Score', 'Recommended Action', 'What is your current occupation', 'Lead Source', 'TotalVisits']
                    ],
                    use_container_width=True
                )

                # --- 5. Explainable AI (SHAP) ---
                st.header("🤖 Explainable AI: Why this score?")
                
                # Create a unique identifier for the selectbox if one doesn't exist
                if 'Prospect ID' not in results_df.columns:
                    results_df['Prospect ID'] = [f"Lead_{i}" for i in range(len(results_df))]

                selected_lead_id = st.selectbox("Select a lead to analyze:", results_df['Prospect ID'])
                selected_lead_index = results_df[results_df['Prospect ID'] == selected_lead_id].index[0]
                
                # Transform the single selected row using the pipeline's preprocessor
                preprocessor = model_pipeline.named_steps['preprocessor']
                transformed_lead = preprocessor.transform(processed_df.iloc[[selected_lead_index]])

                explainer = artifacts["explainer"]
                shap_values = explainer(transformed_lead)

                fig, ax = plt.subplots()
                st.subheader(f"SHAP Analysis for {selected_lead_id}")
                shap.plots.waterfall(shap_values[0], max_display=15, show=False)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                # --- 6. Full Data View and Export ---
                st.header("📂 Full Scored Lead Data")
                st.dataframe(results_df, use_container_width=True)

                csv_to_download = convert_df_to_csv(results_df)
                st.download_button(
                    label="📥 Download Scored Leads as CSV",
                    data=csv_to_download,
                    file_name="predicted_leads.csv",
                    mime="text/csv",
                    key="download_scored_leads_csv"
                )

        except Exception as e:
            st.error(f"An error occurred while processing the file: {e}")
            logging.error(f"File processing error: {e}")

    else:
        st.info("👋 Welcome! Please upload a CSV file with your lead data to get started.")
        st.markdown("---")
        st.subheader("Required CSV Columns")
        st.markdown(f"Your file must contain at least the following columns: `{', '.join(REQUIRED_COLUMNS)}`")

else:
    st.error("Application is not configured. Please contact the system administrator.")