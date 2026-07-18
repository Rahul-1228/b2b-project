"""
train_model.py

This script serves as the one-time model training pipeline for the developer.

It performs the following steps:
1.  Loads the raw Kaggle X Education dataset.
2.  Performs comprehensive preprocessing and cleaning.
3.  Splits the data into training and testing sets.
4.  Trains multiple classification models (Logistic Regression, Random Forest, XGBoost).
5.  Evaluates the models on various metrics (Accuracy, Precision, Recall, F1, ROC-AUC).
6.  Automatically selects the best-performing model based on the F1-Score.
7.  Creates a SHAP explainer for the best model.
8.  Saves all required artifacts for the Streamlit dashboard to use for inference:
    - `best_model.joblib`
    - `model_feature_columns.joblib`
    - `categorical_cols.joblib`
    - `shap_explainer.joblib`
"""

import pandas as pd
import joblib
import shap
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import numpy as np
import os
import logging
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_FILE = BASE_DIR / "sales_data" / "Lead Scoring.csv"

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')



def main():
    """Main function to run the training pipeline."""
    logging.info("Starting model training pipeline...")

    # --- 1. Load and Preprocess Data ---
    try:
        df = pd.read_csv(RAW_DATA_FILE)
        logging.info(f"Successfully loaded raw data from '{RAW_DATA_FILE}'.")
    except FileNotFoundError:
        logging.error(f"Raw data file not found at '{RAW_DATA_FILE}'. Exiting.")
        return

    # Preprocessing
    df.replace('Select', np.nan, inplace=True)
    cols_to_drop = [
        'Asymmetrique Activity Index', 'Asymmetrique Profile Index', 'Asymmetrique Activity Score',
        'Asymmetrique Profile Score', 'Lead Quality', 'Lead Profile', 'Lead Number', 'Magazine',
        'Receive More Updates About Our Courses', 'Update me on Supply Chain Content', 'Get updates on DM Content'
    ]
    df.drop(columns=cols_to_drop, inplace=True)
    df.drop_duplicates(inplace=True)

    # Impute missing values
    for col in ['Specialization', 'How did you hear about X Education', 'What is your current occupation',
                'What matters most to you in choosing a course', 'Country', 'City']:
        df[col].fillna(df[col].mode()[0], inplace=True)
    for col in ['TotalVisits', 'Page Views Per Visit']:
        df[col].fillna(df[col].median(), inplace=True)
    df.dropna(inplace=True)
    logging.info("Data cleaning and imputation complete.")

    # --- 2. Feature Engineering and Transformation ---
    X = df.drop("Converted", axis=1)
    y = df["Converted"]

    numerical_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', drop='first'), categorical_features)
        ],
        remainder='passthrough'
    )

    # --- 3. Model Training and Evaluation ---
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, solver='liblinear', random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }

    results = {}
    for name, model in models.items():
        pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
        
        # Use 5-fold cross-validation for more robust evaluation on the training set
        scoring_metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        cv_results = cross_validate(pipeline, X_train, y_train, cv=5, scoring=scoring_metrics)
        
        # Store the mean of the cross-validated scores
        results[name] = {
            'Accuracy': cv_results['test_accuracy'].mean(),
            'Precision': cv_results['test_precision'].mean(),
            'Recall': cv_results['test_recall'].mean(),
            'F1-Score': cv_results['test_f1'].mean(),
            'ROC-AUC': cv_results['test_roc_auc'].mean()
        }
        logging.info(f"Cross-validated metrics for {name}: {results[name]}")

    # --- 4. Model Selection ---
    best_model_name = max(results, key=lambda name: results[name]['F1-Score'])
    logging.info(f"Best model selected: {best_model_name} with F1-Score: {results[best_model_name]['F1-Score']:.4f}")

    # Save model evaluation metrics to a file for tracking
    os.makedirs("outputs", exist_ok=True)
    metrics_df = pd.DataFrame(results).T.reset_index().rename(columns={'index': 'Model'})
    metrics_df.to_csv("outputs/model_evaluation_metrics.csv", index=False)
    logging.info("Model evaluation metrics saved to outputs/model_evaluation_metrics.csv")

    # --- 5. Finalize and Save Artifacts ---
    final_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', models[best_model_name])
    ])
    final_pipeline.fit(X, y)
    logging.info("Final model retrained on the full dataset.")

       # --- 6. Create SHAP Explainer ---

    preprocessor = final_pipeline.named_steps['preprocessor']
    X_train_transformed = preprocessor.transform(X_train)

    # Feature names after one-hot encoding
    ohe_feature_names = (
        preprocessor.named_transformers_['cat']
        .get_feature_names_out(categorical_features)
    )

    transformed_feature_names = (
        numerical_features + ohe_feature_names.tolist()
    )

    # Get trained classifier
    classifier = final_pipeline.named_steps['classifier']

    # Create SHAP Explainer
    try:
        explainer = shap.Explainer(classifier, X_train_transformed)
        logging.info("SHAP Explainer created successfully.")
    except Exception as e:
        logging.warning(f"SHAP explainer could not be created: {e}")
        explainer = None

    # --- 7. Save Artifacts ---

    joblib.dump(final_pipeline, "best_model.joblib")
    joblib.dump(transformed_feature_names, "model_feature_columns.joblib")
    joblib.dump(categorical_features, "categorical_cols.joblib")
    joblib.dump(explainer, "shap_explainer.joblib")

    logging.info("All artifacts saved successfully.")

if __name__ == "__main__":
    main()