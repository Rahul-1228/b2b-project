
import joblib
from flask import Flask, request, jsonify
import pandas as pd
import os

app = Flask(__name__)

# --- Get the absolute path to the directory the app.py script is in ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# --- Construct absolute paths to the model files in the parent directory ---
MODEL_PATH = os.path.join(SCRIPT_DIR, '..', 'linear_regression_model.joblib')
COLUMNS_PATH = os.path.join(SCRIPT_DIR, '..', 'model_feature_columns.joblib')
CATEGORICALS_PATH = os.path.join(SCRIPT_DIR, '..', 'categorical_cols.joblib')

# --- Load model and feature artifacts ---
model = joblib.load(MODEL_PATH)
try:
    # These files are essential for robustly handling new data.
    TRAINING_COLUMNS = joblib.load(COLUMNS_PATH)
    CATEGORICAL_COLUMNS = joblib.load(CATEGORICALS_PATH)
except FileNotFoundError:
    # If these files are missing, the app cannot reliably process new data.
    # In a real app, you might log this error and exit, or handle it gracefully.
    TRAINING_COLUMNS = None
    CATEGORICAL_COLUMNS = None
    print("Warning: Feature definition files (model_feature_columns.joblib, categorical_cols.joblib) not found.")
    print("API will be less robust and assumes input data is already one-hot encoded.")

def preprocess_input(data: dict) -> pd.DataFrame:
    """Converts raw input JSON to a model-ready DataFrame."""
    input_df = pd.DataFrame([data])

    if not TRAINING_COLUMNS or not CATEGORICAL_COLUMNS:
        # Fallback to the less robust method if feature files are missing
        return input_df

    # Perform one-hot encoding on the categorical columns
    X_encoded = pd.get_dummies(input_df, columns=CATEGORICAL_COLUMNS, drop_first=True)
    # Align columns to match the model's training data
    X_aligned = X_encoded.reindex(columns=TRAINING_COLUMNS, fill_value=0)
    return X_aligned

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from the POST request
        data = request.get_json(force=True)
        input_df = preprocess_input(data)
        prediction = model.predict(input_df)

        return jsonify({'prediction': prediction[0]})

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    # In Colab, you might need to use a tool like ngrok to expose your local server
    # For local development, run `python app.py`
    app.run(debug=True, port=5000)
