import json
from pathlib import Path

notebook_path = Path(r'C:\Users\User\Downloads\Untitled0_xai_multicsv (1).ipynb')
nb = json.loads(notebook_path.read_text(encoding='utf-8'))

# Update the first code cell with absolute project-path settings
first_cell = nb['cells'][1]
if first_cell.get('cell_type') != 'code':
    raise RuntimeError('Unexpected notebook structure: first code cell not at index 1')
first_cell['source'] = [
    'import os\n',
    'import glob\n',
    'import pandas as pd\n',
    '\n',
    'PROJECT_ROOT = r"C:\\Users\\User\\Downloads\\b2b_lead_scoring\\b2b_project"\n',
    'DATA_FOLDER = os.path.join(PROJECT_ROOT, "sales_data")\n',
    'MASTER_FILE = os.path.join(PROJECT_ROOT, "master_leads.csv")\n',
    '\n',
    'COLUMN_ALIASES = {\n',
    '    "lead": "lead", "Lead": "lead",\n',
    '    "industry": "industry", "Industry": "industry",\n',
    '    "size": "size", "Size": "size",\n',
    '    "score": "score", "Score": "score",\n',
    '    "p_conv": "p_conv", "P(conv)": "p_conv",\n',
    '    "lambda_t": "lambda_t", "λ(t)": "lambda_t",\n',
    '    "deal_value": "deal_value", "Deal $": "deal_value",\n',
    '    "last_touch": "last_touch", "Last touch": "last_touch",\n',
    '    "action": "action", "Action": "action",\n',
    '    "reason": "reason", "Reason": "reason",\n',
    '}\n',
    '\n',
    'def standardize_headers(filepath):\n',
    '    df = pd.read_csv(filepath)\n',
    '    df.columns = [c.strip() for c in df.columns]\n',
    '    rename_map = {c: COLUMN_ALIASES[c] for c in df.columns if c in COLUMN_ALIASES}\n',
    '    df = df.rename(columns=rename_map)\n',
    '\n',
    '    unmatched = [\n',
    '        c for c in df.columns\n',
    '        if c not in COLUMN_ALIASES.values() and not c.startswith("Unnamed")\n',
    '    ]\n',
    '    if unmatched:\n',
    '        print(f"  Note: {filepath} has unrecognized column(s): {unmatched} — kept as-is")\n',
    '    return df\n',
    '\n',
    'def build_master_dataset():\n',
    '    if not os.path.isdir(DATA_FOLDER):\n',
    '        os.makedirs(DATA_FOLDER)\n',
    '        print(f"Created \'{DATA_FOLDER}\' folder. Put your CSV files in there and re-run this cell.")\n',
    '        return\n',
    '\n',
    '    csv_files = glob.glob(os.path.join(DATA_FOLDER, "*.csv"))\n',
    '    if not csv_files:\n',
    '        print(f"No CSV files found in \'{DATA_FOLDER}\'. Add some files and re-run this cell.")\n',
    '        return\n',
    '\n',
    '    print(f"Found {len(csv_files)} file(s) in \'{DATA_FOLDER}\':")\n',
    '    for f in csv_files:\n',
    '        print(" -", f)\n',
    '\n',
    '    dfs = [standardize_headers(f) for f in csv_files]\n',
    '    combined = pd.concat(dfs, ignore_index=True)\n',
    '    combined = combined.drop(columns=[c for c in combined.columns if c.startswith("Unnamed")], errors="ignore")\n',
    '\n',
    '    if "lead" in combined.columns:\n',
    '        before = len(combined)\n',
    '        combined = combined.drop_duplicates(subset=["lead"], keep="first")\n',
    '        removed = before - len(combined)\n',
    '        if removed:\n',
    '            print(f"Removed {removed} duplicate lead(s)")\n',
    '\n',
    '    combined.to_csv(MASTER_FILE, index=False)\n',
    '    print(f"\nSaved master dataset: {MASTER_FILE}  ({combined.shape[0]} rows, {combined.shape[1]} columns)")\n',
    '\n',
    'build_master_dataset()\n',
]

# Update model artifact save cell to write to project root explicitly
for cell in nb['cells']:
    if cell.get('id') == 'e0abe283':
        cell['source'] = [
            'import joblib\n',
            '\n',
            'joblib.dump(model, os.path.join(PROJECT_ROOT, "linear_regression_model.joblib"))\n',
            'joblib.dump(X_encoded.columns.tolist(), os.path.join(PROJECT_ROOT, "model_feature_columns.joblib"))\n',
            'joblib.dump(explainer, os.path.join(PROJECT_ROOT, "shap_explainer.joblib"))\n',
            '\n',
            'print("Saved: linear_regression_model.joblib, model_feature_columns.joblib, shap_explainer.joblib")\n',
        ]
        break

notebook_path.write_text(json.dumps(nb, indent=1), encoding='utf-8')
print(f'Patched notebook paths in: {notebook_path}')
