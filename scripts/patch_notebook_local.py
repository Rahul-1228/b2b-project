import json
from pathlib import Path
import os
import sys

NOTEBOOK_FILENAME = 'Untitled0_xai_multicsv (1).ipynb' # Use a variable for the notebook name
notebook_path = Path(r'C:\Users\User\Downloads') / NOTEBOOK_FILENAME

if not notebook_path.exists():
    raise FileNotFoundError(f"Notebook not found at {notebook_path}")

nb = json.loads(notebook_path.read_text(encoding='utf-8'))

cells = nb['cells']
MASTER_FILE = "master_leads.csv" # Define constant used in new cell

# Helper to find first code cell containing a substring.
def find_cell_contains(substring, cells_to_search):
    for i, cell in enumerate(cells):
        if cell.get('cell_type') == 'code' and any(substring in line for line in cell.get('source', [])):
            return i, cell
    return None, None

# Replace the first upload / file-selection cell with local master CSV load.
idx, cell = find_cell_contains('from google.colab import files', cells)
if idx is None:
    print("Notebook appears to be already patched (could not find 'google.colab' import).")
    print("No changes made.")
    sys.exit()

cell['source'] = [
    "if not os.path.exists(MASTER_FILE):\n",
    "    raise FileNotFoundError(\n",
    "        f\"{MASTER_FILE} not found. Run build_master_dataset.py or the build_master_dataset() cell first.\"\n",
    "    )\n",
    "\n",
    "df = pd.read_csv(MASTER_FILE)\n",
    "df.columns = [c.strip() for c in df.columns]\n",
    "lead_col = 'lead' if 'lead' in df.columns else None\n",
    "print(f\"Loaded {len(df)} rows from {MASTER_FILE}\")\n",
    "df.head()\n",
]

# Remove old upload/standardization/concatenation cells after the upload cell.
# Find all indices to remove *before* modifying the list.
remove_markers = [
    'column_sets = {f: d.columns.tolist() for f, d in standardized_dfs.items()}',
    "print('Standardizing headers across all uploaded files...')",
    "df = pd.concat(list(standardized_dfs.values()), ignore_index=True)",
]
remove_indices = set()
for marker in remove_markers: 
    idx, _ = find_cell_contains(marker, cells)
    if idx is not None:
        remove_indices.add(idx) 

# Rebuild the cells list with the marked cells removed.
nb['cells'] = [cell for i, cell in enumerate(cells) if i not in remove_indices] 

# Replace the Colab file download cells with simple print confirmations
download_markers = [
    "files.download('linear_regression_model.joblib')",
    "files.download('model_feature_columns.joblib')",
    "files.download('shap_explainer.joblib')",
    "files.download('categorical_cols.joblib')",
]

for marker in download_markers:
    # Search the newly filtered list of cells
    idx, cell = find_cell_contains(marker, nb['cells'])
    if cell:
        filename = marker.split("'")[1]
        cell['source'] = [f"print(f\"'{filename}' saved locally.\")"]
    else:
        print(f"Warning: Could not find cell containing '{marker}'. Skipping.")


# Overwrite the original notebook file with the patched version
patched_notebook_path = notebook_path.with_name(f"{notebook_path.stem}_patched.ipynb")
patched_notebook_path.write_text(json.dumps(nb, indent=1), encoding='utf-8')

print(f"\nSuccessfully patched notebook. New file saved as:\n{patched_notebook_path}")