import json
from pathlib import Path

notebook_path = Path(r'C:\Users\User\Downloads\Untitled0_xai_multicsv (1).ipynb')
nb = json.loads(notebook_path.read_text(encoding='utf-8'))

cells = nb['cells']

# Replace the Colab upload training cell with local master_leads.csv loading
cells[3]['source'] = [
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

# Remove the old Colab upload / standardization / concatenation cells
for idx in sorted([4, 5, 6], reverse=True):
    del cells[idx]

# Replace new-data scoring cell to use sales_data folder instead of Colab upload
cells[27]['source'] = [
    "new_csv_files = glob.glob(os.path.join(DATA_FOLDER, '*.csv'))\n",
    "print(f\"Found {len(new_csv_files)} CSV file(s) in {DATA_FOLDER}:\")\n",
    "for f in new_csv_files:\n",
    "    print(' -', f)\n",
    "if not new_csv_files:\n",
    "    raise FileNotFoundError(f\"No files found in {DATA_FOLDER}. Add new lead CSVs there before scoring.\")\n",
    "\n",
    "new_standardized_dfs = {f: standardize_headers(f) for f in new_csv_files}\n",
    "new_df = pd.concat(list(new_standardized_dfs.values()), ignore_index=True)\n",
    "new_df = new_df.drop(columns=[c for c in new_df.columns if c.startswith('Unnamed')], errors='ignore')\n",
    "\n",
    "print(f\"New data shape: {new_df.shape}\")\n",
    "new_df.head()\n",
]

# Replace the download cell to just save locally (no Colab files.download needed)
cells[30]['source'] = [
    "results_df.to_csv('lead_predictions_with_explanations.csv', index=False)\n",
    "print(\"Saved lead_predictions_with_explanations.csv\")\n",
    "results_df.head()\n",
]

notebook_path.write_text(json.dumps(nb, indent=1), encoding='utf-8')
print(f'Updated notebook: {notebook_path}')
