import json
from pathlib import Path

notebook_path = Path(r'C:\Users\User\Downloads\Untitled0_xai_multicsv (1).ipynb')
nb = json.loads(notebook_path.read_text(encoding='utf-8'))

id_to_source = {
    'f42a9f5f': [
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
    ],
    '71b78675': [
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
    ],
    'f3d93934': [
        "results_df.to_csv('lead_predictions_with_explanations.csv', index=False)\n",
        "print(\"Saved lead_predictions_with_explanations.csv\")\n",
        "results_df.head()\n",
    ],
}

# Remove cells by id
remove_ids = {'e041aabf', '9255e943', '3a8cc0c7'}
nb['cells'] = [cell for cell in nb['cells'] if cell.get('id') not in remove_ids]

for cell in nb['cells']:
    cid = cell.get('id')
    if cid in id_to_source:
        cell['source'] = id_to_source[cid]

notebook_path.write_text(json.dumps(nb, indent=1), encoding='utf-8')
print('Updated notebook:', notebook_path)
