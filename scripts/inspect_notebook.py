import json
from pathlib import Path
path = Path(r'C:\Users\User\Downloads\Untitled0_xai_multicsv (1).ipynb')
nb = json.loads(path.read_text(encoding='utf-8'))
print('cells', len(nb['cells']))
for i, cell in enumerate(nb['cells']):
    if cell.get('cell_type') == 'code':
        src = ''.join(cell.get('source', []))
        print('CELL', i, 'ID', cell.get('id'))
        print(src[:300].replace('\n', '\\n'))
        print('---')
