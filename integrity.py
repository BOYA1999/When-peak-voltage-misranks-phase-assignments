from pathlib import Path
from hashlib import sha256
base=Path(__file__).resolve().parent
paths=(base/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines()
for row in paths:
    digest,name=row.split('  ',1)
    if sha256((base/name).read_bytes()).hexdigest()!=digest:
        raise SystemExit(f'File changed: {name}')
print('PASS:',len(paths),'source files verified.')
