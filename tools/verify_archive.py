"""Check source-copy hashes and (if staged) Git index byte preservation."""
from pathlib import Path
import csv,json,hashlib,subprocess
ROOT=Path(__file__).resolve().parents[1]
rows=list(csv.DictReader((ROOT/'inventory/source_manifest.csv').open(encoding='utf-8-sig',newline='')))
for r in rows:
    for p in (Path(r['source']),ROOT/r['snapshot']):
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],str(p)
raw=subprocess.check_output(['git','ls-files','--stage','-z'],cwd=ROOT)
count=0
for item in raw.split(b'\0'):
    if not item:continue
    meta,path=item.split(b'\t',1)
    expected=meta.split()[1].decode('ascii')
    contents=(ROOT/path.decode('utf-8')).read_bytes()
    actual=hashlib.sha1(b'blob '+str(len(contents)).encode()+b'\0'+contents).hexdigest()
    assert actual==expected,path
    count+=1
print(json.dumps(dict(source_snapshots_verified=len(rows),git_index_files_verified=count)))

