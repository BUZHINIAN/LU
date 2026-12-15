"""Collect source snapshots without changing original projects or raw data."""
from pathlib import Path
import csv, hashlib, shutil, json

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
SOURCES = [
    '04_机器学习', '研究归档_20261213/models', '研究归档_20261213/earlier',
    '研究归档_20261213/SAW-PRNet', '研究归档_20261213/LU-SWDNet_逻辑框架_20261215',
    'AlSi_20um_20261214/source', 'work_network_template_20261210',
    '05_论文/图表/XGBoost结构图',
    '正文整合_20261210/第五章_反演核查_20261213',
    '研究归档_20261213/sources/第五章_反演核查_20261213',
]
EXT = {'.py', '.m', '.ipynb', '.yaml', '.yml', '.toml', '.md', '.ps1', '.bat', '.sh'}
SKIP = {'.git', '__pycache__', '.venv', 'venv', 'site-packages', 'node_modules', '.ipynb_checkpoints'}

def main():
    rows=[]; assets=[]
    for relative in SOURCES:
        source=WORK/relative
        if not source.exists():
            continue
        for p in sorted(source.rglob('*')):
            if not p.is_file() or any(part in SKIP for part in p.relative_to(source).parts):
                continue
            rel=p.relative_to(WORK)
            code=p.suffix.lower() in EXT or p.name.startswith('requirements') or p.name in {'config.json', 'protocol.json'}
            if code:
                dest=ROOT/'legacy'/rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists() and dest.read_bytes()!=p.read_bytes():
                    raise RuntimeError(f'Refusing to overwrite modified snapshot: {dest}')
                shutil.copy2(p,dest)
                digest=hashlib.sha256(p.read_bytes()).hexdigest()
                assert digest==hashlib.sha256(dest.read_bytes()).hexdigest()
                rows.append(dict(source=str(p),snapshot=dest.relative_to(ROOT).as_posix(),sha256=digest,bytes=p.stat().st_size))
            elif p.suffix.lower() in {'.pt','.pth','.npz','.csv','.mat','.safetensors'}:
                assets.append(dict(source=str(p),bytes=p.stat().st_size,kind=p.suffix[1:]))
    for name in ['ICB&ASB(时序).py','OS_block.py','AdpWaveletBlock(时序).py']:
        p=Path.home()/'Downloads'/name
        if not p.exists(): continue
        dest=ROOT/'legacy/user_supplied_modules'/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists() and dest.read_bytes()!=p.read_bytes():
            raise RuntimeError(f'Refusing to overwrite modified snapshot: {dest}')
        shutil.copy2(p,dest)
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        assert digest==hashlib.sha256(dest.read_bytes()).hexdigest()
        rows.append(dict(source=str(p),snapshot=dest.relative_to(ROOT).as_posix(),sha256=digest,bytes=p.stat().st_size))
    out=ROOT/'inventory';out.mkdir(exist_ok=True)
    for name,items in [('source_manifest.csv',rows),('external_assets.csv',assets)]:
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    (out/'collection.json').write_text(json.dumps(dict(source_roots=SOURCES,source_files=len(rows),external_assets=len(assets),policy='Verified copies; original files preserved. Historical scripts retain original path assumptions.'),ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(source_files=len(rows),external_assets=len(assets))))

if __name__=='__main__': main()
