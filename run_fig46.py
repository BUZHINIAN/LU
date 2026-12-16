"""Recheck cached results, or use --retrain in a working copy to refit all three encoders."""
import os,sys,subprocess
from pathlib import Path
p=Path(__file__).resolve().parent
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
def run(script,*args):
    subprocess.run([sys.executable,'-X','utf8','-u',str(p/script),*args],cwd=p,check=True)
if __name__=='__main__':
    if '--retrain' in sys.argv:
        run('train_fig46.py','--rerun',*(['--eager'] if '--eager' in sys.argv else []))
        run('summarize_fig46.py')
    run('predict_fig46.py')
    if '--plots' in sys.argv:run('plots.py')
