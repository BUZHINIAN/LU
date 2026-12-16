"""Run from a complete copy of this folder. See 复现说明.txt."""
import sys,subprocess,os
from pathlib import Path
p=Path(__file__).resolve().parent
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
def run(script,*args):
    subprocess.run([sys.executable,'-X','utf8','-u',str(p/script),*args],cwd=p,check=True)
if __name__=='__main__':
    run('gmm.py')
    run('prepare.py')
    if not (p/'input/receiver.npz').exists():run('prepare_receiver.py')
    run('physics_control.py')
    run('train_verified.py',*sys.argv[1:])
    run('summarize.py')
    run('alternative.py')
    run('predict.py')
