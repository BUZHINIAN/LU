"""Paired architecture ablations under the same data, folds and epoch budget."""
from pathlib import Path
import csv,json,sys,shutil,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
from train import csv_write

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    folders={'both':'small_sample_heads','spectrum':'ablation_spectrum','envelope':'ablation_envelope','global':'ablation_global'}
    records=[];runs=[]
    for mode,name in folders.items():
        p=ROOT/'outputs'/name
        run=json.loads((p/'run.json').read_text(encoding='utf-8'));runs.append(run)
        assert run['status']=='completed' and run['mode']==mode
        for r in read(p/'metrics.csv'):records.append(dict(mode=mode,**r))
    for run in runs[1:]:
        for k in ('epochs','folds','seeds','data_sha256','protocol','code_sha256'):assert run[k]==runs[0][k],k
    out=ROOT/'outputs/ablation_summary';out.mkdir(exist_ok=True)
    csv_write(out/'all_metrics.csv',records)
    labels={'both':'Full','spectrum':'Spectrum only','envelope':'Envelope only','global':'Global reference'}
    plt.rcParams.update({'font.family':'Times New Roman','font.size':10.5,'axes.titlesize':12,'svg.fonttype':'none','pdf.fonttype':42})
    # Original heads only: no conflation of branch ablation with head replacement.
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    for ax,cond,title in zip(axes,['nominal','noise_jitter'],['(a) Nominal','(b) Mixed perturbations']):
        rs=[next(r for r in records if r['mode']==m and r['condition']==cond and r['model']=='original') for m in folders]
        pos=np.arange(4)
        ax.bar(pos,[float(r['mae_um']) for r in rs],yerr=[float(r['seed_sd_um']) for r in rs],
               capsize=3,color=['#165b8c','#42949e','#c69c56','#9a78ae'],width=.6)
        ax.set_xticks(pos,[labels[m] for m in folders],rotation=20,ha='right')
        ax.set(ylabel='MAE (μm)',title=title)
        ax.tick_params(direction='in',top=True,right=True)
    for ext in ['png','pdf','svg']:fig.savefig(out/('ablation.'+ext),dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    lines=['# 同协议分支消融','',
           '四种结构均使用原线性回归头；外层 5 折、3 种子、120 epoch、相同增强数据和划分。数值为 MAE（μm），± 为种子间标准差，不是总体精度置信区间。','',
           '| 结构 | 标称 | 混合扰动 |','|---|---:|---:|']
    for mode in folders:
        s=[next(r for r in records if r['mode']==mode and r['condition']==c and r['model']=='original') for c in ['nominal','noise_jitter']]
        lines.append('| '+labels[mode]+' | '+' | '.join(f"{float(r['mae_um']):.6f} ± {float(r['seed_sd_um']):.6f}" for r in s)+' |')
    lines+=['','Full 为频谱形状与包络自相关双分支。Spectrum only / Envelope only 将另一分支置零；Global reference 保持双分支，但用训练标称特征均值替代按峰频插值参考。它们是当前网络的真实消融，不是 ASB+ICB、OS-block、小波三种旧候选的重命名。','',
            '单分支对照保留相同模块实例并置零分支，因而不是参数量严格匹配的模型容量研究。所有模式的其他回归头结果也保存在 all_metrics.csv 中，不能只择优展示。']
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # Lightweight, versioned evidence; tensor weights and full plots stay in outputs.
    evidence=ROOT/'docs/run_evidence';evidence.mkdir(exist_ok=True)
    checks=[]
    for mode,name in folders.items():
        dest=evidence/mode;dest.mkdir(exist_ok=True)
        for filename in ['run.json','metrics.csv','metrics_by_seed.csv','inner_selection.csv','curve_means.csv','evaluation.json']:
            source=ROOT/'outputs'/name/filename
            shutil.copy2(source,dest/filename)
        for p in sorted((ROOT/'outputs'/name).rglob('*')):
            if p.is_file():
                checks.append(dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    shutil.copy2(out/'README.md',ROOT/'docs/同协议消融结果.md')
    shutil.copy2(out/'all_metrics.csv',evidence/'ablation_metrics.csv')
    csv_write(evidence/'artifact_manifest.csv',checks)
    print('\n'.join(lines),flush=True)

if __name__=='__main__':main()

