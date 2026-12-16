from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
import csv
P=Path(__file__).resolve().parent.parent
V=P/'models/figure46'
def read(name):
 with (V/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def G(x):return HexColor(x)
for n,file in [('Hei','simhei.ttf'),('Song','simsun.ttc'),('Num','times.ttf')]:
 pdfmetrics.registerFont(TTFont(n,str(Path('C:/Windows/Fonts')/file),subfontIndex=0))
W,H=A4
out=P/'三种编码器_结果摘要.pdf'
c=canvas.Canvas(str(out),pagesize=A4)
c.setTitle('硅基铝膜测厚｜三种编码器与材料参数增强试验')
ink='#182F48';muted='#46627A';green='#006D61';accent='#135A99';faint='#F1F6FA'
def txt(x,y,t,size=11,font='Song',col=ink,align='left'):
 c.setFont(font,size);c.setFillColor(G(col));{'left':c.drawString,'right':c.drawRightString,'center':c.drawCentredString}[align](x,H-y,t)
def line(y,color='#C8D9E5',thick=.65):
 c.setStrokeColor(G(color));c.setLineWidth(thick);c.line(36,H-y,W-36,H-y)
def textrow(y,st,size=11,leading=17):
 buf=''
 for cc in st:
  if pdfmetrics.stringWidth(buf+cc,'Song',size)>W-74:
   txt(37,y,buf,size);y+=leading;buf=''
  buf+=cc
 if buf:txt(37,y,buf,size)
 return y
def head(j,title,subtitle):
 txt(36,32,'硅基铝膜激光超声无损测厚研究    /    图 4.6 三种编码器复核',10.5,'Hei',accent)
 txt(W-36,32,'2026.12.13     /     0'+str(j),10,'Num',muted,'right');line(43,accent,1.5)
 txt(36,76,title,21,'Hei');textrow(100,subtitle,11.4,17)
 line(805);txt(36,821,'数据索引与训练设置见归档 README.md',9,'Song',muted);txt(W-36,821,'Al / Si   •   22.77 μm',9,'Num',muted,'right')
def table(y,labels,widths,rows,hi=False,step=20):
 x=36
 c.setFillColor(G(ink));c.rect(36,H-y-24,W-72,24,fill=1,stroke=0)
 for u,w in zip(labels,widths):
  txt(x+w/2,y+16,u,10,'Hei','#FFFFFF','center');x+=w
 for a,row in enumerate(rows):
  yi=y+24+a*step
  if a%2==0:
   c.setFillColor(G(faint));c.rect(36,H-yi-step,W-72,step,fill=1,stroke=0)
  x=36
  for b,(u,w) in enumerate(zip(row,widths)):
   best=hi and b>0 and float(u)==min(map(float,row[1:]))
   txt(x+7 if not b else x+w/2,yi+step*.69,u,10.0 if b else 10.3,'Hei' if best else 'Num' if b else 'Song',green if best else ink,'left' if b==0 else 'center')
   x+=w
 line(yi+step)
def pic(name,y,h):
 c.drawImage(str(V/(name+'.png')),36,H-y-h,W-72,h,preserveAspectRatio=True,anchor='c')
models=['tsla_attachment','os_attachment','wavelet_attachment']
names=['ASB + ICB','OS-block','自适应小波']
d=read('scores.csv')
def get(cond,key):
 return '%.5f'%float(next(r['MAE_um'] for r in d if r['condition']==cond and r['model']==key))
head(1,'波形校正对测厚误差的影响','先用三次标定得到初始膜厚，再用一种编码器预测厚度修正量。固定标定曲线和回归头，比较材料参数增强后各编码器在不同扰动下的折外误差。')
txt(36,148,'五折平均绝对误差（μm）',13,'Hei',accent)
lab=['原始斜率','保持包络的频移','时间伸缩','伸缩、时移与噪声','光斑半径 3 μm','光斑半径 10 μm','时间窗后移 2 ns','仅加 20 dB 噪声']
conditions=['nominal','shift','dilation','noise_jitter','spot3','spot10','late2','noise20']
table(161,['验证条件','三次标定']+names,[135,94,101,94,99],[[l]+[get(k,m) for m in ['cubic']+[s+'_aug' for s in models]] for l,k in zip(lab,conditions)],True)
txt(36,361,'绿色为行内最小值。三种编码器均为增强组，未增强对照见论文表 4.14。',9.8,'Song',muted)
pic('Fig4_9',373,218)
txt(36,618,'结果如何解读',13,'Hei',accent)
textrow(641,'保持包络的模拟频移下，OS-block 在三种编码器中的平均误差最低。时间伸缩时，自适应小波将三次标定的平均误差降低约 24.9%。加入触发时移和噪声后，三种增强模型的平均误差均高于标定。')
textrow(690,'独立改变探测光斑半径至 10 μm 时，小波模型在 20 种厚度中的 19 种上降低了平均误差，但最大绝对误差从 0.09185 增至 0.12420 μm。')
line(729)
textrow(749,'试验覆盖 20 种开发厚度，按厚度五折划分，每次更新 2000 步。用全局矩阵计算杨氏模量、泊松比和密度各在 ±1% 范围内变化造成的频移。派生波形不等于改变材料参数后重新求解的瞬态有限元波形。',10.4,15)
c.showPage()
head(2,'实测膜厚与模型间差异','四批扫描共 498 条输入。主扫描为 11 月 9 日第 3 批的 200 个位置。先对每个位置的三次训练输出求平均，再统计各位置的中位数和四分位区间。')
txt(36,148,'主扫描的膜厚估计（μm）',13,'Hei',accent)
D=read('scan_summary.csv')
def row(k,label):
 r=next(r for r in D if r['scan']=='20261109/take03' and r['model']==k)
 return [label]+['%.4f'%float(r[z]) for z in ['median_um','Q1_um','Q3_um']]+['%.5f'%float(r['median_sd_um']) if k.endswith(('_nom','_aug')) else '—']
table(161,['方法及训练数据','中位数','第一四分位数','第三四分位数','种子间标准差*'],[150,78,96,96,103],[row('conditional_011_um','全局矩阵反查'),row('cubic','斜率三次标定')]+[row(m+s,n+'，'+t) for m,n in zip(models,names) for s,t in [('_nom','原始'),('_aug','增强')]])
txt(36,361,'* 逐位置计算三个随机种子的样本标准差，再取中位数。该项只反映训练初始化的影响。',9.8,'Song',muted)
pic('Fig5_10',373,218)
txt(36,616,'三种模型的实测差异',13,'Hei',accent)
textrow(639,'四批共 498 个位置中，增强 ASB + ICB、OS-block 和自适应小波分别有 4、5 和 0 个预测超出 6～8 μm。主扫描三种增强模型的种子间标准差中位数均高于各自的原始训练结果。')
textrow(685,'在固定 [011] 假设下，全局矩阵反查的中位数为 7.013 μm。与标称值 7 μm 的差异只能用于标称一致性分析。显微镜截面约 7.7 μm 来自另一块样片，无法用于判定这批扫描的绝对误差。')
line(729)
textrow(749,'后续验证优先采用同片同位置的独立厚度参考，并在 6、7、8 μm 处改变材料参数重新计算有限元波形。建议同时记录光斑半径和触发基准，分别报告平均误差、端点误差及区间外预测数。',10.4,15)
c.save()
print(out,out.stat().st_size)