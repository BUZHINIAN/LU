from pathlib import Path
from docx import Document

from copy import deepcopy
from io import BytesIO
from docx.shared import Pt,Cm,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import re,zipfile

A=Path(__file__).resolve().parent.parent
src=next((A/'thesis').glob('硅基*选型*.docx'))
d=Document(src)
ps=d.paragraphs
assert ps[629].text=='4.9 本章小结'
def ch(i,s,st=None):
 p=ps[i]
 assert not p._p.xpath('.//w:object|.//w:drawing|.//m:oMath|.//w:fldChar'),(i,p.text)
 ts=p._p.xpath('.//w:t')
 if len(ts):
  ts[0].text=s
  for t in ts[1:]: t.text=''
 else: p.add_run(s)
 if st: p.style=st
 return p
def block(z):
 for i,t in z.items(): ch(i,t)
def add(i,s,style='Normal'):
 p=ps[i].insert_paragraph_before(s,style)
 if style in ['Heading 2','标题 31','Table Caption']: p.paragraph_format.keep_with_next=True
 if style in ['Figure Caption','Table Caption']: p.paragraph_format.keep_together=True
 return p
def photo(i,x,w=15.65,new=True,cap=''):
 p=add(i,'','Figure') if new else ps[i]
 p.clear()
 p.alignment=Align.CENTER
 f=p.paragraph_format
 f.first_line_indent=Cm(0)
 f.line_spacing=1.0
 f.keep_with_next=True
 f.space_before=Pt(5)
 f.space_after=Pt(2)
 if isinstance(x,str): x=str(pdir/(x+'.png'))
 elif isinstance(x,Path): x=str(x)
 p.add_run().add_picture(x,width=Cm(w))
 if cap:add(i,cap,'Figure Caption')


import csv

setp=ch
def heading(i,s):
 old=ps[i].text
 hits=[p for p in ps[39:133] if p.text.split('\t')[0]==old];assert len(hits)==1,(i,old)
 ts=hits[0]._p.xpath('.//w:hyperlink//w:t');assert len(ts)>=2
 ts[0].text=s
 for t in ts[1:-1]:t.text=''
 setp(i,s)

out=A/'SAW-PRNet'
pdir=out/'figures'
title='硅基铝膜激光超声无损测厚与SAW-PRNet波形校正研究'
dest=out/(title+'.docx')
d.core_properties.title=title
for s in d.sections:
 for r in s.header.paragraphs[0].runs:
  if r.text=='基于激光超声表面波的硅基铝膜无损测厚研究':r.text=title
chap='4 SAW-PRNet膜厚反演与数值评价'
d.sections[10].even_page_header.paragraphs[0].runs[1].text=chap[2:]
for i,new in [(455,chap),(472,'4.2 SAW-PRNet与直接回归对照'),(474,'4.2.3 预训练编码与低秩适配'),(481,'4.2.4 连续膜厚回归与频率一致性'),(557,'4.6 通用编码器对照与接收量选择'),(629,'4.10 本章小结')]:heading(i,new)
def renum(s):
 return re.sub(r'图4\.([2-9])(?!\d)',lambda m:'图4.'+str(int(m.group(1))+1),s).replace('图4.7 峰频测厚与波形校正','图4.7 通用编码器残差回归对照').replace('图4.10 训练步数与扰动对测厚误差的影响','图4.10 更新步数与扰动效应')
for i,q in enumerate(ps):
 if i>=194 and renum(q.text)!=q.text:ch(i,renum(q.text))
 if 150<=i<=157:
  ts=q._p.xpath('.//w:hyperlink//w:t')
  ts[0].text=renum(q.text.split('\t')[0])
  for t in ts[1:-1]:t.text=''
block({
4:'硅基铝膜激光超声无损测厚与',
5:'SAW-PRNet波形校正研究',
26:'（2）对25种膜厚进行有限元模拟，选取其中20种按膜厚分组开展五折交叉验证。以加权表面斜率近似光偏转接收量，提出声表面波峰频参照网络（SAW-PRNet）。网络根据待测波形相对于同峰频参照的谱形差异和包络自相关差异，估计三次标定的膜厚残差。时间伸缩、触发时移及噪声共同作用时，平均绝对误差由0.05673 μm降至0.02332 μm。对未施加扰动的斜率信号，三次标定误差更小。',
28:'实测波形与同峰频仿真参照的差异超出训练样本覆盖范围，SAW-PRNet未减小主扫描相对标称厚度的偏差。全局矩阵反查结果反映了给定材料参数及传播方向下与标称值的一致性，局部测厚准确度尚需同位置独立测量验证。',
29:'关键词：激光超声，硅基铝膜，无损测厚，声表面波，光偏转，SAW-PRNet',
34:'(2) Finite element simulations covered 25 thicknesses. Five-fold cross-validation grouped the data by thickness for 20 of them. Using weighted surface slope to approximate optical beam deflection, we developed the Surface Acoustic Wave Peak-Referenced Network (SAW-PRNet). It estimates a correction to cubic calibration from differences in spectral shape and envelope autocorrelation relative to a simulated reference at the same peak frequency. Under combined time scaling, trigger jitter and noise, the mean absolute error fell from 0.05673 to 0.02332 μm. Cubic calibration alone was more accurate on unperturbed signals.',
36:'The measured waveforms differed from their simulated references more than any training example did. SAW-PRNet increased the deviation from nominal thickness on the main scan. The global matrix estimates indicate agreement with the nominal value under the assumed propagation direction and material properties. Local accuracy requires independent measurements at the same positions.',
37:ps[37].text.replace('waveform correction','SAW-PRNet'),
253:'与Schmitz等的涂层厚度分类任务相比，Feng等以各层厚度为连续预测量，利用多层传递矩阵建立Al–Cu梯度板层厚与Lamb波频率的数据库。他们从二维傅里叶谱中提取指定波数下的多模态频率，结合总厚度先验，利用基于Transformer的MLLPT模型反演各层厚度，并在三件样品上开展初步验证[65,66]。',
254:ps[254].text.split('本文的直接')[0]+'[67]',
267:'（3）针对峰位偏移引起的膜厚误差，提出声表面波峰频参照网络（SAW-PRNet）。以有限元峰频标定提供膜厚初值，利用同一峰频下谱形与波包持续特征的差异估计修正量。按膜厚分组验证两类特征各自的贡献，并检查校正对未扰动信号的影响。',
269:ps[269].text.replace('第4章比较各反演方法的数值误差。第5章给出实测膜厚分布及方法间差异。','第4章建立SAW-PRNet并分析峰频标定与波形校正的误差。第5章给出激光超声实测膜厚分布，检查仿真校正模型的适用范围。'),
457:'全局矩阵法给出指定材料参数和传播方向下的理论频厚关系。对有限元信号，本文另以训练厚度的峰频拟合三次标定曲线，并在此基础上构建声表面波峰频参照网络（Surface Acoustic Wave Peak-Referenced Network，SAW-PRNet）。网络只估计标定后剩余的膜厚偏差。为检验这一设计，分别比较直接反演膜厚、利用通用编码器估计残差以及按峰频选取参照后估计残差的结果。三者的评价量均为膜厚误差。',
473:'为检验波形本身能提供多少膜厚信息，另设直接从波形估计膜厚的对照。相邻厚度造成的周期差异可随振荡周期数增加而累积为相位差，故采用时序编码器MOMENT关联波包前后的片段。固定划分仅含16种训练厚度，分别考察冻结与局部调整编码器的结果。图4.3给出这一对照的结构。'
})
add(255,'本文同样以连续膜厚为反演目标。采用固定周期光栅和单点光偏转检测时，可稳定提取的候选峰有限，缺少Feng等所用的多阶模态频率序列。若同一峰频既可能来自膜厚变化，也可能来自波包截取位置的变化，便需要比较峰值附近的谱形和波包随时间的变化。为此，本文保留峰频给出的厚度初值，再由波形与同峰频参照之间的差异估计偏差。')
h42a='4.2.1 峰频标定与参照构造'
h42b='4.2.2 双分支残差校正'
fig42='图4.2 SAW-PRNet结构'
add(473,h42a,'标题 31')
add(473,'若候选峰向低频移动，按第三章的频厚关系将得到较大的膜厚估计。当邻峰增强或波包截断也使峰位降低时，直接按峰位换算会把部分信号变化归入膜厚。图4.2所示方法先用峰频确定初值，再比较具有相同峰频的两条波形。这样，网络需要解释的是给定峰频以后仍存在的形态差异。')
photo(473,'Fig4_2',cap=fig42)
add(473,'波形校正采用光斑加权表面斜率，取120 ns时间窗。信号去均值并按均方根归一化后，加余弦渐变比例为0.2的Tukey窗，保留原采样间隔并补零至65536点。在120～220 MHz内搜索峰值，对峰顶及相邻两点的对数幅值作抛物线插值，得到候选峰频。用本折训练组未扰动记录的峰频及已知膜厚拟合三次多项式，代入候选峰频得到膜厚初值。上述处理与第4.1节用于直接回归对照的法向位移记录分开进行。')
add(473,'将同一时间窗的信号统一为512点。第一支路以各自的峰频为中心，在两侧各40 MHz内每隔1 MHz计算加窗傅里叶幅值，以中心幅值归一化，得到81个谱形分量。将峰顶对齐后，两侧幅值的不对称性和邻峰相对强度得到保留。1 MHz为谱形的取样间隔，频率分辨能力仍受120 ns观测时长和窗函数限制。')
add(473,'第二支路取希尔伯特解析信号的模作为包络。将包络与延迟后的自身逐点相乘并在重叠区求和，再除以零延迟时的平方和。延迟从4点至256点，每隔4点取值，得到64个自相关分量。包络衰减越快，较长延迟下的重叠通常越小。该支路减弱了对载波初相位的依赖，同时保留波包持续时间和多波包间隔的信息。两组特征来自同一条A扫，不能视为两条独立的频散约束。')
add(473,'将训练组未扰动记录按峰频排序，每个节点保存上述两组特征。在待测峰频两侧各取最近的节点，按待测峰频在两节点间的相对位置对各分量线性插值。超出节点范围时沿最近两点连线延伸并单独标记。验证厚度及其派生波形均不参与标定和参照构造。')
add(473,h42b,'标题 31')
add(473,'分别以当前谱形和包络自相关减去相应的参照向量。两组差值各自除以该组在训练记录及全部分量上的均方根，以免数值尺度较大的一组主导训练。此处保留差值的零点。两个无偏置线性层分别将81维和64维差值映射至12维，经双曲正切函数激活后拼接为24维向量。融合层将其压缩至8维，经相同激活函数和单输出线性层得到归一化修正量。')
add(473,'以仿真设定膜厚减去三次标定初值作为残差标签，用训练抽样权重计算的残差均方根进行缩放。预测时乘回该尺度，将修正量与初值相加，得到以微米表示的连续膜厚。网络共有1940个可训练参数。各层均省去偏置，且双曲正切函数在原点取零，因此当两组差值都为零时，校正量严格为零。未参与训练的膜厚即使没有附加扰动，插值参照也可能与其实际波形存在差异，故这一性质不能保证所有未扰动波形的误差均不增加。')

h49='4.9 SAW-PRNet的消融与误差分析'
fig411='图4.11 SAW-PRNet校正误差'
tab415='表4.15 复合扰动下的校正结果'
add(629,h49,'Heading 2')
add(629,'第4.8节的多尺度卷积模型降低了复合扰动下的平均误差，却在7.8 μm处进一步放大了低估偏差。为检验按峰频选取参照能否改善校正方向，在同一批信号上比较四种设置。第一种用训练组未扰动特征的均值作统一参照，保留两个分支。第二种和第三种分别将包络分支或谱形分支的输出置零。第四种为图4.2的完整网络。每种设置均重新训练，验证时使用同一厚度划分及扰动记录。')
add(629,'每折以16种膜厚训练，余下4种膜厚验证。对每种训练膜厚，保留1条原始记录，另生成频移、时间伸缩及复合扰动记录各32条。每次更新从每种厚度抽取1条，原始记录的抽取概率为0.25，其余概率均分给96条派生记录。这样可使各厚度在每批数据中占相同权重，同时避免原始波形被大量派生记录淹没。材料参数扰动通过理论频移作用于已有波形，未逐组重新求解有限元模型。')
add(629,'采用平滑L1损失，使小残差区间保持连续梯度，减小少数大偏差记录对更新的影响。用AdamW分开控制自适应梯度更新和权重衰减，衰减系数为0.0001，梯度范数上限为1。前100步将学习率线性升至0.001，此后按余弦曲线降至0.0001。各模型固定更新2000步，采用随机种子42、2026和3407，取最后一步参数。由于网络设计参考了先前的分组验证结果，下述数据用于比较模型机制，仍需在独立数据上检验。')
def metric():
 with (A/'models/saw_prnet/metrics.csv').open(encoding='utf-8-sig') as f:
  return {r['model']:r for r in csv.DictReader(f) if r['condition']=='noise_jitter'}
rows=[['方法','MAE / μm','标准差 / μm','最大误差 / μm','改善厚度数']]
for k,label in [('cubic','三次标定'),('os_attachment_mix','多尺度卷积'),('global','统一均值参照'),('spectrum','仅谱形'),('envelope','仅包络自相关'),('both','SAW-PRNet')]:
 r=metric()[k]
 assert int(r['n'])==320
 fmt=lambda k:f"{float(r[k]):.5f}"
 rows.append([label,fmt('mae'),'—' if k=='cubic' else fmt('sd'),fmt('max_error'),'—' if k=='cubic' else r['wins']+'/20'])
add(629,tab415,'Table Caption')
t=d.add_table(rows=len(rows),cols=5)
t.alignment=WD_TABLE_ALIGNMENT.CENTER
t.autofit=False
for j,w in enumerate([3.55,2.63,2.93,3.30,2.95]):t.columns[j].width=Cm(w)
for n,row in enumerate(t.rows):
 tr=row._tr.get_or_add_trPr()
 tr.append(OxmlElement('w:cantSplit'))
 if not n:tr.append(OxmlElement('w:tblHeader'))
 for j,c in enumerate(row.cells):
  c.width=t.columns[j].width
  p=c.paragraphs[0];p.alignment=Align.CENTER
  pf=p.paragraph_format
  pf.first_line_indent=Pt(0);pf.line_spacing=Pt(17);pf.space_before=pf.space_after=Pt(1)
  pf.keep_with_next=n<len(rows)-1
  run=p.add_run(rows[n][j]);run.font.size=Pt(10);run.bold=n==0;run.font.name='Times New Roman'
  run._r.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'宋体')
  bs=OxmlElement('w:tcBorders')
  for side in ['top','bottom','left','right']:
   b=OxmlElement('w:'+side)
   on=(n==0 and side in ['top','bottom']) or (n==len(rows)-1 and side=='bottom')
   b.set(qn('w:val'),'single' if on else 'nil')
   b.set(qn('w:sz'),'6' if n==0 and side=='bottom' else '10')
   b.set(qn('w:color'),'000000');bs.append(b)
  c._tc.get_or_add_tcPr().append(bs)
ps[629]._p.addprevious(t._tbl)
add(629,'表4.15汇总20种验证厚度各16条复合扰动记录的折外结果。先按随机种子分别计算320条记录的MAE，再求均值和样本标准差。最大误差取所有记录及种子中的最大绝对误差。改善厚度数按各厚度下跨扰动和种子平均的绝对误差低于三次标定的厚度数统计。各派生记录共享原始波形，因此独立的膜厚分组仍为20组。')
add(629,'以统一均值为参照时，不同膜厚的波形本身就有差异，网络还须区分膜厚和扰动各自引起的变化。改为同峰频参照后，MAE由0.03361 μm降为0.02332 μm。单独使用谱形或包络自相关时，MAE分别为0.03006和0.02906 μm。两分支联合使用时相对三次标定降低58.9%，最大绝对误差由0.12650 μm降至0.10939 μm。去除峰频超出训练节点范围的33条记录后，余下287条记录的对应MAE为0.05639和0.02335 μm。')
photo(629,'Fig4_11',cap=fig411)
add(629,'图4.11中各厚度的平均误差均有下降，但记录之间的改进幅度不同。以第4.8节中7.8 μm的第36号材料组合为例，三次标定值为7.6773 μm，多尺度卷积校正后三次预测的均值为7.6634 μm。SAW-PRNet的三次预测均值为7.7559 μm，修正方向与原有低估偏差相反，仍低估0.0441 μm。仅使用包络自相关时，该条记录的均值为7.7828 μm，说明联合分支的平均优势并不意味着逐条最优。')
add(629,'未加扰动时，三次标定与SAW-PRNet的MAE分别为0.00052和0.00629 μm。仅加入20 dB噪声时，两者分别为0.00378和0.02068 μm。前者的误差本已较小，验证厚度的参照插值偏差及噪声引起的谱形波动仍会产生非零修正。单独改变光斑半径至10 μm时，网络的MAE为0.05473 μm，也高于第4.8节的增强小波模型。后续应分别控制噪声、波包截取位置和光斑半径，用独立记录确定何时保留峰频初值，再检验该选择能否降低最大误差。')
ch(632,'加入同峰频参照后，SAW-PRNet利用谱形和包络自相关估计膜厚残差。在时间伸缩、时移及噪声共同作用下，三次标定的MAE由0.05673 μm降至0.02332 μm。未加扰动或仅加入噪声时，波形校正增大了误差。由此，实测反演还需判断接收信号与仿真参照之间的差异是否落在训练范围内。')
h537='5.3.7 SAW-PRNet实测反演与适用范围'
fig511='图5.11 实测波形与仿真参照'
add(724,h537,'标题 31')
add(724,'用20种开发厚度重新拟合三次标定曲线和同峰频参照，以第四章的3个随机种子分别训练SAW-PRNet。对各测点41.8～161.8 ns内的光偏转电压提取峰频、谱形及包络自相关。将三次预测的平均值作为该位置的校正结果。标称厚度7 μm只用于计算偏差，未参与网络训练、参照选择或模型筛选。')
add(724,'为检查仿真参照能否描述实测信号，将两组经训练尺度归一化的特征差值拼接为145维向量。取其欧氏范数与训练记录中最大范数的比值，称为差异比。比值大于1说明该向量的长度已超过训练记录的最大值。比值小于1仅表示长度未越界，仍可能出现训练中未见过的特征组合。该指标用于诊断输入差异，不能换算为膜厚置信区间。')
photo(724,'Fig5_11',cap=fig511)
add(724,'主扫描200个位置的峰频均位于训练节点范围内。图5.11(a)、(b)表明，峰顶对齐后，峰周幅值和包络自相关仍存在差异。图5.11(c)中差异比为4.99～27.78，中位数为10.17。谱形分量在差值向量平方和中的占比中位数为59.2%。四批扫描共498条记录的差异比均超过1，表明仅依据峰频区间筛选不能保证波形校正适用。')
add(724,'如图5.11(d)所示，主扫描的斜率三次标定结果中位数为6.7759 μm，经网络校正后为6.7152 μm。以7 μm为参考，校正后中位数绝对误差为0.2848 μm，相对误差为4.07%，逐点平均绝对误差由0.2212 μm增至0.2835 μm。这里完整统计了所有位置的网络输出。鉴于输入差异和标称偏差均较大，本次扫描采用全局矩阵反查的7.0132 μm作为条件估计。')
add(724,'为分离采样间隔的影响，将20条原始仿真斜率信号由0.1 ns间隔每隔一点取样，得到与实验一致的0.2 ns间隔，并按同一流程重新提取特征。差异比为0.458～0.477，仍低于1。该对照说明单独改变采样间隔不足以重现实测差异。仿真探测点距参考线源159.39 μm，而实验源检距离至少为1 mm。传播距离、激励方式及接收带宽均可能改变波包和谱形。应先按实测距离计算波场，测定接收系统频率响应，再逐项加入光斑平均和带宽限制，比较各步的差异比及同位置厚度偏差。')
ch(725,'主扫描以标称厚度7 μm为参考，全局矩阵反查的中位数绝对误差为0.0132 μm，逐点MAE为0.0647 μm。斜率三次标定、频移增强小波校正和SAW-PRNet的逐点MAE分别为0.2212、0.1262和0.2835 μm。实测谱形和包络特征超出训练样本的覆盖范围，仿真中的校正收益未在本次扫描中复现。上述误差包含样片本身厚度不均匀的影响。')
ch(732,'（3）提出声表面波峰频参照网络SAW-PRNet。按峰频插值得到参照谱形和包络自相关，利用两者相对参照的差值校正膜厚初值。按20种膜厚分组进行五折验证，复合扰动下三次标定、多尺度卷积校正和SAW-PRNet的MAE分别为0.05673、0.05153及0.02332 μm。未扰动斜率信号上的三次标定误差更小，校正收益取决于扰动类型。')
add(734,'（5）四批实测波形的特征差异均超出训练样本的最大值。主扫描经SAW-PRNet校正的膜厚中位数为6.7152 μm。采样间隔对照未能重现实测差异，后续验证需优先统一仿真和实验的传播距离及接收条件。')
ch(738,'（4）在接收条件一致的独立记录上，分别改变噪声、触发时移及光斑半径。用开发组确定是否采用波形校正的规则并固定模型，再对未参与模型设计的样片比较峰频初值、SAW-PRNet校正值及全局矩阵反查值。对差异比超过训练范围的记录单独报告数量和误差，检查局部低估是否集中在厚膜端。')

def nav(index,label,num):
 target=next(q for q in d.paragraphs if q.text==label)
 key='_TocSAWPRN'+str(num)
 start=OxmlElement('w:bookmarkStart');start.set(qn('w:id'),str(6500+num));start.set(qn('w:name'),key)
 end=OxmlElement('w:bookmarkEnd');end.set(qn('w:id'),str(6500+num))
 target._p.insert(1,start);target._p.append(end)
 v=deepcopy(ps[{83:84,107:108,167:166}.get(index,index)]._p)
 for att in list(v.attrib):
  if att.endswith('paraId') or att.endswith('textId'):del v.attrib[att]
 hyper=v.xpath('.//w:hyperlink')[0]
 hyper.set(qn('w:anchor'),key)
 for n in v.xpath('.//w:instrText'):
  if 'PAGEREF' in str(n.text):n.text=' PAGEREF '+key+' \\h '
 txt=v.xpath('.//w:hyperlink//w:t')
 txt[0].text=label
 for text in txt[1:-1]:text.text=''
 txt[-1].text='—'
 for fld in v.xpath('.//w:fldChar[@w:fldCharType="begin"]'):fld.set(qn('w:dirty'),'true')
 ps[index]._p.addnext(v)
for num,(idx,label) in enumerate([(83,h42b),(83,h42a),(107,h49),(122,h537),(149,fig42),(157,fig411),(186,tab415),(167,fig511)]):nav(idx,label,num)
settings=d.settings.element
if settings.find(qn('w:updateFields')) is None: settings.append(OxmlElement('w:updateFields'))
settings.find(qn('w:updateFields')).set(qn('w:val'),'true')
for para in d.paragraphs:
 if para.style.name in ['Figure Caption','Table Caption']:
  for run in para.runs:
   run.font.name='Times New Roman'
   run._r.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'宋体')
# Cached pages for this exact revision from Word's adjusted page number at each bookmark.
pagefile=out/'notes/word_pages.csv'
if pagefile.exists():
 with pagefile.open(encoding='utf-8-sig') as f:pages={r['key']:r['page'] for r in csv.DictReader(f)}
 count=0
 for q in d.paragraphs:
  anchors=q._p.xpath('.//w:hyperlink/@w:anchor')
  if not anchors or not q.style.name.startswith('toc '):continue
  nodes=q._p.xpath('.//w:hyperlink//w:t')
  assert anchors[0] in pages and len(nodes)>1
  nodes[-1].text=pages[anchors[0]]
  count+=1
 assert len(pages)==count==156
 settings.find(qn('w:updateFields')).set(qn('w:val'),'false')
 for fld in d._element.xpath('.//w:fldChar[@w:dirty]'):fld.set(qn('w:dirty'),'false')
d.save(dest)
new=Document(dest);old=Document(src)
def refs(doc):
 pp=[p.text for p in doc.paragraphs];return pp[pp.index('参考文献'):]
assert refs(old)==refs(new)
def objects(path):
 with zipfile.ZipFile(path) as f:
  assert f.testzip() is None
  return {k:f.read(k) for k in f.namelist() if k.startswith('word/embeddings/')}
assert objects(src)==objects(dest)
assert len(new.tables)==len(old.tables)+1 and len(new.inline_shapes)==len(old.inline_shapes)+3
print('Word',dest.name,len(new.paragraphs),len(new.tables),len(new.inline_shapes),len(objects(dest)))
for key in [h42a,h42b,h49,h537,tab415,fig42,fig411,fig511,chap]:
 assert sum(p.text.split('\t')[0]==key for p in new.paragraphs)==2,key
