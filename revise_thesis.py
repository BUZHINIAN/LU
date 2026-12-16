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
src=next((A/'earlier').glob('*三种*修订稿*.docx'))
dest=A/'thesis'/'硅基铝膜激光超声无损测厚研究_20261213.docx'
d=Document(src)
ps=d.paragraphs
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

updates={
4:'基于激光超声表面波的',5:'硅基铝膜无损测厚研究',
24:'硅基铝膜的激光超声无损测厚利用声表面波频散建立频率与膜厚之间的关系。在固定光栅周期下，铝膜材料参数变化和接收信号中的邻峰竞争也会引起峰频变化，因而可能被误判为膜厚变化。针对6～8 μm硅基铝膜，本文结合全局矩阵计算、有限元模拟和光偏转实验，研究峰频对膜厚的灵敏度及反演误差的来源。',
26:'（2）计算25种膜厚的表面响应，选取其中20种按厚度开展五折交叉验证。对原始法向位移，峰频三次标定的平均绝对误差为0.000281 μm。为研究光偏转接收时波形对峰频偏差的补偿作用，进一步以光斑加权斜率建立标定曲线，利用波形估计厚度修正量。保持波包包络并施加理论频移时，多尺度卷积校正使平均绝对误差由0.05539 μm降至0.00284 μm。时间伸缩、触发时移和噪声同时存在时，三种增强编码器均未改善三次标定的平均绝对误差。',
27:'（3）对标称膜厚7 μm的样片进行光偏转扫描，200个位置的候选峰频中位数为165.921 MHz。全局矩阵反查和有限元斜率标定的膜厚中位数分别为7.013和6.776 μm。对同一位置分别取100、120和140 ns的时间窗，理论反查厚度极差的中位数为0.088 μm，最大值为1.722 μm。最大变化出现在相邻谱峰主次发生交换的位置。',
28:'在给定材料参数、传播方向和声表面波分支的条件下，固定周期峰频可用于连续反演膜厚。波形校正的效果取决于频移伴随的波包变化。实测结果可评价反演值与标称厚度的一致性，6～8 μm范围内的绝对测量误差尚需同位置独立测厚验证。',
29:'关键词：激光超声，硅基铝膜，无损测厚，声表面波，光偏转，波形校正',
32:'Laser-ultrasonic thickness measurements exploit the dispersion of surface acoustic waves in a film–substrate system. At a fixed grating period, changes in film properties or a switch between competing spectral peaks can mimic a thickness change. This study combines global matrix calculations, finite element simulations and optical beam deflection measurements to assess thickness sensitivity and sources of error for aluminum films on silicon from 6 to 8 μm.',
34:'(2) Surface responses were simulated at 25 thicknesses. Five-fold cross-validation grouped by thickness used 20 of these cases. Cubic calibration of peak frequency gave a mean absolute error of 0.000281 μm for unperturbed normal displacement. To approximate beam deflection, a separate calibration used the spatially weighted surface slope. When simulated frequency shifts preserved the envelope, a multiscale convolutional correction reduced the mean absolute error from 0.05539 to 0.00284 μm. None of the three augmented encoders improved on cubic calibration when time scaling, trigger jitter and noise were combined.',
35:'(3) A scan of 200 positions on a nominally 7 μm film yielded a median peak frequency of 165.921 MHz. Median estimates were 7.013 μm from global matrix inversion and 6.776 μm from finite element slope calibration. With 100, 120 and 140 ns windows, the median within-site range of global matrix estimates was 0.088 μm. The largest range, 1.722 μm, occurred where the dominant peak switched.',
36:'Peak frequency gives a continuous thickness estimate for specified material properties, propagation direction and wave branch. The benefit of waveform correction depends on changes in the wave packet. The scan permits comparison with the nominal thickness. Absolute accuracy across the interval requires independent measurements at matched locations.',
37:'Keywords: laser ultrasonics, aluminum film on silicon, nondestructive thickness measurement, surface acoustic waves, beam deflection, waveform correction',
206:'本文研究固定光栅周期下6～8 μm硅基铝膜的激光超声无损测厚。相邻膜厚产生的频移需与材料参数偏差、探测光斑及截窗引起的峰位变化相比较。为此，本文先求解声表面波的频厚关系，再利用已知几何厚度的有限元信号量化反演误差，最后对光偏转扫描信号逐点反演，分析各项误差来源在实测中的表现。',
267:'（3）以峰频标定为基准，检验波形能否补偿峰位偏差。分别考察时间窗、材料参数及探测光斑的影响，在相同验证厚度上比较校正前后的平均绝对误差与最大绝对误差，确定波形校正的适用条件。',
455:'4 声表面波峰频测厚与波形校正',
456:'在22.77 μm光栅周期下，按第三章的理论灵敏度估算，0.10 μm膜厚变化对应约0.71～0.88 MHz的频移。若改变接收光斑或截取时间窗也能使谱峰移动相近的幅度，仅凭峰频就难以判断变化来自膜厚还是观测条件。本章研究在保留峰频测厚关系的基础上，单点波形还能提供哪些有助于减小反演偏差的信息。',
457:'全局矩阵法给出特定材料参数和传播方向下的频厚关系。有限元信号还包含激励、传播及接收过程的影响，因而另用训练厚度的候选峰频拟合三次多项式，得到初始膜厚。直接波形回归用于检验舍去显式峰频后的预测能力。残差回归则保留初始膜厚，只估计其修正量。以有限元几何厚度为参考，若校正使平均误差降低而端点误差增大，还需结合最不利厚度判断其测量价值。',
458:'4.1 声表面波信号与厚度分组',
460:ps[460].text.replace('主模型使用','位移对照试验使用').replace('保存；','保存。'),
472:'4.2 波形直接回归对照',490:'4.3 对照试验与评价指标',500:'4.4 峰频标定与直接回归结果',
543:'4.6 峰频残差校正与接收量选择',544:'4.6.1 波形特征与厚度修正量',
572:'4.8 材料参数扰动下的测厚误差',
591:'4.8.4 不同波形特征的校正效果',
593:'以0～120 ns的加权斜率为输入，每折仅用16种训练厚度的原始记录建立三次标定。按第4.8.2节的规则抽样，三种编码器各采用原始和增强两种训练方式，每种设置使用3个随机种子和5个验证折，共训练90个模型。表4.10所用的接收量、增强方式和更新次数不同，材料频移增强的作用由表4.14同一行的配对结果评价。',
602:'原始位移信号的峰频已能较好地区分相邻厚度。缩短时间窗后，直接回归虽能减小平均绝对误差，却在8 μm处产生较大偏差。改用光斑加权斜率时，接收量变化本身会移动谱峰，需先按相同接收方式重新标定，再判断波形校正的作用。',
603:'保持波包包络、只移动载频时，多尺度卷积能利用峰频之外的波形信息减小测厚误差。核岭残差回归在该条件下也取得较低误差。时间伸缩、触发时移与噪声同时存在时，三种增强编码器均未降低三次标定的平均绝对误差。第五章因此保留全局矩阵反查和斜率标定两组结果，逐点比较波形修正量与实测信号对时间窗的敏感性。',
606:'本章研究如何由22.77 μm周期激发下的光偏转电压估计硅基铝膜厚度。先将单点波形与扫描剖面对照，检查主波包所在时段及邻峰竞争，再由候选峰频反查全局矩阵曲线，并与有限元斜率标定及波形校正结果比较。主扫描中的200个位置用于分析空间差异，同一位置改变时间窗所得的厚度变化用于评价处理方法的影响。',
518:ps[518].text.replace('图4.4(d)、(e)给出第37轮对应的预测值与残差。','图4.4(d)、(e)比较两种学习率设置下各自验证MAE最低轮次的预测值与残差，其中初始设置对应第37轮。'),
651:ps[651].text.replace('分别采用100','图5.7(c)中，分别采用100').replace('按位置计算三种厚度估计的极差','图5.7(d)按位置计算三种厚度估计的极差'),
622:'5.2.1 A扫、B扫与峰频分布',
623:'图5.2(a)为第101个位置的A扫，图5.2(b)将200个位置的去均值电压按样品平移量排列成B扫。虚线对应2.500 mm处的同一条记录。实测窗口为41.8～161.8 ns，横轴以窗口起点为零。各位置的主要振荡出现在相近时段，局部幅值有所差异。样品平移时激发与探测的间距保持不变，因此不能用该图的条带斜率计算传播速度。',
626:ps[626].text+'图5.3(c)标出第101个位置在完整记录中的分析窗口。图5.3(d)将各位置的幅值谱按120～220 MHz内的最大值归一化，白点标出逐点提取的候选峰频。',
680:'5.3.6 波形校正对实测膜厚的影响',
689:'对主扫描200个位置逐点反演，全局矩阵反查与斜率标定的中位数分别为7.013和6.776 μm，两者相差0.237 μm。改变时间窗时，同一位置的反查厚度极差中位数为0.088 μm，第2个位置因主峰切换达到1.722 μm。由此可见，局部厚度突变需结合原始波形和邻峰变化核查。三种增强编码器校正后的厚度中位数为6.718～6.881 μm。由于主扫描缺少同位置厚度参考，尚无法由修正量的大小判断实测误差是否减小。',
693:'本文针对6～8 μm硅基铝膜的无损测厚需求，采用22.77 μm光栅激发声表面波，通过光偏转检测表面响应。围绕膜厚变化能否从声学信号中分辨，依次研究了频厚关系、材料参数和接收方式引入的偏差、波形校正的适用条件及样片扫描结果。',
696:'（3）在有限元加权斜率信号中，若材料扰动仅表现为保留包络的载频变化，多尺度卷积校正使平均绝对误差由0.05539 μm降至0.00284 μm。时间伸缩条件下，自适应小波校正使平均绝对误差由0.05664 μm降至0.04252 μm。叠加触发时移和噪声后，三种增强编码器均未优于峰频标定。单一频移试验的改善不能直接推及实际样品。',
697:'（4）光偏转主扫描200个位置的峰频中位数为165.921 MHz。在假定传播方向及名义材料参数下，全局矩阵反查的厚度中位数为7.013 μm，与标称值7 μm相差0.013 μm。有限元斜率标定的厚度中位数为6.776 μm。三种窗长引起的逐点反查厚度极差中位数为0.088 μm。截面显微观察得到的约7.7 μm来自另一块样片，不能用于计算主扫描的测量误差。'}
titles=[
'IGBT芯片铝金属化层','铝膜台阶轮廓','硅基铝膜瑞利波频散','双层铝合金空间谐波与频散','激光超声测厚流程',
'周期热弹激发','全局矩阵组装','五线源空间谱','光偏转检测原理',
'仿真B扫与频率–波数谱','不同膜厚的A扫与频谱','频厚曲线与灵敏度','相邻膜厚的谱峰差异','截窗频移与带宽','材料参数与周期引起的频移',
'位移信号与厚度分组','直接回归对照模型','峰频标定误差','直接回归训练结果','截窗对反演误差的影响','峰频测厚与波形校正','逐厚度反演误差','不同扰动下的测厚误差','频移与时间伸缩下的校正误差',
'激光超声实验装置','实测与仿真A扫、B扫对比','实测频谱与峰频分布','窗长对峰频的影响','位移与斜率频谱','截窗与主峰切换','全局矩阵反演膜厚','逐点膜厚与修正量','直接回归与残差校正','批次差异与模型离散度']
idx=[i for i,p in enumerate(ps) if p.style.name=='Figure Caption']
assert len(idx)==len(titles)==34
def font(el):
 prop=el.get_or_add_rPr()
 f=prop.find(qn('w:rFonts'))
 if f is None:f=OxmlElement('w:rFonts');prop.insert(0,f)
 for k in list(f.attrib):
  if 'theme' in k.lower():del f.attrib[k]
 for k in ['ascii','hAnsi','cs']:f.set(qn('w:'+k),'Times New Roman')
 f.set(qn('w:eastAsia'),'宋体')
font(d.styles['Figure Caption'].element)
for i,tit in zip(idx,titles):
 s=ps[i].text
 num=re.match(r'图(\d+\.\d+)',s)[1]
 mark='（引自'+s.split('（引自')[1] if '（引自' in s else ''
 updates[i]='图'+num+' '+tit+mark
 path=A/'figures'/('Fig'+num.replace('.','_')+'.png')
 if path.is_file():
  assert ps[i-1]._p.xpath('.//a:blip') and not ps[i-1]._p.xpath('.//w:object')
  photo(i-1,path,w=15.55,new=False)
 for run in ps[i].runs:font(run._r)
 ps[i].paragraph_format.keep_together=True
 ps[i].paragraph_format.keep_with_next=False
for i,s in updates.items():
 key=ps[i].text
 if i>=195:
  for p in ps[39:195]:
   if key and p.text.split('\t')[0].strip()==key.strip():
    ts=p._p.xpath('.//w:hyperlink//w:t')
    if len(ts)>=2:
     ts[0].text=s
     for u in ts[1:-1]:u.text=''
     if i in idx:
      for rr in p._p.xpath('.//w:hyperlink//w:r'):font(rr)
 ch(i,s)
add(473,'将预训练时序编码器作为直接回归对照，目的是检验不显式提取峰频时，模型能否从短时波形中区分相邻厚度。固定划分只有16种训练厚度，因而限制参与更新的参数量，并比较随机冻结、预训练冻结和低秩适配三种设置。该对照评价预训练表征在有限元信号中的作用，实测适用性另由第五章分析。')
add(490,'式（4.4）的系数由训练组厚度和峰频拟合，膜厚损失与频率一致性项使用了同一组标定信息。当频厚曲线在局部近似线性时，频率误差随厚度误差按局部斜率缩放。因此，附加损失主要改变样本权重，不能为单周期观测增加独立的材料参数约束。')
add(545,'峰频提取只保留谱峰的位置。当两个谱峰幅值接近时，轻微截窗就可能改变最大峰的归属，而相邻频率的能量分布及主波包所在时段仍保留在原始记录中。本文选取三种波形编码方式进行对照。频谱与交互卷积用于考察邻近频率成分与局部振荡的关系，多尺度卷积比较不同时长的局部波形，自适应小波将缓变分量与相邻采样点之间的细节分开。三种方法分别预测同一标定残差，以检验这些信息能否减小厚度偏差。')
add(594,'每个模型按厚度均衡抽样，每步包含16种训练厚度各一条记录。采用AdamW优化器，权重衰减系数为0.0001。前100步将学习率从0.00001线性提高到0.001，其后按余弦规律降至0.0001。对标准化残差采用平滑L1损失，以减弱大偏差记录对梯度的影响，梯度范数上限为1。每次训练固定更新2000步，采用末次权重，避免反复用外层4个验证厚度选择停止轮次。')
add(624,'图5.2(c)、(d)取7 μm有限元模型在0～120 ns内的表面法向位移，虚线标出表面接收线中x=−160 μm处的网格点。该点靠近固定探测点x=−159.39 μm。仿真B扫的纵坐标沿传播方向变化，波包到达时刻随接收位置改变，形成倾斜条带。两行图采用相同的窗内时间尺度，实测电压和模拟位移分别以mV和fm表示。两者的时间零点及接收量不同，图中仅比较波包形态与空间变化。')
add(632,'在7 μm附近，理论频厚曲线的局部斜率为−8.243 MHz/μm。按此斜率估算，0.73 MHz的峰频极差约对应0.089 μm的厚度变化，已接近0.10 μm厚度差产生的信号变化。下文对每条记录分别反查三种窗长对应的厚度，以避免对主峰切换产生的大频移直接作线性近似。')
for sec in d.sections:
 for pp in sec.header.paragraphs:
  for rr in pp.runs:
   if rr.text=='硅基铝膜激光超声测厚研究':rr.text='基于激光超声表面波的硅基铝膜无损测厚研究'
d.sections[10].even_page_header.paragraphs[0].runs[1].text=updates[455][2:]
settings=d.settings.element
if settings.find(qn('w:updateFields')) is None:settings.append(OxmlElement('w:updateFields'))
settings.find(qn('w:updateFields')).set(qn('w:val'),'true')
d.core_properties.title=updates[4]+updates[5]
d.core_properties.subject='6～8 μm硅基铝膜的声表面波测厚'
# Remove only orphaned relationships to replaced drawings.
import hashlib
used={a for e in d._element.iter() for k,a in e.attrib.items() if k.startswith('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}')}
for rid,rel in list(d.part.rels.items()):
 if rid not in used and rel.reltype.endswith('/image'):d.part.drop_rel(rid)
d.save(dest)
v=Document(dest)
assert len(v.inline_shapes)==35 and len(v.tables)==23
def ole(f):
 with zipfile.ZipFile(f) as z:
  assert z.testzip() is None
  return {n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if '/embeddings/' in n}
assert ole(src)==ole(dest)
old=Document(src)
assert [p.text for p in old.paragraphs[705:]]==[p.text for p in v.paragraphs[-len(old.paragraphs[705:]):]]
print(dest,len(ole(dest)),len(v.paragraphs),dest.stat().st_size)
print([i for i in idx if updates[i] not in [p.text.split('\t')[0] for p in v.paragraphs[134:168]]])
print(v.paragraphs[78].text,v.paragraphs[159].text)
