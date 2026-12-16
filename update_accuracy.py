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
src=A/'thesis'/'硅基铝膜激光超声无损测厚研究_20261213.docx'
dest=A/'thesis'/'硅基铝膜测厚_标称误差与混合增强修订稿_20261213.docx'
d=Document(src)
ps=d.paragraphs
assert ps[601].text.startswith('图4.9 ') and ps[691].text.startswith('图5.10 ')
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
with (A/'models/audit/nominal_summary.csv').open(encoding='utf-8-sig') as stream:
 stats={r['model']:r for r in csv.DictReader(stream) if r['scan']=='20261109/take03'}
def caption(i,s):
 old=ps[i].text
 for p in ps[134:193]:
  if p.text.split('\t')[0]==old:
   ts=p._p.xpath('.//w:hyperlink//w:t');ts[0].text=s
   for t in ts[1:-1]:t.text=''
 ch(i,s)
def reformat(i,labels,keys,cols,widths):
 tb=d.tables[i]
 while len(tb.rows)<len(keys)+1:tb._tbl.tr_lst[-1].addprevious(deepcopy(tb._tbl.tr_lst[-2]))
 def replace(c,s,header):
  p=c.paragraphs[0];p.clear();u=p.add_run(s)
  u.font.name='Times New Roman';u.font.size=Pt(10);u.bold=header
  u._r.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'宋体')
  p.alignment=Align.CENTER;p.paragraph_format.first_line_indent=Pt(0)
  p.paragraph_format.line_spacing=1.12;p.paragraph_format.space_before=Pt(2);p.paragraph_format.space_after=Pt(2)
 for j,v in enumerate(widths):tb.columns[j].width=Cm(v)
 for k,r in enumerate(tb.rows):
  if k:
   name,key=keys[k-1]
   items=[name]+[format(float(stats[key][field]),fmt) for field,fmt in cols]
  else:items=labels
  for j,c in enumerate(r.cells):
   c.width=Cm(widths[j]);replace(c,items[j],k==0)
  r._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
 tb.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
labels=['反演方法','厚度中位数\n/ μm','中位数绝对\n误差 / μm','相对误差\n/ %','逐点MAE\n/ μm']
cols=[('median','.4f'),('abs_median_error','.4f'),('relative_pct','.2f'),('mae','.4f')]
keys=[('全局矩阵反查','conditional_011_um'),('斜率峰频三次标定','cubic'),('DRSN直接回归','drsn_mean_um'),('DRSN残差校正','residual_drsn_mean_um')]
reformat(17,labels,keys,cols,[4.15,2.85,3.1,2.65,2.85])
codes=['tsla_attachment','os_attachment','wavelet_attachment']
keys=[(lab+'，'+tag,m+'_'+mode) for lab,m in zip(['ASB＋ICB','OS-block','自适应小波'],codes) for mode,tag in zip(['nom','aug','mix'],['原始','频移','混合'])]
reformat(21,['编码器及训练方式','中位数','中位数\n绝对误差','逐点MAE','种子间标准差\n中位数'],keys,[cols[0],cols[1],cols[3],('seed_sd','.4f')],[4.7,2.35,2.85,2.5,3.2])
caption(601,'图4.9 训练步数与扰动对测厚误差的影响')
caption(661,'表5.2 主扫描相对7 μm标称厚度的测量误差')
caption(689,'表5.6 不同训练方式下的标称误差与模型离散度（μm）')
caption(691,'图5.10 扫描差异与标称误差')
photo(600,A/'figures/Fig4_9.png',15.55,new=False)
photo(690,A/'figures/Fig5_10.png',15.55,new=False)
block({
26:'（2）计算25种膜厚的有限元响应，取其中20种按厚度进行五折交叉验证。对原始法向位移，峰频三次标定的平均绝对误差为0.000281 μm。采用加权表面斜率近似光偏转接收量，考察时间伸缩、触发时移与噪声共同作用下的测厚误差。保持训练步数相同，采用混合扰动训练的多尺度卷积模型将三次标定的平均绝对误差由0.05673 μm降至0.05153 μm，但最大绝对误差由0.12650 μm增至0.14654 μm。',
27:'（3）对标称厚度7 μm样片的200个位置进行光偏转扫描，候选峰频中位数为165.921 MHz。全局矩阵反查的膜厚中位数为7.0132 μm。以7 μm为参考，中位数的绝对误差为0.0132 μm，相对误差为0.19%，逐点平均绝对误差为0.0647 μm。按截窗引起的峰频极差从小到大将测点等分为四组，首组和末组的平均绝对误差分别为0.0317和0.1394 μm。',
28:'在材料参数、传播方向和声表面波分支给定的条件下，固定周期峰频可用于连续反演膜厚。实测中，截窗引起的峰位变化可用于识别需要复测的位置。上述误差衡量估计值与标称厚度的一致性，各位置的实际测量误差仍需配准的独立参考值确定。',
34:'(2) Finite element responses were computed for 25 thicknesses. Five-fold validation grouped by thickness used 20 cases. Cubic calibration gave a mean absolute error of 0.000281 μm for unperturbed normal displacement. Spatially weighted surface slopes approximated beam deflection. Under combined time scaling, trigger jitter and noise, multiscale convolution trained on mixed perturbations reduced the mean absolute error from 0.05673 to 0.05153 μm relative to cubic calibration. The maximum absolute error increased from 0.12650 to 0.14654 μm.',
35:'(3) The median peak frequency at 200 scan positions was 165.921 MHz. Global matrix inversion gave a median thickness of 7.0132 μm. Relative to the nominal 7 μm, the absolute error of the median was 0.0132 μm (0.19%) and the mean absolute error across positions was 0.0647 μm. Sorting positions by the peak frequency range across three time windows gave mean absolute errors of 0.0317 and 0.1394 μm in the lowest and highest quartiles, respectively.',
36:'At fixed material properties, propagation direction and wave branch, peak frequency provides a continuous thickness estimate. Window sensitivity can help identify positions for repeat measurements. Errors against the nominal value quantify agreement with the specification. Local accuracy requires independent, spatially matched reference measurements.',
602:'图4.9(a)、(b)比较保持包络的频移与时间伸缩。时间伸缩同时改变局部周期和波包时长，自适应小波校正将三次标定的MAE由0.05664 μm降至0.04252 μm。进一步叠加触发时移和噪声，原频移增强模型的MAE增至0.08065 μm。为区分训练步数不足与训练波形未覆盖观测变化两种原因，以下分别控制更新次数和扰动方式。',
607:'单独增加更新次数未能消除时移带来的误差。按相同更新预算加入时间伸缩、时移和噪声后，复合扰动下多尺度卷积校正在20种厚度中的16种上降低了平均绝对误差。最大误差和原始斜率信号上的误差仍高于三次标定。第五章据此保留全局矩阵反查与斜率标定，并检验同一波形经不同训练方式校正后的变化。',
664:'表5.2中，全局矩阵反查的中位数为7.0132 μm，相对标称值的绝对误差为0.0132 μm，逐点MAE为0.0647 μm。其中167个位置的估计值与7 μm相差不超过0.10 μm，占83.5%。第2个位置的绝对误差最大，为0.8111 μm，该位置也出现了图5.6所示的主峰切换。中位数受少数偏离较大的位置影响较小，故需同时考察逐点误差。',
687:'用20种开发厚度建立统一的斜率峰频标定。三种编码器分别采用原始、频移增强和混合增强三种训练方式，每种方式采用3个随机种子，共得到27个模型。各模型对四批498条记录推断。每个位置取三个种子的预测均值，在各位置上计算厚度中位数和相对7 μm的误差。标称值只用于评价，不参与网络训练或输出修正。',
692:ps[692].text.replace('图5.10(a)中','图5.10(a)采用频移增强模型，图中').replace('三种增强模型','三种频移增强模型'),
688:'表5.6给出主扫描结果。三种训练方式使用相同的厚度分组与2000步更新预算。种子间标准差先对同一条波形的三次预测计算样本标准差，再取200个位置的中位数。该量用于描述模型初始化对预测的影响。',
693:'图5.10(b)中，频移增强小波模型的种子间标准差中位数为0.1415 μm，改用混合增强后降至0.0224 μm，但逐点标称MAE由0.1262 μm增至0.2021 μm。说明降低模型对初始化的敏感性仍不足以消除仿真标定曲线与实测信号之间的偏移。实际应用时还需对照同一位置的频谱和截窗结果。',
695:'以标称厚度7 μm为参考，全局矩阵反查的中位数绝对误差为0.0132 μm，逐点MAE为0.0647 μm。斜率峰频三次标定的逐点MAE为0.2212 μm，频移增强小波校正后为0.1262 μm。现有样片上优先采用全局矩阵反查，利用多窗口峰位变化识别需复测的位置，保留波形校正作为辅助对照。标称误差包含样片自身厚度不均匀的影响。',
702:'（3）时间伸缩、触发时移及噪声共同作用时，将多尺度卷积模型从2000步延长到6000步，折外MAE由0.05876 μm变为0.05826 μm。在2000步预算下将上述扰动加入训练，折外MAE降至0.05153 μm，较三次标定降低9.2%。最大绝对误差仍比三次标定高0.02004 μm。应按接收条件构造训练波形，并同时检验平均误差与局部最大误差。',
703:'（4）200个位置的实测峰频中位数为165.921 MHz。按名义材料参数及假设的[011]传播方向，全局矩阵反查的厚度中位数为7.0132 μm。以标称值7 μm为参考，中位数绝对误差为0.0132 μm，相对误差为0.19%，逐点平均绝对误差为0.0647 μm。截窗引起的峰频极差最大的50个位置，逐点平均绝对误差为0.1394 μm。另一块样片的截面厚度约为7.7 μm，未用于本组误差计算。',
708:'（4）优先在7.8 μm附近设置不同触发偏移的复测组，以相同触发基准重采峰位易切换的位置，逐条记录波包到达时间及峰值比。先用实测时移、光斑及噪声分布构造有限元训练输入，再在未参与建模的样片上比较峰频标定与残差校正。若平均误差改善但最大误差增大，应查明相应厚度及接收条件，单独检验其重复性。'
})

add(603,'图4.9(c)、(d)给出频移增强模型的训练与折外误差。保持前2000步的抽样顺序和学习率不变，随后以0.0001的学习率继续训练至6000步。三种编码器、五个厚度折和三个随机种子共形成45条训练曲线。每步从每种厚度各抽取一条波形，训练MAE按原始记录占25%、频移记录占75%加权。折外验证仍使用未参加拟合的4种厚度，比较预先指定的更新步数。')
add(603,'以自适应小波为例，2000步至6000步的训练MAE由0.00155 μm降至0.00112 μm，复合扰动下的折外MAE却由0.08065 μm升至0.08176 μm。同期多尺度卷积的折外MAE由0.05876 μm降至0.05826 μm，仍高于三次标定的0.05673 μm。延长训练可继续拟合已有的频移波形，但没有充分改善对复合扰动的适应性。')
add(603,'图4.9(e)在相同的时间伸缩波形上分别加入20 dB噪声和±2 ns范围内的触发时移。仅加噪声时，频移增强小波模型的MAE为0.04625 μm，仅加时移时增至0.09123 μm。按165 MHz估算，2 ns约为三分之一振荡周期。时间平移还改变固定时间窗边界和四段能量池化的分段位置。单纯的载频移动保留原有包络，训练时缺少这类时移样本，这可能是误差增大的原因。')
add(603,'据此补充混合增强对照。对每种训练厚度的32组材料组合，分别生成保持包络的频移、时间伸缩、伸缩叠加时移和噪声三类记录。每种厚度共有1条原始和96条派生记录。每步选取原始记录的概率仍为0.25，其余概率均分给三类扰动。训练和验证使用不同的材料组合及独立的噪声、时移抽样。固定更新2000步，保持厚度分组、种子和回归结构不变。')
add(603,'图4.9(f)中，混合增强后频谱交互、多尺度卷积和自适应小波模型在复合扰动下的MAE分别为0.05508、0.05153和0.05250 μm。多尺度卷积在三个种子间的MAE样本标准差为0.00199 μm。相较三次标定，其MAE降低9.2%，但最大绝对误差由0.12650 μm增至0.14654 μm。对未加扰动的原始斜率信号，该模型的MAE为0.00783 μm，高于三次标定的0.00052 μm。此项补充试验依据已有折外结果设计，仍属探索性比较，需用独立样片验证。')
add(603,'最大误差出现在7.8 μm的第36号材料组合，所加触发时移为1.46 ns，理论频移为+0.857 MHz。该条记录经三次标定得到7.6773 μm，已低估0.1227 μm。三次初始化的校正结果均进一步降低厚度估计，平均值为7.6634 μm。即使先对三个种子求平均，再统计320条复合扰动记录，MAE为0.05103 μm，最大绝对误差仍为0.13659 μm。该例说明仅靠多次训练取平均难以消除同向偏差，后续需在高膜厚区域独立控制触发时移和材料参数，核查校正方向。')
add(661,'统一以标称厚度7 μm为参考。对各方法先取200个位置厚度估计值的中位数，再计算该中位数与7 μm之差的绝对值，除以7 μm并乘以100%得到相对误差。逐点平均绝对误差（MAE）则先求每个位置的估计值与7 μm之差的绝对值，再对200个位置取算术平均。两种误差均使用未取整的估计值计算，不剔除超出反演区间的预测。')
add(665,'在7 μm处，按5 μm光斑和120 ns窗口得到的有限元加权斜率峰频为164.060 MHz。实测中位峰频165.921 MHz比该值高1.861 MHz，却仅比全局矩阵理论值166.030 MHz低0.109 MHz。两条频厚曲线均随膜厚增加而下降，因而相同的实测峰频在斜率标定曲线上对应较小的膜厚。两种估计的中位数相差约0.237 μm。该差异应优先从源检距离、接收频响和模态对应关系核查，不能直接用标称值平移整条标定曲线。')
add(694,'图5.10(c)、(d)给出全局矩阵反查的逐点标称误差。按三种窗长下峰频极差由小到大排列200个位置，每50个位置为一组。各组标称MAE依次为0.0317、0.0366、0.0510和0.1394 μm。极差较大的位置更容易出现较大的标称偏差。可优先复测这些位置，并检查邻峰幅值与触发时刻。分组只用于诊断，未据此删除测点或修正厚度。')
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
assert [p.text for p in old.paragraphs[709:]]==[p.text for p in v.paragraphs[-len(old.paragraphs[709:]):]]
print(dest,len(ole(dest)),len(v.paragraphs),dest.stat().st_size)
