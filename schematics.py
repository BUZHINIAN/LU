"""Rebuild thesis figures from the archived measurements, simulations and model outputs."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly,firwin
from scipy.signal.windows import tukey
from scipy.fft import rfft
from matplotlib.font_manager import findfont
from matplotlib.colors import Normalize
P=Path(__file__).resolve().parent
A=P.parent
S=P/'plotdata'
O=A/'figures'
O.mkdir(exist_ok=True)
findfont('Times New Roman',fallback_to_default=False)
C=['#14558d','#bf4226','#008374','#7e5198','#ad741e']
mpl.rcParams.update({'font.family':'Times New Roman','font.size':12.5,'axes.titlesize':13.5,'axes.titlepad':6,'legend.fontsize':10.6,'legend.frameon':False,'axes.prop_cycle':mpl.cycler(color=C),'axes.spines.top':True,'axes.linewidth':.85,'lines.linewidth':1.45,'pdf.fonttype':42,'svg.fonttype':'none','xtick.direction':'in','ytick.direction':'in','text.color':'#152738','axes.labelcolor':'#152738','axes.edgecolor':'#203344'})
def grid(titles,cols=2,height=3.55):
 global fig,ax
 fig,ax=plt.subplots(len(titles)//cols,cols,figsize=(9.6,height*len(titles)/cols),layout='constrained',squeeze=False)
 ax=ax.flatten()
 fig.get_layout_engine().set(w_pad=.09,h_pad=.07)
 for i,(a,t) in enumerate(zip(ax,titles)):
  a.set_title('('+chr(97+i)+') '+t)
  a.tick_params(top=True,right=True)
  a.margins(x=.025)
 return ax
def save(n):
 for ext in ('png','svg','pdf'):fig.savefig(O/('Fig'+n+'.'+ext),dpi=350 if ext=='png' else 220)
 print(n,flush=True)
 plt.close(fig)
def table(f):return np.loadtxt(f,delimiter=',',skiprows=1,encoding='utf-8-sig')
def read(f):
 with f.open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
def norm(y):return y/np.maximum(abs(y).max(axis=0),1e-35)
def mat(f):return loadmat(S/(f+'.mat'),simplify_cells=True)
def heat(a,x,y,z,lim=None,cmap='RdBu_r',label=''):
 im=a.imshow(z.T,aspect='auto',origin='lower',cmap=cmap,extent=[x[0],x[-1],y[0],y[-1]],vmin=lim[0],vmax=lim[1],interpolation='nearest')
 fig.colorbar(im,ax=a,pad=.018,shrink=.92,label=label)
def spec(y,dt):
 y=(y-y.mean(0))*tukey(len(y),.2)[:,None]
 # limit memory when computing zero-padded spectra of all scan positions
 idx=int(520*65536*dt/1000)+1
 return np.arange(idx)*1000/dt/65536,np.column_stack([abs(rfft(b,n=65536,axis=0)[:idx]) for b in np.array_split(y,max(1,y.shape[1]//10),axis=1)])
def band(f,y,l=120,h=220):
 cut=(f>=l)&(f<=h)
 return f[cut],norm(y[cut])
from matplotlib.patches import Rectangle,Polygon,Circle
def page(h):
 global fig,aa
 fig,aa=plt.subplots(figsize=(10,h));aa.set(xlim=(0,10),ylim=(0,h),aspect='equal');aa.axis('off');fig.subplots_adjust(0,0,1,1)
def box(x,y,w,h,s,i=0,sz=13):
 aa.add_patch(Rectangle((x-w/2,y-h/2),w,h,ec=C[i],fc=['#eef6fc','#fff3ea','#eaf7f3','#f4f0fa'][i],lw=1.15))
 aa.text(x,y,s,ha='center',va='center',fontsize=sz)
def ar(x,y,u,v,c='#24374c',lw=1.4):
 aa.annotate('',xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',color=c,shrinkA=0,shrinkB=0,lw=lw))
page(3.65)
box(5,3.23,6.2,.59,'Laser-ultrasonic measurement of Al films on Si  (6–8 μm)',0,14)
for xx,lab in zip([1.65,5,8.35],['Surface-wave dispersion\nGlobal matrix method','Finite element signals\n25 film thicknesses','Beam deflection\n200 scan positions']):
 box(xx,2.07,2.98,.79,lab,2)
 ar(5,2.935,xx,2.47);ar(xx,1.66,xx,1.39)
for xx,lab in zip([1.65,5,8.35],['Frequency inversion','Calibration and correction','Window sensitivity']):
 box(xx,1.15,2.98,.46,lab,0);ar(xx,.92,5,.56)
box(5,.33,7.45,.45,'Thickness estimates and sources of measurement uncertainty',1,13.7)
save('1_5')
page(3.15)
box(4.35,1.88,8,.56,'Al film',0,14);box(4.35,.9,8,1.39,'Si (100) substrate',2,14)
for xx in np.arange(1.1,5.6,1):ar(xx,2.76,xx,2.17,C[1],2)
aa.text(3.1,2.87,'Periodic heating',ha='center');ar(5.8,2.39,8,2.39,C[0]);aa.text(6.9,2.52,'Surface wave',ha='center')
ar(8.35,2.16,9.58,2.16);ar(8.35,2.16,8.35,.08);aa.text(9.69,2.13,'x',style='italic');aa.text(8.6,1.51,'z = h');aa.text(8.6,.14,'z',style='italic')
save('2_1')
page(3.05)
for yy,label,s1,s2 in [(2.27,'Finite substrate','6 film waves\n6 substrate waves','Free surfaces (6)\nInterface (6)'),(.77,'Half-space','6 film waves\n3 decaying waves','Free surface (3)\nInterface (6)')]:
 box(1.10,yy,1.99,.86,label,0);box(3.72,yy,2.36,.86,s1,2);box(6.46,yy,2.24,.86,s2,2);box(9,yy,1.82,.86,'12 × 12 system' if yy>1 else '9 × 9 system',1)
 for x1,x2 in [(2.1,2.52),(4.91,5.31),(7.59,8.07)]:ar(x1,yy,x2,yy)
save('2_2')
page(3.24)
aa.text(2.48,3.0,'(a) Beam deflection',ha='center',fontsize=14)
aa.text(7.5,3.0,'(b) Knife-edge detection',ha='center',fontsize=14)
aa.plot([.4,4.65],[.58,.58],ls='--',c='gray',lw=1);aa.plot([.4,4.65],[.39,.77],c=C[0],lw=2)
ar(.99,2.53,2.52,.58,C[1],1.8);ar(2.52,.58,3.61,2.56,C[1],1.8)
aa.plot([2.52,4.05],[.58,2.53],ls='--',c='gray');aa.text(.23,2.65,'Probe beam');aa.text(2.75,2.67,'Reflected beam')
aa.text(2.45,.08,'Local surface tilt',ha='center')
aa.add_patch(Circle((7.69,1.58),.94,fc='#f9ccaa',ec=C[1],alpha=.85));aa.add_patch(Circle((7.39,1.58),.94,ls='--',fc='none',ec=C[0]))
aa.add_patch(Rectangle((5.71,.48),1.68,2.2,fc='#cee0ea',ec=C[0],alpha=.9))
aa.text(6.42,1.4,'Knife\nedge',ha='center');ar(7.39,1.58,7.69,1.58)
aa.text(7.48,1.74,'Δξ');aa.text(8.85,1.42,'Light to\ndetector');aa.text(7.5,.11,'Spot displacement',ha='center')
save('2_4')
page(3.55)
for i,(t1,t2) in enumerate([('Waveform','512 points'),('Patches','64 × 8'),('MOMENT','8 layers'),('Mean pooling','512 features'),('Regression','Thickness')]):
 box(1+2*i,2.94,1.7,.84,t1+'\n'+t2,0 if i!=2 else 2)
 if i<4:ar(1.86+2*i,2.94,2.14+2*i,2.94)
box(5,1.68,2.1,.75,'LoRA  (rank 4)\nQuery and value',2);ar(5,2.06,5,2.51)
box(1.38,.58,2.45,.78,'Training data\nFrequency calibration',0)
box(5,.58,2.64,.78,'Optional frequency loss',1);box(8.72,.58,2.26,.78,'Thickness loss',1)
ar(2.62,.58,3.66,.58);ar(6.35,.58,7.56,.58);ar(9,2.51,9,.99);ar(8.59,2.51,6.11,.98)
save('4_2')
# Preserve geometry and arrowheads of the supplied editable network diagram.
from xml.etree.ElementTree import parse
from matplotlib.patches import FancyBboxPatch
doc=parse(S/'network.svg')
fig,aa=plt.subplots(figsize=(16,11))
fig.subplots_adjust(0,0,1,1)
aa.axis('off');aa.set_xlim(0,1600);aa.set_ylim(1100,0)
for idx,obj in enumerate(doc.getroot()):
 kind=obj.tag.split('}')[-1];att=obj.attrib
 if kind=='defs' or att.get('width')=='100%':continue
 def get(k):return float(att.get(k,0))
 if kind=='text':
  obj.set('font-family','Times New Roman')
  if idx==2:obj.text='(a)  Thickness inversion'
  aa.text(get('x'),get('y'),obj.text,ha={'middle':'center','start':'left','end':'right'}[att['text-anchor']],va='baseline',color=att['fill'],size=get('font-size')*.75,fontweight=int(get('font-weight')),zorder=idx)
  continue
 ls=att.get('stroke-dasharray','none');ls='solid' if ls=='none' else (0,list(map(float,ls.replace(',',' ').split())))
 style=dict(ec=att.get('stroke','none'),fc=att.get('fill','none'),lw=get('stroke-width')*.72,ls=ls,zorder=idx)
 if kind=='rect':aa.add_patch(FancyBboxPatch((get('x'),get('y')),get('width'),get('height'),boxstyle='round,pad=0,rounding_size='+str(get('rx')),**style))
 if kind=='circle':aa.add_patch(Circle((get('cx'),get('cy')),get('r'),**style))
 if kind=='polyline':
  xy=np.array(list(map(float,att['points'].replace(',',' ').split()))).reshape(-1,2)
  aa.plot(*xy.T,c=style['ec'],lw=style['lw'],ls=ls,zorder=idx)
  if att.get('marker-end')=='url(#a)':
   vec=xy[-1]-xy[-2];vec=vec/max(.0001,np.linalg.norm(vec));side=4*np.array([-vec[1],vec[0]])
   aa.add_patch(Polygon([xy[-1]+vec,xy[-1]-8*vec+side,xy[-1]-8*vec-side],fc=style['ec'],ec='none',zorder=idx))
save('4_6')
import xml.etree.ElementTree as ET
ET.register_namespace('','http://www.w3.org/2000/svg')
doc.write(O/'Fig4_6.svg',encoding='utf-8',xml_declaration=True)
