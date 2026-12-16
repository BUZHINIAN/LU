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
H='Film thickness (μm)';F='Frequency (MHz)';T='Time (ns)';Y='Normalized amplitude';X='Scan position (mm)';B='Peak frequency (MHz)';R='Estimated thickness (μm)'
d=mat('source_data');r=mat('review_plot_data')
q=table(S/'实验200位置候选频峰.csv');m=table(S/'仿真候选频峰.csv');g=table(P/'input/GMM_011_parameters.csv')
x=d['xe'];t=d['te']*1e9;u=d['ve']*1000;v=u[199:800];v=v-v.mean(0)
xf=d['xfield']*1e6;tf=d['tfield']*1e9;w=d['vfield']*1e15
j=100;k=np.argmin(abs(xf+159.39))
assert abs(xf[k]+160)<1e-6 and abs(x[j]-2.5)<1e-6 and np.allclose(x,q[:,1])
a,b,c,e=grid(['Measured A-scan','Measured B-scan','Simulated A-scan','Simulated B-scan'])
for left,right,tt,xx,z,ii,lab,unit,loc in [(a,b,t[199:800]-t[199],x,v,j,X,'Voltage (mV)','2.500 mm'),(c,e,tf[:1201],xf,w[:1201],k,'Surface coordinate (μm)','Displacement (fm)','−160 μm')]:
 left.plot(tt,z[:,ii],lw=1.15)
 left.text(.96,.94,loc,ha='right',transform=left.transAxes,va='top',bbox=dict(facecolor='white',alpha=.86,edgecolor='none',pad=1))
 left.set(xlabel='Time in window (ns)',ylabel=unit,xlim=(0,120))
 lim=np.max(abs(z))
 heat(right,tt,xx,z,(-lim,lim),label=unit)
 right.axhline(xx[ii],lw=1.8,c='white')
 right.axhline(xx[ii],lw=1.1,c='#171717',ls='--')
 right.set(xlabel='Time in window (ns)',ylabel=lab,xlim=(0,120))
 for aa in (left,right):aa.set_xticks(range(0,121,20))
save('5_2')
f,y=spec(v,.2);ff,yy=band(f,y,20,500)
a,b,c,e=grid(['Measured spectra','Peak frequency','Analysis window','Spectral map'])
lo,mid,hi=np.percentile(yy,[25,50,75],axis=1)
a.fill_between(ff,lo,hi,color='#93c6e1',label='IQR');a.plot(ff,mid,label='Median');a.axvspan(120,220,color=C[1],alpha=.08)
a.set(xlim=(20,500),xlabel=F,ylabel=Y);a.legend()
b.plot(x,q[:,2],lw=.85);b.axhline(np.median(q[:,2]),ls='--',color=C[1]);b.set(xlabel=X,ylabel=B)
c.axvspan(t[199],t[799],color=C[1],alpha=.14,label='120 ns');c.plot(t,u[:,j],lw=1);c.set(xlabel=T,ylabel='Voltage (mV)');c.legend()
ff,yy=band(f,y);heat(e,ff,x,yy,(0,1),'viridis');e.plot(q[:,2],x,'w.',ms=1.75)
e.set(xlabel=F,ylabel=X)
save('5_3')
a,b=grid(['Window length','Peak range'])
a.boxplot(q[:,[3,2,4]],tick_labels=['140','120','100'],widths=.45,flierprops={'markersize':3},patch_artist=True,boxprops={'facecolor':'#bbd7eb'},medianprops={'color':C[1],'linewidth':1.7})
a.set(xlabel='Window length (ns)',ylabel=B)
b.scatter(x,q[:,5],s=10);b.axhline(np.median(q[:,5]),ls='--',c=C[1],label='Median');b.legend();b.set(xlabel=X,ylabel='Peak range (MHz)')
save('5_4')
a,b=grid(['Receiver spectra','Spot size'])
ff,yy=band(r['f'],r['obs_spectra'][:,1:])
for col,l in zip(yy.T,['Displacement','Point slope','5 μm','10 μm','20 μm']):a.plot(ff,col,label=l)
a.set(xlabel=F,ylabel=Y,xlim=(140,195),ylim=(0,1.05));a.legend(loc='upper right',fontsize=9)
b.plot(r['radii'],r['obs_peaks'][2:],'o-',mfc='white',label='Slope');b.axhline(r['obs_peaks'][1],c=C[1],ls='--',label='Displacement')
b.set(xticks=[0,5,10,15,20],xlabel='Spot radius (μm)',ylabel=B);b.legend(loc='lower left')
save('5_5')
a,b,c,e=grid(['Site 2','Site 101','Peak switching','Stable peak'],height=3.24)
for i,(a1,a2) in enumerate([(a,c),(b,e)]):
 a1.axvspan(t[199],t[799],color=C[1],alpha=.10);a1.plot(t,r['chosen_voltage'][:,i]*1e3,lw=1);a1.set(xlabel=T,ylabel='Voltage (mV)',xlim=(20,190),ylim=(-35,35))
 ff,yy=band(r['fe'],r['exp_spectra'][:,:,i].T)
 for col,l in zip(yy.T,['140 ns','120 ns','100 ns']):a2.plot(ff,col,label=l)
 a2.set(xlabel=F,ylabel=Y,xlim=(120,220));a2.legend(loc='upper right',fontsize=9.5)
save('5_6')
def main(f):return [row for row in read(f) if row['scan']=='20261109/take03']
sites=main(P/'input/sites.csv')
def col(key,rows=sites):return np.array([float(t[key]) for t in rows])
bad=np.array([z['wide_in_band']=='False' for z in sites])
est=col('conditional_011_um');peak=col('peak_MHz')
assert np.allclose(col('x_nominal_mm'),x) and np.allclose(peak,q[:,2],atol=.001)
a,b,c,e=grid(['Frequency inversion','Thickness profile','Window sensitivity','Within-site range'])
a.plot(g[:,1],g[:,0],label='Global matrix');a.scatter(peak,est,s=9,c=C[1],label='Measured peaks',zorder=3);a.legend();a.set(xlabel=B,ylabel=R)
b.plot(x,est,lw=.95);b.scatter(x[bad],est[bad],edgecolor=C[1],facecolor='none',s=38,label='Off-band maximum');b.set(xlabel=X,ylabel=R);b.legend(loc='upper right',fontsize=9.5)
from scipy.interpolate import PchipInterpolator
hw=PchipInterpolator(g[::-1,1],g[::-1,0],extrapolate=False)(q[:,[4,2,3]])
assert np.isfinite(hw).all() and np.allclose(hw[:,1],est,atol=.0001)
delta=np.ptp(hw,axis=1)
print('Window medians, median and max range, site',np.median(hw,0),np.median(delta),delta.max(),delta.argmax()+1)
c.boxplot(hw,tick_labels=['100','120','140'],widths=.45,flierprops={'markersize':3},patch_artist=True,boxprops={'facecolor':'#bbd7eb'},medianprops={'color':C[1],'linewidth':1.7})
c.set(xlabel='Window length (ns)',ylabel=R)
e.scatter(x,delta,s=12);e.axhline(np.median(delta),c=C[1],ls='--',label='Median');e.set(xlabel=X,ylabel='Thickness range (μm)');e.legend()
e.annotate('Site 2',xy=(x[1],delta[1]),xytext=(.8,1.49),arrowprops={'arrowstyle':'->','color':'#1d3548'})
save('5_7')
a,b=grid(['Thickness estimates','Residual correction'])
for key,l in zip(['cubic_slope_um','drsn_mean_um','residual_drsn_mean_um'],['Cubic','Direct','Corrected']):a.plot(x,col(key),label=l,lw=1)
a.set(xlabel=X,ylabel=R);a.legend(ncol=3,loc='upper center',fontsize=9,columnspacing=.8);a.margins(y=.18)
b.plot(x,1e3*(col('residual_drsn_mean_um')-col('cubic_slope_um')),lw=1);b.axhline(0,color='gray',lw=.7);b.set(xlabel=X,ylabel='Correction (nm)')
save('5_8')
a,b=grid(['Direct regression','Residual regression'])
rows=main(P/'verified/fold0.csv')
def seeds(s):return np.array([col(s+'_'+i,rows) for i in ['42','2026','3407']])
for key,l in zip(['direct_nom','direct_aug'],['Original','Augmented']):a.plot(x,seeds(key).mean(0),label=l,lw=.95)
a.axhline(6,c='grey',ls='--',lw=.8);a.set(xlabel=X,ylabel=R);a.legend(ncol=2);a.margins(y=.18)
z=seeds('residual_aug');b.plot(x,z.mean(0)-col('cubic',rows),label='Correction',lw=.95);b.plot(x,z.std(0,ddof=1),label='Seed SD',lw=.95)
b.set(xlabel=X,ylabel='Thickness change or SD (μm)');b.legend(ncol=2);b.margins(y=.18)
save('5_9')
a,b=grid(['Line sources','Spatial spectrum'],height=3)
z=np.linspace(-.5,4.5,3001)
a.plot(z,(abs(z-np.round(z))<=.125)*1.,lw=1.6);a.set(xlabel='Position / period',ylabel='Relative intensity',ylim=(-.05,1.12))
z=np.linspace(0,4,2000);b.plot(z,abs(np.sinc(z/4)*np.mean(np.exp(-2j*np.pi*np.outer(z,np.arange(5))),axis=1)));b.set(xlabel='Spatial frequency × period',ylabel=Y)
save('2_3')
a,b=grid(['Surface B-scan','Frequency–wavenumber map'])
heat(a,tf[:1301],xf,w[:1301],(-abs(w[:1301]).max(),abs(w[:1301]).max()),label='Displacement (fm)')
a.set(xlabel=T,ylabel='Surface coordinate (μm)')
seg=resample_poly(w,1,5,axis=0,window=firwin(501,.2,window=('kaiser',5)))[40:261]
z=(seg-seg.mean(0))*tukey(len(seg),.2)[:,None]*np.hanning(len(xf))
ft=abs(np.fft.fft2(z,s=(2048,1024)));fk=np.arange(2048)*2000/2048;kk=np.arange(1024)*500/1024
ix=(fk>=60)&(fk<=330);iy=(kk>=10)&(kk<=100)
z=ft[ix][:,iy]
heat(b,kk[iy],fk[ix],20*np.log10(z.T/z.max()+1e-12),(-40,0),'inferno','Level (dB)')
b.axvline(1000/22.77,ls='--',color='cyan',lw=1);b.axhline(164.066,color='white',ls=':',lw=1)
b.set(xlabel='Spatial frequency (cycles/mm)',ylabel=F)
save('3_1')
a,b=grid(['A-scans','Spectra'])
raw=d['raw'][:1301];f,y=spec(raw,.1);ff,yy=band(f,y)
for i,h in enumerate(d['h']):
 color=plt.cm.viridis((h-6)/2)
 a.plot(tf[:1301],norm(raw[:,i]),color=color,lw=.75)
 b.plot(ff,yy[:,i],color=color,lw=1)
a.set(xlabel=T,ylabel='Normalized displacement');b.set(xlabel=F,ylabel=Y)
fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(6,8),cmap='viridis'),ax=b,label=H,pad=.02)
save('3_2')
a,b=grid(['Frequency vs. thickness','Thickness sensitivity'])
a.plot(g[:,0],g[:,1],label='Global matrix');a.plot(m[:,0],m[:,1],'o',mfc='white',ms=4,label='FEM');a.set(xlabel=H,ylabel=F);a.legend()
b.plot(g[:,0],g[:,2]);b.set(xlabel=H,ylabel='Sensitivity (MHz/μm)')
save('3_3')
a,b=grid(['Peak frequency','Adjacent thicknesses'])
a.plot(m[:,0],m[:,1],'o-',mfc='white',ms=4.5);a.set(xlabel=H,ylabel=B)
for h,color in zip([6.9,7,7.1],C):
 ii=abs(d['h']-h).argmin();assert abs(d['h'][ii]-h)<1e-6
 b.plot(ff,yy[:,ii],label=f'{h:.1f} μm');b.axvline(m[ii,1],color=color,ls=':',lw=.9)
b.set(xlabel=F,ylabel=Y,xlim=(157,171),ylim=(.65,1.025));b.legend(loc='lower center',fontsize=10)
save('3_4')
a,b=grid(['Window effect','Half-power bandwidth'])
for i,l in [(3,'120 ns'),(4,'150 ns')]:a.plot(m[:,0],m[:,i]-m[:,1],'o-',ms=4,mfc='white',label=l)
a.axhline(0,ls=':',c='gray');a.legend();a.set(xlabel=H,ylabel='Shift from 130 ns (MHz)');b.plot(m[:,0],m[:,2],'o-',ms=4,mfc='white');b.set(xlabel=H,ylabel='Bandwidth (MHz)')
save('3_5')
grid(['Young’s modulus','Poisson’s ratio','Density','Grating period'],height=3.1)
for i,a in enumerate(ax):
 for j,l in enumerate(['−1%','+1%']):a.plot(g[:,0],g[:,3+4*i+2*j]-g[:,1],label=l)
 a.axhline(0,ls=':',c='gray');a.legend(loc='center right',facecolor='white',frameon=True,ncol=2);a.set(xlabel=H,ylabel='Frequency shift (MHz)')
save('3_6')
o=mat('figure_data')
a,b,c,e=grid(['Waveforms','Spectra','Thickness split','Feature correlation'])
for i,h in enumerate([6,7,8]):
 a.plot(o['t_ns'],norm(o['waves'][:,i]),lw=.95,label=str(h)+' μm');b.plot(o['f_MHz'],norm(o['spectra'][:,i]),label=str(h)+' μm')
a.set(xlabel=T,ylabel='Normalized displacement');b.set(xlabel=F,ylabel=Y);b.legend()
for i,l in [(1,'Training'),(0,'Validation')]:
 ii=o['is_train']==i;c.scatter(o['h'][ii],o['peak_MHz'][ii],marker='o' if i else 's',label=l)
c.set(xlabel=H,ylabel=B);c.legend()
z=o['correlation'];labs=['Peak','Width','Entropy','Arrival','Half energy']
e.imshow(z,cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto');e.set_xticks(range(5),labs,fontsize=9.4);e.set_yticks(range(5),labs,fontsize=10)
for i,j in np.ndindex(z.shape):e.text(j,i,f'{z[i,j]:.2f}',ha='center',va='center',fontsize=10,color='w' if abs(z[i,j])>.55 else 'black')
save('4_1')
src=next(A.glob('sources/测*/input'))
v1=table(src/'fem.csv')
a,b=grid(['Leave-one-out errors','Calibration error'])
for i,l in enumerate(['Linear','Quadratic','Cubic']):
 err=(v1[:,2+i]-v1[:,0])*1e3
 a.plot(v1[:,0],err,'o-',ms=3,label=l)
 b.bar(l,abs(err).mean(),color=C[i],width=.57)
a.set(xlabel=H,ylabel='Error (nm)');a.legend(ncol=3,loc='upper center',fontsize=9);a.margins(y=.23)
b.set(yscale='log',ylabel='MAE (nm)');b.set_ylim(bottom=.1)
save('4_3')
base=A/'earlier/LoRA_MOMENT/runs/underfit_diagnosis'
a,b,c,e,l,q1=grid(['Huber loss','Validation MAE','Prediction spread','Validation predictions','Prediction errors','Ridge regression'],cols=2,height=2.65)
for j,(folder,lab) in enumerate([('lora_200_seed42','Base LR'),('lora_decay_seed42','Low LR')]):
 hist=read(base/folder/'history.csv');x1=col('epoch',hist)
 a.semilogy(x1,col('train_eval_huber',hist),c=C[j],label=lab+' (train)');a.semilogy(x1,col('val_huber',hist),'--',c=C[j],label=lab+' (val.)')
 b.plot(x1,col('val_MAE_um',hist),label=lab)
 c.plot(x1,col('val_prediction_std_um',hist),label=lab)
 pred=read(base/folder/'validation_predictions.csv')
 hv=col('true_um',pred);hp=col('predicted_um',pred)
 e.scatter(hv,hp,label=lab);l.plot(hv,hp-hv,'o-',ms=4,label=lab)
e.plot([6.5,7.4],[6.5,7.4],ls='--',color='gray');l.axhline(0,c='gray',ls='--')
for aa,label in zip([a,b,c],['Loss','MAE (μm)','Standard deviation (μm)']):aa.set(xlabel='Epoch',ylabel=label)
a.set_ylim(top=a.get_ylim()[1]*15);a.legend(ncol=2,fontsize=8.8,loc='upper right',columnspacing=.6);b.legend(fontsize=9)
e.set(xlabel=H,ylabel=R);l.set(xlabel=H,ylabel='Error (μm)')
ridge=read(base/'embedding/ridge_selection.csv')
for j,(std,lab) in enumerate([('False','Original'),('True','Standardized')]):
 q1.bar(lab,min(float(v2['val_MAE_um']) for v2 in ridge if v2['standardize']==std),color=C[j],width=.5)
q1.set(ylabel='Validation MAE (μm)')
save('4_4')
rows=read(src/'folds.csv')
def dev(method,condition='clean'):
 z=[v2 for v2 in rows if v2['method']==method and v2['condition']==condition]
 h=np.unique(col('h_um',z));y=np.array([col('error_um',z)[col('h_um',z)==i] for i in h])
 return h,y
a,b=grid(['Original window','110 ns window'])
for aa,cond in zip([a,b],['clean','crop_110ns']):
 h,y=dev('drsn',cond)
 aa.errorbar(h,y.mean(1),yerr=y.std(1,ddof=1),fmt='o',ms=4,capsize=2,label='Direct')
 h,y=dev('peak_cubic',cond);aa.plot(h,y[:,0],'s',ms=3.6,label='Cubic')
 aa.axhline(0,c='gray',lw=.65);aa.set(xlabel=H,ylabel='Error (μm)');aa.legend(ncol=2,loc='lower left',fontsize=10);aa.margins(y=.18)
save('4_5')
a,b=grid(['Predicted thickness','Absolute error'])
a.plot([6,8],[6,8],ls='--',c='gray')
for met,lab,mk in zip(['peak_cubic','drsn','residual_drsn'],['Cubic','Direct','Corrected'],['o','x','+']):
 h,y=dev(met)
 a.plot(h,h+y.mean(1),mk,ms=6,mfc='none',label=lab);b.semilogy(h,abs(y).mean(1),mk+'-',ms=4,label=lab)
a.set(xlabel=H,ylabel=R);a.legend()
b.set(xlabel=H,ylabel='Mean absolute error (μm)')
save('4_7')
a,b=grid(['Mean absolute error','Maximum absolute error'],height=4.3)
rows=read(P/'verified/combined_summary.csv')
for aa,key,lab in [(a,'MAE_um','MAE (μm)'),(b,'max_abs_um','Maximum absolute error (μm)')]:
 for i,(met,label) in enumerate(zip(['cubic','direct_nom','direct_aug','residual_nom','residual_aug'],['Cubic','Direct','Direct + aug.','Residual','Residual + aug.'])):
  data={rr['condition']:float(rr[key]) for rr in rows if rr['method']==met}
  yy=[data[k1] for k1 in ['nominal','shift','dilation','noise_jitter','noise20','spot3','spot10','late2']]
  aa.scatter(np.arange(8)+(i-2)*.137,yy,marker='os^vD'[i],label=label,s=23)
 aa.set(yscale='log',ylabel=lab);aa.grid(axis='y',lw=.45,alpha=.35);aa.set_xticks(range(8),['Original','Shift','Scaling','Combined','20 dB','3 μm','10 μm','Late'],rotation=35,ha='right',fontsize=10.5)
 aa.set_ylim(top=aa.get_ylim()[1]*17);aa.legend(ncol=2,fontsize=9.3,loc='upper left',columnspacing=.8)
save('4_8')
