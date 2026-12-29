import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle,Patch
from matplotlib.colors import ListedColormap
import numpy as np
from pairs import grid as rawgrid
def grid(i,a,w):return rawgrid(i,128,a,w)
plt.rcParams.update({'font.family':'Times New Roman','font.size':10,'svg.fonttype':'path','axes.unicode_minus':False})
blue='#105579';green='#00867b';amber='#c35718';gray='#e6ebef';dark='#162f40'
def export(f,n):
 f.savefig(n+'.png',dpi=600,bbox_inches='tight',pad_inches=.05)
 f.savefig(n+'.svg',bbox_inches='tight',pad_inches=.05)
fig,axs=plt.subplots(1,3,figsize=(7.5,2.98))
fig.subplots_adjust(left=.078,right=.986,top=.86,bottom=.24,wspace=.36)
a=grid("C1",1,32)[32,:65,:65];b=grid("C1",1,64)[32]
assert np.bincount((2*a+b).ravel()).tolist()==[2149,821,806,449]
for j,(x,m,t) in enumerate(zip(axs,[a,b,2*a+b],['(a) Side 32','(b) Side 64','(c) Same origin'])):
 x.imshow(m,interpolation='nearest',origin='lower',cmap=ListedColormap([gray,blue] if j<2 else [gray,green,amber,blue]))
 x.set_title(t,fontsize=12,pad=6)
 x.set_xticks([0,16,32,48,64]);x.set_yticks([0,16,32,48,64]);x.tick_params(labelsize=11.5,length=2,pad=2)
 for sp in x.spines.values():sp.set_color('#90a1ab')
 if j==0:x.set_ylabel('Axis 3 origin',fontsize=12)
 if j==1:x.set_xlabel('Axis 2 origin',fontsize=12,labelpad=2)
fig.legend(handles=[Patch(color=v,label=t) for v,t in [(gray,'No span'),(blue,'Spanning'),(green,'Gain'),(amber,'Loss')]],loc='lower center',ncol=4,frameon=False,fontsize=12,bbox_to_anchor=(.51,-.04),handlelength=1)
export(fig,"pair")
f,x=plt.subplots(figsize=(7.5,2.17));x.set_xlim(-.15,16.1);x.set_ylim(-.6,4.25);x.axis('off')
def lab(u,v,t,sz=12,c=dark):
 x.text(u,v,t,ha='center',va='center',color=c,fontsize=sz)
for off,title in [(0,'(a) Each slice'),(5.95,'(b) Old edges'),(11.8,'(c) After merging')]:
 lab(off+2.1,3.93,title)
for y in range(3):
 for z in range(5):
  clr=green if y==2 else blue if z in (0,4) else gray
  x.add_patch(Rectangle((.3+z*.76,2.54-y*.76),.723,.723,color=clr,lw=0))
  if y==0 and z in (0,4):lab(.66+z*.76,2.90,'A' if z==0 else 'B',11.5,'white')
x.plot([.14,4.22],[1.76,1.76],ls='--',color='white',lw=1.1)
lab(2.13,.35,'Two old rows + one new',11.5)
for p in (5.05,10.92):
 x.annotate('',(p+.51,2.09),(p-.47,2.09),arrowprops=dict(arrowstyle='->',color='#687d89',lw=1.5))
for xc,y,txt,t2,col in [(8.05,2.88,'A','A′',blue),(8.05,1.35,'B','B′',blue),(13.90,2.09,'C','C′',green)]:
 x.plot([xc-1.18,xc+1.18],[y,y],lw=2.1,color=col)
 for shift,l in [(-1.18,txt),(1.18,t2)]:
  x.scatter([xc+shift],[y],s=435,color=col,zorder=3)
  x.text(xc+shift,y,l,ha='center',va='center',fontsize=12,color='white',zorder=4)
lab(8.05,.35,'4 contacts, 2 edges',11.5);lab(13.90,.35,'3 candidates, 1 edge',11.5)
export(f,'interface')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.mathtext import math_to_image
from matplotlib.font_manager import FontProperties as FP
from pathlib import Path
import numpy as np,csv
plt.rcParams.update({'mathtext.fontset':'stix','font.family':['Times New Roman'],'axes.unicode_minus':False,'svg.fonttype':'path'})
def table(fn):return list(csv.DictReader(open('../records/'+fn+'.csv')))
A=table('main');B=table('equal_output')
xs=[1,3,5,9]
l=np.array([[float(t['AX_saved_vs_TJ'])*100 for t in A if t['i']==u['i']] for u in B])
r=np.array([[100*float(t[k])/float(t['G1_s']) for k in ('G1_s','G3_s','G9_s')]for t in B])
fig,axes=plt.subplots(1,2,figsize=(7.15,3.08))
fig.subplots_adjust(left=.075,right=.972,bottom=.24,top=.83,wspace=.26)
for ax,v,labels,title,ydata,lim in zip(axes,[l,r],[xs,[1,3,9]],['(a) Time saved by AX vs. TJ (%)','(b) Relative time for nine sizes (%)'],[range(0,31,10),range(40,101,20)],[(-5,32),(30,107)]):
 x=np.arange(len(labels))
 for y in v:ax.plot(x,y,color='#93aabd',lw=.78,alpha=.78)
 med=np.median(v,axis=0);ax.plot(x,med,'o-',color='#094b6d',ms=4,lw=2.1)
 for j,y in enumerate(med):
  ax.annotate(f'{y:.1f}',(x[j],y),xytext=(0,7 if j!=0 or len(labels)==4 else -16),textcoords='offset points',fontsize=11.5,ha='center',color='#092f4c',weight='bold',bbox=dict(boxstyle='square,pad=0.05',fc='white',ec='none',alpha=.85))
 ax.set_axisbelow(True);ax.grid(axis='y',color='#d8dfe5',lw=.65)
 ax.set_xticks(x,labels);ax.set_xlim(-.22,len(labels)-.78);ax.set_yticks(list(ydata));ax.set_ylim(*lim)
 ax.spines[['top','right','left']].set_visible(False);ax.spines['bottom'].set_color('#99a8b5')
 ax.tick_params(length=0,labelsize=11.5,pad=4)
 ax.set_title(title,fontsize=12,pad=8,loc='left')
 ax.set_xlabel('Number of window sizes' if len(labels)==4 else 'Sizes per group',fontsize=12)
fig.savefig('fig1.png',dpi=600);fig.savefig('fig1.svg')
