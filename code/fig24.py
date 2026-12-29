import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv,numpy as np
plt.rcParams.update({'font.family':'Times New Roman','font.size':10.4,'axes.unicode_minus':False,'svg.fonttype':'path'})
data={(t['sample'],t['condition']):t for t in csv.DictReader(open('../records/results24.csv')) if t['source']=='old'}
names=sorted(set(x[0]for x in data),key=lambda i:float(data[i,'erode']['flip_pct']))
f,ax=plt.subplots(1,2,figsize=(6.45,3.89),sharey=True)
f.subplots_adjust(left=.137,right=.976,top=.90,bottom=.21,wspace=.21)
for j,(key,title,lim,ticks) in enumerate([('flip_pct','(a) Changed decisions (%)',(-2,66),[0,15,30,45,60]),('saved_pct','(b) Time saved by X′ (%)',(8,26),[10,15,20,25])]):
 a=ax[j];y=np.arange(14);a.set_title(title,loc='left',color='#19384C',pad=7,fontsize=11)
 a.set_axisbelow(True);a.grid(axis='y',color='#E4EBEF',lw=.63);a.set_xlim(*lim);a.set_ylim(-.6,13.6);a.set_yticks(y,names);a.set_xticks(ticks)
 a.tick_params(length=0,pad=3,labelsize=10)
 a.spines[['top','right','left']].set_visible(False);a.spines['bottom'].set_color('#9DAFB8')
 for k,label,color,s,dy in [('erode','Erosion','#B64D18','o',.13),('dilate','Dilation','#005B82','D',-.13)]:
  x=[float(data[i,k][key])for i in names]
  a.scatter(x,y+dy,color=color,marker=s,s=19,label=label,zorder=4)
 if j==0:a.text(59,13.13,'62.21',ha='right',va='center',fontsize=10,color='#863814')
f.legend(*ax[0].get_legend_handles_labels(),ncol=2,loc='lower center',frameon=False,handletextpad=.15,columnspacing=1.6,bbox_to_anchor=(.55,.008))
f.savefig('sensitivity.png',dpi=600)
f.savefig('sensitivity.svg')
