"""Render all main and supplementary plots from local source tables."""
import json
import os
from pathlib import Path
import sys
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from PIL import Image

root=Path(__file__).resolve().parent
src=root/'source'

root.mkdir(exist_ok=True)
for folder in ['PDF','PNG','QA','SVG','TIFF']:
    (root/folder).mkdir(exist_ok=True)
if os.getenv('NATURE_SCRIPTS'):
    sys.path.insert(0,os.environ['NATURE_SCRIPTS'])
    from audit_panel_alignment import require_matplotlib_panel_alignment

navy='#142E43'
blue='#006C79'
orange='#BC502E'
purple='#67539E'
muted='#465C6B'
grid='#DBE3E7'
pale='#E5F3F4'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Arial','Helvetica'],'font.size':7.5,'axes.labelsize':7.5,
    'xtick.labelsize':7,'ytick.labelsize':7.2,'text.color':navy,'axes.labelcolor':muted,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.linewidth':.6,'axes.edgecolor':'#96AAB6','xtick.color':muted,'ytick.color':navy,
    'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True,
    'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white'})
def table(key):
    return pd.read_csv(src/f'{key}.tsv',sep='\t')
def layout(rows,cols,height,left=.12,right=.975,top=.78,bottom=.19,wspace=.43,hspace=.62):
    fig,axs=plt.subplots(rows,cols,figsize=(178/25.4,height/25.4),squeeze=False)
    fig.subplots_adjust(left=left,right=right,top=top,bottom=bottom,wspace=wspace,hspace=hspace)
    return fig,axs.flatten()
def head(ax,letter,title):
    ax.annotate(letter,(0,1),xycoords='axes fraction',xytext=(-13,8),textcoords='offset points',
                fontsize=8.4,ha='center',weight='bold',color='white',
                bbox=dict(boxstyle='round,pad=.19',facecolor=navy,edgecolor='none'))
    ax.annotate(title,(0,1),xycoords='axes fraction',xytext=(-2,8),textcoords='offset points',
                fontsize=8.2,weight='bold')
def guide(ax,axis='x'):
    ax.grid(axis=axis,color=grid,lw=.55)
def rows(ax,labels):
    ax.set_yticks(range(len(labels)),labels)
    ax.set_ylim(len(labels)-.45,-.55)
    guide(ax)
def key(fig,items,y=.99):
    handles=[Line2D([],[],marker=m,color=c,ls='none',ms=4.4,label=t) for t,c,m in items]
    fig.legend(handles=handles,ncol=len(handles),loc='upper center',bbox_to_anchor=(.5,y),
               fontsize=7.5,handlelength=1,handletextpad=.35,columnspacing=2,borderaxespad=0)
def finish(fig,name):
    fig.canvas.draw()
    if os.getenv('NATURE_SCRIPTS'):
        require_matplotlib_panel_alignment(fig,json_out=root/'QA'/f'{name}.alignment.json')
    fig.savefig(root/'PDF'/f'{name}.pdf',metadata={'CreationDate':None})
    fig.savefig(root/'SVG'/f'{name}.svg')
    if not os.getenv('PREVIEW'):
        fig.savefig(root/'TIFF'/f'{name}.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    if not os.getenv('PREVIEW'): fig.savefig(root/'PNG'/f'{name}.png',dpi=600)
    plt.close(fig)
def points(ax,n,lo,hi):
    extent=json.loads((src/f'{n}_extent.json').read_text())
    ax.imshow(Image.open(src/f'{n}_points.png'),extent=extent,aspect='auto',interpolation='none',zorder=2)
    ax.plot([lo,hi],[lo,hi],color=muted,ls='--',lw=.8,zorder=1)
    pad=(hi-lo)*.045
    ax.set(xlim=(lo-pad,hi+pad),ylim=(lo-pad,hi+pad))
    guide(ax,'both')
def number(ax,y,value,col):
    ax.text(.998,y,value,transform=ax.get_yaxis_transform(),va='center',ha='right',color=col,fontsize=7.3,weight='bold')

fig,(a,b)=layout(1,2,46,left=.063,right=.974,top=.822,bottom=.234,wspace=.316)
head(a,'a','Restricted Jacobian spectrum')
head(b,'b','Identifiable genes')
df=table('2a')
a.axvspan(-17,-10,fc='#FBF0E9')
a.axvline(-10,ls='--',color=muted,lw=.8)
a.text(-10.6,23,'Cutoff',ha='right',color=muted,fontsize=7)
for r in df.itertuples():
    a.bar(r.left,r.genes,width=r.width,color=orange if r.left<-10 else blue,align='edge',lw=.45,edgecolor=orange if r.left<-10 else blue)
a.set(xlim=(-17,1),ylim=(0,27),xticks=[-16,-12,-8,-4,0],yticks=[0,6,12,18,24],
      xlabel='log₁₀ smallest singular value',ylabel='Genes')
a.text(-15.8,17,'16 genes',color=orange,fontsize=7.2,weight='bold')
zoom=a.inset_axes([.489,.30,.332,.51])
z=df[df.left>-10]
zoom.bar(z.left,z.genes,width=z.width*.86,color=blue,align='edge')
zoom.set(xlim=(-1.8,.4),ylim=(0,25),xticks=[-1.5,-.75,0],yticks=[0,24])
zoom.tick_params(pad=2)
zoom.set_xticks([-1.5,-.75,0],labels=["−1.5","−0.75","0"])
zoom.set_title('123 genes',fontsize=7.1,color=blue,pad=3,weight='bold')
zoom.spines['left'].set_visible(True)
df=table('2b')
rows(b,[f'{r.pool}\n(n = {r.genes})' for r in df.itertuples()])
b.grid(False)
for i,v in enumerate(df.percent):
    b.barh(i,v,height=.35,color=blue)
    b.barh(i,100-v,left=v,height=.35,color='#DCE6ED')
    b.text(1,i-.37,f'{v:.1f}% identifiable',va='center',ha='left',color=blue,fontsize=7,weight='bold')
    b.text(99,i-.37,f'{100-v:.1f}% unresolved',va='center',ha='right',color=muted,fontsize=7)
b.set(xlim=(0,100),ylim=(1.42,-.68),xticks=[0,25,50,75,100],xlabel='Share of genes (%)')
finish(fig,'Fig2')

fig,(a,b,c)=layout(1,3,49,left=.119,right=.982,top=.823,bottom=.218,wspace=.53)
for ax,letter,title in zip([a,b,c],'abc',['Single sample','Multi-run error','Interval coverage']):
    head(ax,letter,title)
df=table('3a')
rows(a,df.method)
a.grid(False)
a.axhspan(-.5,.5,color=pale,zorder=-3)
a.tick_params(axis='x',length=2)
for i,r in enumerate(df.itertuples()):
    col=[blue,orange,purple][i]
    a.plot([r.q1,r.q3],[i,i],lw=5,color=col,alpha=.32,solid_capstyle='butt')
    a.plot([r.q1,r.q3],[i,i],'|',color=col,ms=6)
    a.plot(r.median,i,'osD'[i],color=col,ms=5.5,mec='white',mew=.6)
    a.annotate(f'{r.median:.2f}',(r.median,i),xytext=(0,6),textcoords='offset points',ha='center',color=col)
a.set(xlim=(0,1.55),xticks=[0,.5,1,1.5],xlabel='Per-gene log₂ MAE')
df=table('3bc')
rows(b,df.setting)
rows(c,['']*4)
c.axvline(.95,ls='--',lw=.8,color=muted)
for ax,values,limit,ticks,label in [(b,df.mae,3.38,[0,1,2],'Median log₂ MAE'),(c,df.coverage,1.46,[0,.5,1],'Coverage')]:
    ax.set(xlim=(-.045,limit),xticks=ticks,xlabel=label)
    ax.axhspan(-.48,.48,facecolor=pale,zorder=-3)
    for i,v in enumerate(values):
        col=orange if i else blue
        ax.plot([0,2.35 if ax==b else 1],[i,i],lw=.7,color='#B8CBD3',zorder=1)
        ax.plot(v,i,marker='s' if i else 'o',ms=5.9,color=col,mec='white',mew=.6,zorder=4)
        number(ax,i,f'{v:.3f}' if ax==b else f'{v:.1%}',col)
c.xaxis.set_major_formatter(PercentFormatter(1))
finish(fig,'Fig3')

fig,axs=layout(2,2,111,left=.143,right=.977,top=.889,bottom=.096,wspace=.467,hspace=.46)
df=table('4')
assert len(df)==10 and (df.auc_pq>df.auc_ib).sum()==8
assert not df.duplicated(['sample','enzyme']).any()
key(fig,[('π-ProQuant',blue,'o'),('IsoBayes',orange,'s')],.989)
for j,(ax,letter,title) in enumerate(zip(axs,'abc',['Gain in presence AUC','Reduction in error','Reference coverage'])):
    head(ax,letter,title)
    rows(ax,[f'{r.sample}   {r.enzyme}' for r in df.itertuples()])
    ax.axhspan(5.5,9.55,color=pale,zorder=-2)
    ax.axhline(5.5,color='#9CBBBE',lw=.65)
    if j==2:
        ax.set(xlim=(0,1),xticks=[0,.25,.5,.75,1])
        for k,(u,v) in enumerate(zip(df.coverage_pq,df.coverage_ib)):
            ax.plot([u,v],[k,k],color='#849CA9',lw=1.4)
            ax.plot(u,k,'o',ms=5,color=blue,mec='white',mew=.45)
            ax.plot(v,k,'s',ms=4.5,color=orange,mec='white',mew=.45)
        continue
    diff=(df.auc_pq-df.auc_ib) if j==0 else (df.mae_ib-df.mae_pq)
    lim,ticks=((-0.125,.255),[-.1,0,.1,.2]) if j==0 else ((-.925,.335),[-.8,-.4,0,.2])
    ax.set(xlim=lim,xticks=ticks)
    ax.axvline(0,lw=.9,color=navy,zorder=2)
    for k,v in enumerate(diff):
        col=blue if v>0 else orange
        ax.barh(k,v,height=.52,color=col,zorder=3)
    ax.set_xlabel('AUC difference  (π-ProQuant − IsoBayes)' if j==0 else 'Log₂ MAE difference  (IsoBayes − π-ProQuant)',fontsize=7)

axs[2].axvline(.95,lw=.8,ls='--',color=muted)
axs[2].xaxis.set_major_formatter(PercentFormatter(1))
axs[2].set_xlabel('Reference inside 95% interval')
d=axs[3]
head(d,'d','Held-out abundance')
points(d,4,0,1)
d.set(xlabel='Held-out proportion',ylabel='π-ProQuant estimate')
finish(fig,'Fig4')

fig,axs=layout(1,3,51,left=.192,right=.983,top=.82,bottom=.212,wspace=.25)
df=table('5')
for j,(ax,title,metric,col,mark) in enumerate(zip(axs,['Spearman ρ','95% CI overlap','Gene-total r'],['spearman','overlap','pearson'],[blue,purple,navy],['o','s','D'])):
    head(ax,'abc'[j],title)
    rows(ax,[f'{r.dataset}  ({r.genes:,})' for r in df.itertuples()] if j==0 else ['']*5)
    ax.set(xlim=(.585,1.17),xticks=[.6,.7,.8,.9,1],xlabel='vs IsoBayes' if j<2 else 'vs SEPepQuant')
    for k,v in enumerate(df[metric]):
        if k%2==0: ax.axhspan(k-.48,k+.48,fc='#F1F6F8',zorder=-2)
        if np.isnan(v):
            number(ax,k,'NA',muted)
            continue
        ax.plot([.6,1],[k,k],color='#BDCED5',lw=.75)
        ax.plot(v,k,marker=mark,color=col,ms=5.8,mec='white',mew=.65)
        number(ax,k,format(v,'.3f' if j==2 else '.2f'),col)
fig.text(.014,.875,'Dataset (genes)',fontsize=7.4,weight='bold')
finish(fig,'Fig5')

fig,(a,b,c,d)=layout(2,2,91,left=.088,right=.968,top=.853,bottom=.125,wspace=.35,hspace=.647)
for ax,letter,title in zip([a,b,c,d],'abcd',['Change in proportion','Detection by assigned effect','Whole-proteome scaling','Matched HCC input']):
    head(ax,letter,title)
points(a,6,-.6,.6)
a.set(xlabel='True change',ylabel='Estimated change',xticks=[-.6,-.3,0,.3,.6],yticks=[-.6,-.3,0,.3,.6])
df=table('6b')
b.axvspan(-.5,.5,color='#F5F0EA',zorder=-1)
guide(b,'y')
b.legend(handles=[Line2D([],[],marker=m,ls='none',color=col,label=name,ms=4) for m,col,name in [('o',blue,'Isoforms'),('s',orange,'Genes')]],loc='lower center',bbox_to_anchor=(.5,1.245),ncol=2,handlelength=1,columnspacing=1.3)
for unit,col,offset,m in [('isoform',blue,-.1,'o'),('gene',orange,.1,'s')]:
    part=df[df.unit==unit].iloc[:4]
    assert np.allclose(part.calls/part.eligible,part.rate)
    b.errorbar(np.arange(4)+offset,part.rate,yerr=[part.rate-part.exact_ci95_low,part.exact_ci95_high-part.rate],
               fmt=m,color=col,capsize=2.6,ms=4.6,lw=1.15,mec=col)
b.set(ylim=(-.042,1),yticks=[0,.25,.5,.75,1],xlim=(-.5,3.5),xticks=range(4),xticklabels=['0 (FPR)','0.10','0.25','0.50'],xlabel='Assigned effect',ylabel='Call rate')
b.yaxis.set_major_formatter(PercentFormatter(1))
df=table('6c')
guide(c,'y')
c.scatter(df.genes,df.seconds,s=90,color=pale,edgecolor='none')
c.plot(df.genes,df.seconds,'o-',color=blue,ms=5.5,lw=1.45,mec='white',mew=.75)
c.set(xlim=(0,8450),ylim=(0,50),xticks=[0,2000,4000,6000,8000],xlabel='Genes quantified',ylabel='Runtime (s)')
c.annotate('43.2 s',(7950,43.2),xytext=(-10,0),textcoords='offset points',ha='right',weight='bold',color=blue)
df=table('6d')
d.set_xscale('log')
rows(d,df.method)
guide(d)
d.minorticks_off()
d.tick_params(axis='x',length=2)
d.set(xlim=(1,390000),xticks=[1,10,100,1000,10000],xticklabels=['1','10','100','1k','10k'],xlabel='Runtime (s, log₁₀ scale)')
for i,(v,t,col) in enumerate(zip(df.seconds,['5.1 s','10.3 s','3.7 h'],[blue,orange,purple])):
    d.plot([1,18000],[i,i],color=grid,lw=.9)
    d.plot(v,i,marker='osD'[i],color=col,ms=6)
    number(d,i,t,col)
finish(fig,'Fig6')

for i,xlabel in enumerate(['Intensity divisor','Pseudocount strength','Dropout parameter','Isoforms per gene','Multinomial depth'],1):
    df=table(f'S{i}')
    fig,(a,b)=layout(1,2,49,left=.071,right=.978,top=.773,bottom=.207,wspace=.268)
    head(a,'a','Error across genes')
    head(b,'b','Coverage across genes')
    key(fig,[('π-ProQuant',blue,'o'),('Unique only',orange,'s'),('Proportional',purple,'D')],.991)
    assert not df.duplicated(['level','seed']).any()
    levels=sorted(df.level.unique())
    labels=[f'{x:g}' for x in levels]
    if i==4:
        labels=['2 (100)','3 (100)','5 (67)','8 (3)']
        xlabel+=' (genes)'
    if i==5: labels=[f'{x:,.0f}' for x in levels]
    for ax in (a,b):
        guide(ax,'y')
        ax.set(xticks=range(4),xticklabels=labels,xlim=(-.5,3.5),xlabel=xlabel)
    for field,marker,col,shift in [('em','o',blue,-.267),('unique','s',orange,0),('proportional','D',purple,.267),('coverage','o',blue,0)]:
        ax=b if field=='coverage' else a
        if i==4 and field in ['em','coverage']:
            ax.axvspan(2.5,3.5,fc='#FAF1E9',zorder=-3)
        for j,level in enumerate(levels):
            values=df.loc[df.level==level,field].values
            assert len(values)==20 and np.isfinite(values).all()
            x=j+shift
            width=.12 if ax==a else .205
            jitter=np.random.default_rng(j+120).permutation(np.linspace(-1,1,len(values)))
            dots=x+(.092 if ax==a else .22)+jitter*(.036 if ax==a else .088)
            center=x-(.042 if ax==a else .118)
            ax.scatter(dots,values,s=4.6 if ax==a else 6,c=col,alpha=.54,linewidths=0,marker=marker,zorder=3)
            ax.boxplot([values],positions=[center],widths=width,whis=(0,100),manage_ticks=False,patch_artist=True,
                boxprops=dict(facecolor=mpl.colors.to_rgba(col,.17),edgecolor=col,linewidth=.85),
                capprops=dict(color=col,linewidth=.75),whiskerprops=dict(color=col,linewidth=.7),
                medianprops=dict(color=navy,linewidth=1.05),showfliers=False)
    a.set_ylabel('Median log₂ MAE')
    a.set_ylim(bottom=0)
    b.axhline(.95,color=muted,lw=.85,ls='--')
    b.set_ylim(df.coverage.min()-.022,min(1.015, max(.966,df.coverage.max()+.017)))
    b.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    b.set_ylabel('Mean coverage')
    finish(fig,f'FigS{i}')
