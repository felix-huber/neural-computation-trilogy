import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
plt.rcParams.update({"pdf.fonttype":42,"font.size":10,"text.color":"#19354a","axes.labelcolor":"#19354a","xtick.color":"#19354a","ytick.color":"#19354a"})
rows=[json.loads(line) for line in Path('serial.jsonl').read_text().splitlines()]
x=[s["g"][0]/s["m"][0] for s in rows]
y=[min(s["g"][1])/min(s["m"][1]) for s in rows]
fig,ax=plt.subplots(figsize=(7.1,2.52))
ax.set_xscale("log",base=2)
ax.set(xlim=(.5,30),ylim=(.595,1.42))
ax.fill_between([1,30],.595,1,color='#fff0e8')
ax.axvline(1,lw=.8,c='#7c97a6')
ax.axhline(1,lw=.8,c='#7c97a6')
ax.set_xticks([.5,1,2,4,8,16],['0.5','1','2','4','8','16'])
ax.set_yticks([.6,.8,1,1.2,1.4])
for s,t in zip(x,y):
    color='#b33713' if s>1 and t<1 else '#007768' if s>1 and t>1 else '#294358'
    ax.scatter(s,t,s=49 if t<=.9 and s>1 else 28,facecolor=color,edgecolor='white',linewidth=.6,zorder=3,marker='v' if color=='#b33713' else 'o')
ax.text(1.13,1.33,'19 improved on both tests',color='#006353',weight='bold',fontsize=9)
ax.text(1.13,.669,'12 improved on random words\nbut failed sooner on repeats',color='#9a3618',weight='bold',fontsize=9)
ax.annotate('A₅, seed 17',xy=(22600/1062,853/1290),xytext=(7,.63),arrowprops={'arrowstyle':'-','color':'#9a3618'},color='#9a3618',fontsize=8.5)
ax.annotate('23×',xy=(4424/192,110/117),xytext=(19,.82),arrowprops={'arrowstyle':'-','color':'#9a3618'},color='#9a3618',fontsize=8)
ax.set_xlabel('Random horizon at 95% accuracy  ·  after / before')
ax.set_ylabel('Shortest repeat horizon\nafter / before')
for spine in ('top','right'):ax.spines[spine].set_visible(False)
for spine in ('bottom','left'):ax.spines[spine].set_color('#bfd0d9')
ax.tick_params(length=2)
fig.tight_layout(pad=.4)
fig.savefig('fig_paired.pdf',metadata={'CreationDate':None,'Creator':'What Random Tests Miss'})
