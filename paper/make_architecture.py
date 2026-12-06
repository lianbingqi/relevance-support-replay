"""Vector schematic of implemented online experiments and offline utility interventions."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig,ax=plt.subplots(figsize=(7.1,3.2))
ax.set_xlim(0, 710);ax.set_ylim(0, 320);ax.axis('off')
fig.subplots_adjust(left=0,right=1,bottom=0,top=1)
navy='#25354a'; teal='#17766f'; pale='#eef4f6'; light='#e9f4f1'; grey='#637485'
def box(x,y,w,h,text,fc=pale,ec=navy,fs=8.2):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=4',linewidth=.9,facecolor=fc,edgecolor=ec))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs,color=navy,linespacing=1.25)
def arr(x,y,u,v,style='-',color=grey):
    ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=9,linewidth=.9,linestyle=style,color=color,shrinkA=1,shrinkB=1))
ax.text(9,307,'(a) Online adaptation',fontsize=10.5,weight='bold',color=navy)
ax.text(370,307,'(b) Local utility measurement',fontsize=10.5,weight='bold',color=navy)
ax.plot([354,354],[15,314],color='#c3cbd2',lw=.8)
box(15,260,324,34,'Common Recent-trained A1 / B trajectory')
arr(177,260,177,248)
box(15,209,324,39,'Matched switch checkpoint\nABA or ABD; separate replay forks')
arr(177,209,177,193)
box(15,150,148,43,'State-only DDQN\nOnline interactions')
box(191,150,148,43,'Frozen GRU and bank\nLearned / gated variants',light,teal,7.6)
arr(163,175,191,175);arr(191,158,163,158)
ax.text(177,139,'Replay selection',ha='center',fontsize=7.8,color=grey)
arr(89,150,89,124)
box(15,81,324,43,'Replay branch updates and subsequent interactions\nRecent, Uniform, PER, Learned, Support, Self, Oracle',fs=7.8)
arr(177,81,177,63)
box(15,17,324,46,'Online evaluation\nEarly normalized AUC, recovery, raw return',light,teal)
box(370,260,325,34,'Separate Recent trajectories; 24 checkpoints')
arr(532.5,260,532.5,248)
box(370,209,325,39,'Frozen learner, optimizer and current data pool\nThree historical window sets → transition pools')
arr(450,209,450,190);arr(614,209,614,190)
box(370,143,157,47,'Current-only control\n64 current samples',pale,navy)
box(538,143,157,47,'Three historical mixtures\n51 old + 13 shared current',light,teal,7.6)
arr(448,143,448,128);arr(616,143,616,128)
box(370,91,325,37,'16 offline DDQN updates per arm\n3 paired minibatch replicates; no new training interactions',fs=7.5)
arr(450,91,450,74)
box(370,17,157,57,'Observed local utility\nMixed minus current-only\n5 matched greedy episodes',light,teal,7.8)
box(538,17,157,57,'Pre-update diagnostics\nMSE and gradient cosine\n(post-hoc rankings)',pale,navy,7.8)
arr(538,45,527,45,'--')
# dashed diagnostic link bypasses update arms, from frozen checkpoint around right edge
ax.plot([695,704,704],[228,228,45],ls='--',lw=.8,color=grey)
arr(704,45,695,45,'--')
fig.savefig(Path(__file__).parent/'figures/research_architecture.pdf',bbox_inches='tight',pad_inches=.025)
plt.close(fig)
