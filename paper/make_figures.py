from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
P = Path(__file__).parent / 'figures'
P.mkdir(exist_ok=True)

# scenario: schematic with the physical actuator's response to an identical right command
fig, ax = plt.subplots(figsize=(6.0,2.4))
ax.set_xlim(-.5,7.2); ax.set_ylim(-.3,2.4); ax.axis('off')
pos=[1,3.4,5.8]
for j,(x,tag,theta) in enumerate(zip(pos,['A','B','D'],[0,90,180])):
    ax.add_patch(plt.Circle((x,1.25), .62,fill=False, linewidth=1.5, edgecolor='#94a3b8'))
    ax.scatter([x],[1.25],s=25,c='#1e293b')
    dx=np.cos(np.deg2rad(theta))*.47;dy=np.sin(np.deg2rad(theta))*.47
    ax.arrow(x,1.25,dx,dy,head_width=.12,head_length=.12,fc='#0d9488',ec='#0d9488',lw=2)
    ax.text(x,2.08,f'{tag}: {theta}°',ha='center',fontsize=12,weight='bold')
    ax.text(x,.22,'right command',ha='center',fontsize=9,color='#64748b')
ax.text(2.19,1.25,'→',ha='center',va='center',fontsize=19,color='#94a3b8')
ax.text(4.6,1.25,'→',ha='center',va='center',fontsize=19,color='#94a3b8')
ax.text(3.4,-.15,'ABA returns to A   ·   ABD enters D',ha='center',fontsize=10,color='#334155')
fig.savefig(P/'scenario.pdf',bbox_inches='tight',pad_inches=.05);plt.close(fig)

print('Scenario figure regenerated; for v3 empirical figures run ../analysis/reanalyze_and_plot.py')
