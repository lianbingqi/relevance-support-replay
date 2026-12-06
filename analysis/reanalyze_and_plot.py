"""Reproduce descriptive diagnostics and paper figures from source-result snapshots.

The two TSV files in this directory are rounded transfers of the source GitHub
CSV files (listed in analysis/README.md). Rounding does not change any ranks,
signs, counts or the plotted three-decimal published numbers.
"""
from pathlib import Path
import os
from collections import Counter
import itertools
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

BASE = Path(__file__).resolve().parent
FIG = BASE.parent / 'paper' / 'figures'
FIG.mkdir(exist_ok=True, parents=True)
# If the canonical repository is available, use its full-precision CSVs.
# Otherwise use the compact rounded snapshots included in this revision.
repo_env = os.environ.get('RSR_REPO', '').strip()
repo = Path(repo_env) if repo_env else None
if repo is not None:
    path = repo / 'results/synthetic_v2/e2_matched_checkpoint_utility_development/checkpoint_utility_summary.csv'
    path_auc = repo / 'results/synthetic_v2/per_nonstationary_postswitch_v2/paired_auc_development.csv'
    if not (path.is_file() and path_auc.is_file()):
        raise FileNotFoundError('RSR_REPO lacks the required canonical CSVs')
    df = pd.read_csv(path).rename(columns={'checkpoint_step':'step',
        'mean_compatibility_mse':'mse','method':'candidate'})
    df['schedule'] = df.schedule.map({'ABA':'A','ABD':'D'})
    df['candidate'] = df.candidate.map({'retrieved_top50':'R', 'uniform50':'U','least_relevant50':'L'})
    base = pd.read_csv(path_auc).rename(columns={'uniform_minus_recent_AUC':'uniform_minus_recent',
         'per_minus_recent_AUC':'per_minus_recent'})
    base['schedule'] = base.schedule.map({'ABA':'A','ABD':'D'})
else:
    df = pd.read_csv(BASE / 'e2_checkpoint_summary_snapshot.tsv', sep=r'\s+')
    base = pd.read_csv(BASE / 'per_paired_auc_snapshot.tsv', sep=r'\s+')
assert len(df)==72 and len(base)==6
assert df.groupby(['seed','schedule','step']).size().eq(3).all()
assert set(df.candidate)=={'R','U','L'}
assert set(df.schedule)=={'A','D'}

rank_rows=[]
summary=[]
for (seed,sched,step),g in df.groupby(['seed','schedule','step'],sort=True):
    gm = g.sort_values('mse').reset_index(drop=True)
    gu = g.sort_values('utility_mean',ascending=False).reset_index(drop=True)
    for i,row in gm.iterrows():
        rank_rows.append({'seed':seed,'schedule':sched,'step':step,
                          'candidate':row.candidate,'mse_rank':i+1,
                          'utility_rank':int(gu.index[gu.candidate==row.candidate][0])+1})
    m = gm.iloc[0]
    summary.append({'seed':seed,'schedule':sched,'step':step,
                    'min_mse_candidate':m.candidate,'best_utility_candidate':gu.iloc[0].candidate,
                    'selected_best':bool(m.candidate==gu.iloc[0].candidate),
                    'selected_utility':float(m.utility_mean),
                    'selected_utility_negative':bool(m.utility_mean<0)})
rank=pd.DataFrame(rank_rows)
summary=pd.DataFrame(summary)
assert len(rank)==72 and len(summary)==24
assert summary.selected_best.sum()==8
assert summary.selected_utility_negative.sum()==16
pair=[]
for (seed,sched,step),g in df.groupby(['seed','schedule','step'],sort=True):
    for (_,a),(_,b) in itertools.combinations(g.iterrows(),2):
        product=(a.mse-b.mse)*(a.utility_mean-b.utility_mean)
        assert product!=0
        pair.append({'seed':seed,'schedule':sched,'step':step,'concordant':bool(product<0)})
pair=pd.DataFrame(pair)
assert len(pair)==72 and pair.concordant.sum()==35
assert pair.loc[pair.schedule=='A','concordant'].sum()==21
assert pair.loc[pair.schedule=='D','concordant'].sum()==14
sign_flip=((df.utility_min<0)&(df.utility_max>0)).sum()
assert sign_flip==35
stats={
 'checkpoints':24,'candidate_sets':72,'min_mse_is_best_utility':int(summary.selected_best.sum()),
 'min_mse_has_negative_utility':int(summary.selected_utility_negative.sum()),
 'pairwise_rank_agree':int(pair.concordant.sum()),'pairwise_rank_disagree':int((~pair.concordant).sum()),
 'pairwise_rank_agreement':float(pair.concordant.mean()),
 'utility_sign_switches_across_three_replicates':int(sign_flip),
 'by_schedule':{}
}
for code,title in [('A','ABA'),('D','ABD')]:
    ss=summary[summary.schedule==code]
    pp=pair[pair.schedule==code]
    stats['by_schedule'][title]={
        'checkpoint_n':len(ss),'top1_matches':int(ss.selected_best.sum()),
        'top1_negative_utility':int(ss.selected_utility_negative.sum()),
        'pairwise_concordant':int(pp.concordant.sum()),
        'pairwise_comparisons':len(pp)
    }
print(json.dumps(stats,indent=2))
(BASE/'audit_summary.json').write_text(json.dumps(stats,indent=2)+'\n')
rank.to_csv(BASE/'derived_candidate_rank_table.csv',index=False)
summary.to_csv(BASE/'derived_checkpoint_top1_table.csv',index=False)

# Figure 2: seed-level paired effects. One-column, two stacked schedules.
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':8,'axes.titlesize':9,'axes.labelsize':8})
fig,axs=plt.subplots(2,1,figsize=(3.38,4.3),sharex=True)
colors={1:'#334155',2:'#0d9488',3:'#c2410c'}
for j,(code,title) in enumerate([('A','ABA: recurrence'),('D','ABD: novelty')]):
    ax=axs[j]
    sub=base[base.schedule==code].sort_values('seed')
    for _,r in sub.iterrows():
        vals=[r.uniform_minus_recent,r.per_minus_recent]
        ax.plot([0,1],vals,color=colors[r.seed],marker='o',markersize=4.8,linewidth=1.5,zorder=3)
        ax.annotate(f'{int(r.seed)}',(-.11,vals[0]),ha='right',va='center',fontsize=7,color=colors[r.seed],fontweight='bold')
    ax.axhline(0,color='#64748b',linestyle='--',lw=1,zorder=1)
    ax.set_xlim(-.27,1.13);ax.set_ylim(-1.36,1.38)
    ax.set_title(title,weight='bold',loc='left',pad=5)
    ax.grid(axis='y',alpha=.17)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(labelsize=8)
axs[1].set_xticks([0,1],['Uniform','PER'])
fig.supylabel(r'$\Delta$ normalized AUC(0--2k) vs Recent',fontsize=8,x=.018)
fig.text(.98,.025,'Lines pair methods within each seed (labels 1--3).',ha='right',fontsize=7,color='#475569')
fig.subplots_adjust(left=.23,right=.99,top=.95,bottom=.15,hspace=.35)
fig.savefig(FIG/'paired_auc_seedwise.pdf',bbox_inches='tight',pad_inches=.04)
fig.savefig(BASE/'paired_auc_seedwise.png',dpi=170,bbox_inches='tight',pad_inches=.04)
plt.close(fig)

# E2 evidence: actual measurements and within-checkpoint ranks, split by schedule.
fig,axs=plt.subplots(2,2,figsize=(6.85,5.65),gridspec_kw={'height_ratios':[1.25,1]},constrained_layout=False)
method_shapes={'R':'o','U':'s','L':'^'}
method_colors={'R':'#0d9488','U':'#2563eb','L':'#b45309'}
method_names={'R':'Retrieved top-50','U':'Uniform bank-50','L':'Least-relevant 50'}
for col,(code,title) in enumerate([('A','ABA: recurrence'),('D','ABD: novelty')]):
    ax=axs[0,col];sub=df[df.schedule==code]
    for m in ['R','U','L']:
        g=sub[sub.candidate==m]
        ax.scatter(g.mse,g.utility_mean,s=25,marker=method_shapes[m],
                   color=method_colors[m],edgecolor='white',linewidth=.25,alpha=.85,
                   label=method_names[m],zorder=4)
    ax.set_xscale('log');ax.set_yscale('symlog',linthresh=100,linscale=.7)
    ax.set_xlim(.009,5.2);ax.set_ylim(-6e4,6e4)
    ax.axhline(0,color='#475569',linewidth=.9,linestyle='--')
    ax.set_title(title,loc='left',fontweight='bold')
    ax.grid(alpha=.15,which='both')
    ax.spines[['top','right']].set_visible(False)
    ax.set_xlabel('Predictive compatibility MSE (lower = better)')
    if col==0:ax.set_ylabel('Local utility vs current-only (raw return)')
    else:ax.tick_params(axis='y',labelleft=False)
    ax.tick_params(labelsize=7)
    heat=axs[1,col]
    m=np.zeros((3,3),dtype=int)
    for _,r in rank[rank.schedule==code].iterrows():m[int(r.utility_rank)-1,int(r.mse_rank)-1]+=1
    im=heat.imshow(m,cmap='Blues',vmin=0,vmax=7,aspect='auto')
    for i in range(3):
        for k in range(3):
            v=int(m[i,k]);heat.text(k,i,str(v),ha='center',va='center',fontsize=11,fontweight='bold',color='white' if v>=5 else '#0f172a')
    heat.set_xticks([0,1,2],['1','2','3']);heat.set_yticks([0,1,2],['1','2','3'])
    heat.set_xlabel('Predictive MSE rank (1 = lowest)')
    if col==0:heat.set_ylabel('Return utility rank (1 = highest)')
    else:heat.tick_params(axis='y',labelleft=False)
    heat.set_title(f"Rank ordering: {stats['by_schedule'][title.split(':')[0]]['pairwise_concordant']}/36 pairwise agreements",loc='left',fontsize=8)
    for spine in heat.spines.values():spine.set_visible(False)
fig.legend([plt.Line2D([0],[0],marker=method_shapes[k],color='none',markerfacecolor=method_colors[k],markersize=6) for k in ['R','U','L']],
           [method_names[k] for k in ['R','U','L']],loc='lower center',ncol=3,bbox_to_anchor=(.52,-.015),frameon=False,fontsize=8)
fig.subplots_adjust(left=.125,right=.99,top=.95,bottom=.13,wspace=.20,hspace=.41)
fig.savefig(FIG/'e2_relationship.pdf',bbox_inches='tight',pad_inches=.05)
fig.savefig(BASE/'e2_relationship.png',dpi=170,bbox_inches='tight',pad_inches=.05)
plt.close(fig)
