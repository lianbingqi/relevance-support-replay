"""Descriptive, post-hoc E2 proxy comparison. No RL training or threshold fitting."""
from pathlib import Path
import itertools
import os
import pandas as pd

BASE = Path(__file__).resolve().parent
repo = os.environ.get('RSR_REPO', '').strip()
keys = ['seed', 'schedule', 'step']
if repo:
    df = pd.read_csv(Path(repo) / 'results/synthetic_v2/e2_matched_checkpoint_utility_development/checkpoint_utility_summary.csv')
    df = df.rename(columns={'checkpoint_step':'step','method':'candidate','mean_compatibility_mse':'mse'})
    df['candidate'] = df.candidate.map({'least_relevant50':'L','retrieved_top50':'R','uniform50':'U'})
else:
    df = pd.read_csv(BASE / 'e2_checkpoint_summary_snapshot.tsv', sep=r'\s+')
    df['schedule'] = df.schedule.map({'A':'ABA','D':'ABD'})
    grad = pd.read_csv(BASE / 'e2_gradient_cosine_snapshot.csv').melt(id_vars=keys, var_name='candidate', value_name='gradient_cosine')
    df = df.merge(grad, on=keys+['candidate'], validate='one_to_one')
assert len(df)==72 and df.groupby(keys).size().eq(3).all()
assert not df[['mse','gradient_cosine','utility_mean']].isna().any().any()
records=[]
for k,g in df.groupby(keys,sort=True):
    assert set(g.candidate)=={'L','R','U'}
    assert all(g[c].nunique()==3 for c in ['mse','gradient_cosine','utility_mean'])
    best=g.loc[g.utility_mean.idxmax()]
    m=g.loc[g.mse.idxmin()]
    a=g.loc[g.gradient_cosine.idxmax()]
    pairs=list(itertools.combinations(g.to_dict('records'),2))
    rec=dict(zip(keys,k))
    rec.update(best_candidate=best.candidate,best_utility=best.utility_mean,
               all_candidates_negative=bool(best.utility_mean<0),n_negative_candidates=int((g.utility_mean<0).sum()),
               different_top_choice=bool(m.candidate!=a.candidate))
    for label,chosen,column,direction in [('mse',m,'mse',-1),('gradient',a,'gradient_cosine',1)]:
        rec.update({f'{label}_candidate':chosen.candidate,f'{label}_utility':chosen.utility_mean,
                    f'{label}_top1':bool(chosen.candidate==best.candidate),
                    f'{label}_pairwise':sum((x[column]-y[column])*(x['utility_mean']-y['utility_mean'])*direction>0 for x,y in pairs),
                    f'{label}_negative':bool(chosen.utility_mean<0),
                    f'{label}_negative_despite_positive_alternative':bool(chosen.utility_mean<0<best.utility_mean)})
    records.append(rec)
res=pd.DataFrame(records)
assert len(res)==24
summary=[]
for sched,g in [('ABA',res[res.schedule=='ABA']),('ABD',res[res.schedule=='ABD']),('Overall',res)]:
    for proxy in ['mse','gradient']:
        summary.append(dict(schedule=sched,proxy=proxy,checkpoints=len(g),pairs=3*len(g),
             top1=int(g[f'{proxy}_top1'].sum()),pairwise=int(g[f'{proxy}_pairwise'].sum()),
             negative=int(g[f'{proxy}_negative'].sum()),
             all_candidates_negative=int(g.all_candidates_negative.sum()),
             negative_despite_positive_alternative=int(g[f'{proxy}_negative_despite_positive_alternative'].sum()),
             different_top_choice=int(g.different_top_choice.sum()),negative_candidates=int(g.n_negative_candidates.sum())))
out=pd.DataFrame(summary)
assert out.top1.tolist()==[6,3,2,5,8,8]
assert out.pairwise.tolist()==[21,16,14,19,35,35]
assert out.negative.tolist()==[8,7,8,9,16,16]
assert out.all_candidates_negative.tolist()==[3,3,4,4,7,7]
assert out.negative_despite_positive_alternative.tolist()==[5,4,4,5,9,9]
assert res.different_top_choice.sum()==19 and res.n_negative_candidates.sum()==45
assert ((df.utility_min<0)&(df.utility_max>0)).sum()==35
res.to_csv(BASE/'v4_proxy_checkpoint_detail.csv',index=False)
out.to_csv(BASE/'v4_proxy_summary.csv',index=False)
print(out.to_string(index=False))
