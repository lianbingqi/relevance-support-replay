"""Regenerate the four V5.5 report tables from archived result CSVs.

No training or new evaluation. Verify display rounding against V5.5.
"""
from pathlib import Path
import argparse
import itertools
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def generate_tables(repo, output):
    root = Path(repo) / 'results/synthetic_v2'
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    def read(path):
        return pd.read_csv(root / path)

    # Table 1: aggregate the five archived greedy evaluations per context.
    stationary = read('stationary/stationary_summary.csv').set_index('context')
    evaluations = read('stationary/evaluation_by_seed.csv')
    random = read('stationary/random_baselines.csv').set_index('context')
    require(set(evaluations.context) == {'A', 'B', 'D'}, 'Stationary contexts')
    require(not evaluations.duplicated(['context', 'seed']).any(), 'Duplicate stationary key')
    require(all(set(g.seed) == set(range(1, 6)) for _, g in evaluations.groupby('context')), 'Stationary seeds')
    means = evaluations.groupby('context').eval_return_mean.mean().reindex(['A','B','D'])
    t1 = pd.DataFrame({'context': means.index,
        'rotation_deg': stationary.loc[means.index, 'rotation_deg'].to_numpy(),
        'trained_return': means.to_numpy(),
        'random_return': random.loc[means.index,'random_return_mean'].to_numpy()})
    np.testing.assert_allclose(t1.trained_return, stationary.loc[means.index,'eval_return_mean'])
    require([(int(r.rotation_deg), f'{r.trained_return:.1f}', f'{r.random_return:.0f}') for r in t1.itertuples()] == [(0,'-25.3','-10541'),(90,'-28.1','-10169'),(180,'-49.9','-9983')], 'Table 1 mismatch')

    # Table 2: the original matched Learned Relevance lineage, not PER controls.
    rec = read('learned_replay_recurrence_3seed/metrics_all_3seeds.csv')
    t2 = rec.pivot(index='seed', columns='method', values='AUC_0_2000').reindex(columns=['recent','learned','oracle'])
    require(list(t2.index) == [1,2,3] and t2.notna().all().all(), 'Recurrence keys')
    t2['learned_minus_recent'] = t2.learned - t2.recent
    t2.loc['Mean'] = t2.mean()
    require([[f'{v:.3f}' for v in row] for row in t2.to_numpy()] == [['-0.259','0.916','0.908','1.175'],['0.616','0.928','0.968','0.311'],['0.737','0.876','0.925','0.139'],['0.365','0.907','0.934','0.542']], 'Table 2 mismatch')
    t2 = t2.reset_index()

    # Table 3: preserve the held-out gate comparison and its own controls.
    gate = read('support_aware_heldout_confirmation/heldout_metrics_seeds23.csv')
    t3 = gate.pivot(index=['seed','schedule'], columns='method', values='AUC_0_2000').reindex(columns=['recent','relevance','support_aware','ood_gate'])
    require(list(t3.index) == [(2,'ABA'),(2,'ABD'),(3,'ABA'),(3,'ABD')] and t3.notna().all().all(), 'Gate keys')
    require([[f'{v:.3f}' for v in row] for row in t3.to_numpy()] == [['0.616','0.928','0.877','0.911'],['0.374','-0.204','0.066','-0.220'],['0.737','0.876','0.867','0.889'],['0.368','0.614','0.720','0.709']], 'Table 3 mismatch')
    t3 = t3.rename(columns={'relevance':'learned','support_aware':'support','ood_gate':'self'}).reset_index()

    # Table 4: independently rank the three candidates within each checkpoint.
    e2 = read('e2_matched_checkpoint_utility_development/checkpoint_utility_summary.csv')
    keys = ['seed','schedule','checkpoint_step']
    candidates = {'retrieved_top50','uniform50','least_relevant50'}
    groups = list(e2.groupby(keys, sort=True))
    require(len(e2) == 72 and len(groups) == 24, 'E2 checkpoint/candidate counts')
    require(set(k for k,_ in groups) == set(itertools.product([1,2,3],['ABA','ABD'],[200,500,1000,2000])), 'E2 checkpoint keys')
    rows = []
    for key, g in groups:
        require(len(g) == 3 and set(g.method) == candidates, 'E2 candidate keys')
        require(all(g[c].nunique() == 3 for c in ['utility_mean','mean_compatibility_mse','gradient_cosine']), 'Tied or missing E2 values')
        for name, col, sign in [('mse','mean_compatibility_mse',-1),('gradient','gradient_cosine',1)]:
            scores = sign * g[col].to_numpy()
            utility = g.utility_mean.to_numpy()
            selected = utility[np.argmax(scores)]
            rows.append({'schedule': key[1], 'proxy': name, 'checkpoints': 1, 'pairs': 3,
                         'top1': int(selected == utility.max()),
                         'pairwise': sum(int((scores[i]-scores[j])*(utility[i]-utility[j]) > 0) for i,j in itertools.combinations(range(3),2)),
                         'negative': int(selected < 0)})
    data = pd.DataFrame(rows)
    counts = ['checkpoints','pairs','top1','pairwise','negative']
    t4rows = []
    for proxy in ['mse','gradient']:
        for schedule in ['ABA','ABD','Overall']:
            sub = data[data.proxy == proxy]
            if schedule != 'Overall':
                sub = sub[sub.schedule == schedule]
            t4rows.append({'proxy':proxy, 'schedule':schedule, **sub[counts].sum().to_dict()})
    t4 = pd.DataFrame(t4rows)
    require(t4[counts].values.tolist() == [[12,36,6,21,8],[12,36,2,14,8],[24,72,8,35,16],[12,36,3,16,7],[12,36,5,19,9],[24,72,8,35,16]], 'Table 4 mismatch')

    tables = {'table1_stationary.csv':t1,'table2_recurrence.csv':t2,
              'table3_support_gate.csv':t3,'table4_proxy_rankings.csv':t4}
    for name, table in tables.items():
        # Write full precision; the manuscript rounds Tables 1–3 for display.
        table.to_csv(output / name, index=False, mode='x')
        print(f'PASS {name}\n{table.to_string(index=False)}\n')
    return list(tables)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=ROOT)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    generate_tables(args.repo.resolve(), args.output_dir.resolve())
