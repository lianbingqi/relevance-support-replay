"""Post-hoc deadband and replicate-sign checks from frozen summary snapshots.
No training, threshold selection or inference on independent RL seeds.
"""
from pathlib import Path
import pandas as pd

base = Path(__file__).resolve().parent
keys = ['seed', 'schedule', 'step']
d = pd.read_csv(base / 'e2_checkpoint_summary_snapshot.tsv', sep=r'\s+')
d['schedule'] = d.schedule.map({'A': 'ABA', 'D': 'ABD'})
g = pd.read_csv(base / 'e2_gradient_cosine_snapshot.csv').melt(
    id_vars=keys, var_name='candidate', value_name='gradient_cosine')
d = d.merge(g, on=keys+['candidate'], validate='one_to_one')
assert len(d) == 72 and d.groupby(keys).size().eq(3).all()
assert int(d.utility_mean.abs().le(5).sum()) == 5
best = d.groupby(keys).utility_mean.max()
rows = []
for proxy, ascending in [('mse', True), ('gradient_cosine', False)]:
    chosen = d.sort_values(proxy, ascending=ascending).groupby(keys).first()
    rows.append({'proxy': proxy, 'negative_below_zero': int(chosen.utility_mean.lt(0).sum()),
                 'negative_below_minus5': int(chosen.utility_mean.lt(-5).sum()),
                 'all_below_minus5': int(best.lt(-5).sum()),
                 'below_minus5_despite_alternative_above_plus5': int((chosen.utility_mean.lt(-5) & best.gt(5)).sum())})
out = pd.DataFrame(rows)
assert out.iloc[:, 1:].values.tolist() == [[16, 14, 6, 8], [16, 15, 6, 9]]
# Min/max prove all three replicates share the specified sign.
cases = [(1, 'ABA', 500, 'R', -1), (1, 'ABA', 500, 'U', 1),
         (3, 'ABD', 500, 'L', -1), (3, 'ABD', 500, 'R', 1)]
for seed, schedule, step, candidate, sign in cases:
    row = d[(d.seed == seed) & (d.schedule == schedule) & (d.step == step) & (d.candidate == candidate)].iloc[0]
    assert (row.utility_min > 0 if sign > 0 else row.utility_max < 0)
out.to_csv(base / 'v5_minor_sensitivity_summary.csv', index=False)
print(out.to_string(index=False))
print('All four candidate-level replicate-sign checks passed.')
