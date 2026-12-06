"""Verify archived V5.5 inputs and reproduce four tables and four figures.

Uses canonical CSVs where supported, and the documented snapshot-based
sensitivity script. Runs legacy analysis scripts in a temporary copy so the
committed results and figures are never overwritten. Does not retrain RL.
"""
from pathlib import Path
import argparse
import datetime as dt
import hashlib
import itertools
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'results/synthetic_v2/'
E2 = 'e2_matched_checkpoint_utility_development/'
INPUTS = {
    'stationary/stationary_summary.csv':'49f4beec5b8bf9e1968c597f460276ae93a73449',
    'stationary/evaluation_by_seed.csv':'cbefe42a237f0c6b4f276fe32bfb48d391f1ec1b',
    'stationary/random_baselines.csv':'c6ba7c52eaaad833100b890dc6fd8d3357accdd4',
    'learned_replay_recurrence_3seed/metrics_all_3seeds.csv':'0c528e359a9845a83d2f7c92ba4e37ce43eadc22',
    'support_aware_heldout_confirmation/heldout_metrics_seeds23.csv':'3ff9dacc10a70f7561f842a8b7ca753f877f979a',
    'per_nonstationary_postswitch_v2/paired_auc_development.csv':'3d1545addcc81923d855dc3b748aff4d9e17b6be',
    E2+'checkpoint_utility_summary.csv':'c11a145d5f7e350df6222e56a59977ce2122a1f0',
    E2+'matched_utility_vs_current_all_development.csv':'424068d0c70512d3955b123471e5c239d3108ff5',
}
SCRIPTS = ['analysis/reanalyze_proxy_comparison_v4.py',
           'analysis/reanalyze_minor_revision.py', 'analysis/reanalyze_and_plot.py',
           'paper/make_figures.py', 'paper/make_architecture.py']
SNAPSHOTS = ['e2_checkpoint_summary_snapshot.tsv','e2_gradient_cosine_snapshot.csv']
DERIVED = ['derived_candidate_rank_table.csv','derived_checkpoint_top1_table.csv',
           'v4_proxy_checkpoint_detail.csv','v4_proxy_summary.csv','v5_minor_sensitivity_summary.csv',
           'audit_summary.json','paired_auc_seedwise.png','e2_relationship.png']
FIGURES = ['scenario.pdf','research_architecture.pdf','paired_auc_seedwise.pdf','e2_relationship.pdf']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def blob(path):
    b = path.read_bytes()
    return hashlib.sha1(f'blob {len(b)}\0'.encode() + b).hexdigest()


def check_sources(repo):
    found = {}
    for relative, expected in INPUTS.items():
        path = PREFIX + relative
        actual = blob(repo / path)
        require(actual == expected, f'Archived input mismatch: {path}: {actual} != {expected}')
        found[path] = actual
    print(f'PASS {len(found)} archived input Git blob hashes')
    return found


def verify_replicates(repo):
    root = repo / PREFIX
    summary = pd.read_csv(root / E2 / 'checkpoint_utility_summary.csv')
    rep = pd.read_csv(root / E2 / 'matched_utility_vs_current_all_development.csv')
    keys = ['seed','schedule','checkpoint_step','method']
    require(len(rep)==216 and not rep.duplicated(keys+['replicate']).any(), 'Paired contrast keys/count')
    require(len(summary)==72 and not summary.duplicated(keys).any(), 'Candidate summary keys/count')
    require(all(set(g.replicate)=={0,1,2} for _,g in rep.groupby(keys)), 'Replicate indices')
    require(rep.updates.eq(16).all() and rep.batch_size.eq(64).all(), 'Intervention budget')
    np.testing.assert_allclose(rep.utility_vs_current_raw, rep.after_raw_return_historical - rep.after_raw_return_current, rtol=1e-10, atol=1e-8)
    agg = rep.groupby(keys).utility_vs_current_raw.agg(['mean','min','max','size']).reset_index()
    merged = summary.merge(agg,on=keys,validate='one_to_one')
    require(len(merged)==72 and merged['size'].eq(3).all() and merged.n_replicates.eq(3).all(), 'Replicate group sizes')
    for a,b in [('utility_mean','mean'),('utility_min','min'),('utility_max','max')]:
        np.testing.assert_allclose(merged[a],merged[b],rtol=1e-10,atol=1e-8)
    mixed = int(((merged['min']<0)&(merged['max']>0)).sum())
    require(mixed==35, 'Mixed replicate sign count')
    checkpoint = keys[:-1]
    best = summary.groupby(checkpoint).utility_mean.max()
    counts = {}
    for name,col,ascending in [('mse','mean_compatibility_mse',True),('gradient','gradient_cosine',False)]:
        chosen = summary.sort_values(col,ascending=ascending).groupby(checkpoint).first().utility_mean
        counts[name] = [int(chosen.lt(0).sum()),int(chosen.lt(-5).sum()),int(best.lt(-5).sum()),int((chosen.lt(-5)&best.gt(5)).sum())]
    require(counts=={'mse':[16,14,6,8],'gradient':[16,15,6,9]}, 'Full-precision deadband mismatch')
    print('PASS 216 paired contrasts, 72 candidate summaries, 35 mixed-sign cells and full-precision deadband')
    return {'paired_contrasts':216,'candidate_cells':72,'checkpoints':24,'mixed_replicate_signs':mixed,'deadband_counts':counts}


def run(repo, output):
    repo, output = repo.resolve(), output.resolve()
    require(not output.is_relative_to(repo), 'Use an output directory outside the repository to protect archived files.')
    require(not output.exists(), f'Output directory already exists: {output}')
    hashes = check_sources(repo)
    evidence = verify_replicates(repo)
    with tempfile.TemporaryDirectory(prefix='rsr_reproduction_') as tmp:
        stage = Path(tmp) / 'work'
        for rel in SCRIPTS + ['analysis/generate_tables.py'] + ['analysis/'+x for x in SNAPSHOTS]:
            dest = stage / rel
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(repo / rel,dest)
        (stage / 'paper/figures').mkdir(parents=True)
        env = dict(os.environ, RSR_REPO=str(repo), MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1')
        env.pop('PYTHONOPTIMIZE',None)
        for rel in SCRIPTS:
            print(f'\nRUN {rel}',flush=True)
            subprocess.run([sys.executable,str(stage / rel)],cwd=stage,env=env,check=True)
        tables = stage / 'tables'
        subprocess.run([sys.executable,str(stage/'analysis/generate_tables.py'),'--repo',str(repo),'--output-dir',str(tables)],cwd=stage,env=env,check=True)
        proxy = pd.read_csv(stage/'analysis/v4_proxy_summary.csv')
        t4 = pd.read_csv(tables/'table4_proxy_rankings.csv')
        columns = ['proxy','schedule','checkpoints','pairs','top1','pairwise','negative']
        pd.testing.assert_frame_equal(proxy[columns].sort_values(['proxy','schedule']).reset_index(drop=True),t4[columns].sort_values(['proxy','schedule']).reset_index(drop=True))
        audit = json.loads((stage/'analysis/audit_summary.json').read_text())
        require(all(audit[k]==v for k,v in {'checkpoints':24,'candidate_sets':72,'min_mse_is_best_utility':8,'min_mse_has_negative_utility':16,'pairwise_rank_agree':35,'utility_sign_switches_across_three_replicates':35}.items()),'Empirical analysis audit mismatch')
        require(all((stage/'paper/figures'/f).read_bytes().startswith(b'%PDF-') for f in FIGURES),'Missing/invalid figure PDF')
        result = Path(tmp)/'result'
        for folder in ['tables','figures','analysis']:
            (result/folder).mkdir(parents=True)
        for f in sorted(tables.glob('table*.csv')):
            shutil.copy2(f,result/'tables'/f.name)
        require(len(list((result/'tables').glob('*.csv')))==4,'Expected four tables')
        for f in FIGURES:
            shutil.copy2(stage/'paper/figures'/f,result/'figures'/f)
        for f in DERIVED:
            shutil.copy2(stage/'analysis'/f,result/'analysis'/f)
        git = subprocess.run(['git','rev-parse','HEAD'],cwd=repo,capture_output=True,text=True)
        report = {'status':'PASS','scope':'Archived-result analysis only; no RL training or bitwise PDF equivalence claim',
                  'source_commit':git.stdout.strip() if git.returncode==0 else None,
                  'input_git_blobs':hashes,'evidence':evidence,'environment':{'python':platform.python_version(),**{p:version(p) for p in ['numpy','pandas','matplotlib']}},
                  'outputs_sha256':{str(p.relative_to(result)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(result.rglob('*')) if p.is_file()}}
        (result/'reproduction_summary.json').write_text(json.dumps(report,indent=2)+'\n')
        output.parent.mkdir(parents=True,exist_ok=True)
        shutil.copytree(result,output)
    print(f'\nPASS: four tables, four figures, and archived-result diagnostics\nOutput: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=None)
    args = parser.parse_args()
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run(ROOT, args.output_dir or ROOT.parent / f'{ROOT.name}-reproduced-{stamp}')
