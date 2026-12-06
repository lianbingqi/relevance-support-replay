# Analysis provenance and reproduction (manuscript v3)

**Scope.** This revision reanalyzes *existing* E2 matched-checkpoint outcomes and improves the visualization of the existing Uniform/PER baseline. It does not introduce new training, tune method hyperparameters, use reserved seeds 4-6, or replace any online historical results.

## Canonical input files (GitHub `main`, SHA `ba853cdd36a553b41ccd775057d8fae0a9d0272f`)

- E2 candidate means and MSE: [`results/synthetic_v2/e2_matched_checkpoint_utility_development/checkpoint_utility_summary.csv`](https://github.com/lianbingqi/relevance-support-replay/blob/ba853cdd36a553b41ccd775057d8fae0a9d0272f/results/synthetic_v2/e2_matched_checkpoint_utility_development/checkpoint_utility_summary.csv) (Git blob `c11a145d5f7e350df6222e56a59977ce2122a1f0`)
- E2 216 paired replicate effects: [`results/synthetic_v2/e2_matched_checkpoint_utility_development/matched_utility_vs_current_all_development.csv`](https://github.com/lianbingqi/relevance-support-replay/blob/ba853cdd36a553b41ccd775057d8fae0a9d0272f/results/synthetic_v2/e2_matched_checkpoint_utility_development/matched_utility_vs_current_all_development.csv) (Git blob `424068d0c70512d3955b123471e5c239d3108ff5`)
- Baseline paired AUC: [`results/synthetic_v2/per_nonstationary_postswitch_v2/paired_auc_development.csv`](https://github.com/lianbingqi/relevance-support-replay/blob/ba853cdd36a553b41ccd775057d8fae0a9d0272f/results/synthetic_v2/per_nonstationary_postswitch_v2/paired_auc_development.csv) (Git blob `3d1545addcc81923d855dc3b748aff4d9e17b6be`)

The two included `*_snapshot.tsv` files are precision-limited transfers of the first and third canonical CSV files, provided to make the plots reproducible offline from this package. The snapshots retain sufficient precision to reproduce all reported descriptive counts, signs, and plotted contrasts. **The GitHub CSV files above are authoritative** for full-precision analysis. The 35/72 replicate sign-switch count was independently computed from the full 216-row GitHub replicate file, then verified using `utility_min < 0 < utility_max` in the candidate summary.

To reproduce with the **full-precision canonical GitHub CSVs** (recommended):

```bash
git clone https://github.com/lianbingqi/relevance-support-replay
RSR_REPO="$(pwd)/relevance-support-replay" python analysis/reanalyze_and_plot.py
```

Run the Python command from the root of the `rl_manuscript_revision_v3` package, which contains an `analysis/` directory. Requires `numpy`, `pandas`, `matplotlib`.

If the source repository is not available, run `python analysis/reanalyze_and_plot.py` to use the supplied rounded snapshots. The script checks all expected counts before writing its figures.

## Definitions and audit results

Each E2 checkpoint is one seed (1-3) x schedule (ABA/ABD) x post-switch step (200/500/1000/2000). There are three historical candidates at each checkpoint (`retrieved_top50`, `uniform50`, `least_relevant50`). For each checkpoint, rank the three candidates by ascending pre-intervention compatibility MSE and descending mean local utility (greedy raw-return contrast relative to a **post-switch current-only** 16-update fork). Rank 1 means lowest MSE / highest utility. Every pair of the three candidates yields a concordance check: the lower-MSE candidate must have higher utility. There are exactly three comparisons per checkpoint, hence 72 dependent comparisons.

- Lowest-MSE candidate also has largest mean utility: **8/24 checkpoints** (ABA 6/12, ABD 2/12).
- Candidate pairwise MSE-utility rank agreement: **35/72** (ABA 21/36, ABD 14/36), versus **37/72** discordant pairs.
- Lowest-MSE candidate mean utility is negative relative to current-only: **16/24 checkpoints** (8/12 per schedule).
- Mean utility changes sign across the **three minibatch replicates** for **35/72 candidate-checkpoint cells**. This describes unstable short interventions, not 35 independent environment replicates.
- Baseline visualization shows all six within-seed pairs of Uniform-vs-Recent and PER-vs-Recent AUC(0-2000) for ABA and ABD. It does not pool unmatched legacy RQ2 Learned Relevance outcomes.

**Interpretation limits.** No significance tests or confidence intervals are claimed. Checkpoints along a seed's Recent trajectory and the three historical candidates at a checkpoint are not independent. The E2 intervention tests short local sampling-regime effects, not full online adaptation or intrinsic causal values of transitions. Predictive MSE values and return utilities may have different scales across checkpoints; ranking is therefore assessed *within checkpoint*. The raw scatter uses log x and symmetric-log y axes to display large positive/negative effects without censoring.

## V4 step 6: exploratory proxy comparison

The original E2 candidate summary at the canonical path above also contains `gradient_cosine`, a pre-update diagnostic already computed by the E2 script on one historical and one current minibatch of 64 per candidate/checkpoint. We retrieved the full-precision CSV from GitHub main and computed the new counts directly. `e2_gradient_cosine_snapshot.csv` transfers that column by explicit seed, schedule, checkpoint, and candidate (L = least relevant, R = retrieved, U = uniform); it joins the unchanged v3 snapshot. The derived CSVs `v4_proxy_checkpoint_detail.csv` and `v4_proxy_summary.csv` are generated by:

```bash
python analysis/reanalyze_proxy_comparison_v4.py
# or use the full-precision source directly:
RSR_REPO=/absolute/path/to/relevance-support-replay python analysis/reanalyze_proxy_comparison_v4.py
```

This script checks unique keys, completeness, no ties, and all reported counts. The full-precision source and local snapshot analyses agree on the counts. Higher gradient cosine is compared with higher mean utility, whereas lower MSE is compared with higher mean utility. No threshold is learned. All 24 checkpoints and all 72 within-checkpoint candidate pairs are included. The two proxies have identical overall top-1 (8/24), pairwise (35/72), and negative-selection counts (16/24), but differ in their top choices at 19/24 checkpoints. For each proxy, seven negative selections occur where all three candidate means are negative, and nine where a positive alternative exists. Across 72 candidates there are 45 negative means, implying an expected 15/24 negative selections under uniform random choice among the three at each checkpoint. This is an expectation, not a statistical test. The 35/72 replicate sign-switch count remains unchanged.

These new rankings and sign decompositions are retrospective descriptive analyses of the existing E2 development data. Gradient cosine is motivated by the transfer/interference literature, not an implementation of MER. The data do not support a claim of equivalence between the proxies, superiority over a recent SoTA method, or a prospective combined selector. Original empirical figures remain unchanged.

## Integrated revision: supplementary architectural controls

`architecture_control_snapshot.csv` transcribes the three seed-level ABA contrasts from `results/synthetic_v2/e1_history_conditioning_development/architecture_interactions_seeds123.csv` (method `relevance`, schedule `ABA`), the state-only B endpoint from `results/synthetic_v2/e1b_policy_behavior_audit/policy_evaluation_summaries.csv` (`state_only`, `post_B`, evaluation context `B`), and full/zero-latent endpoints from `results/synthetic_v2/e1d_onpolicy_q_representation_ablation/latent_ablation_B_endpoint.csv`. These are existing results, not a new experiment or evidence of cross-run exact equivalence.
