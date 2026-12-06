# Reproduction guide for the V5.5 course report

This package contains the ACM-style LaTeX source, frozen bibliography, four figures, and archived analysis snapshots. Internal experiment identifiers are retained here and in source paths for traceability. They are not part of the manuscript narrative.

## 1. Verify the archived analyses and build the report

Run from the extracted package root. A Python environment with NumPy, pandas and Matplotlib is required; the commands were tested with Python 3.13.5, NumPy 2.3.5, pandas 2.2.3 and Matplotlib 3.10.8. Use a TeX Live installation with the ACM class dependencies, pdfLaTeX, and the supplied frozen `paper/main.bbl`.

```sh
python analysis/reanalyze_proxy_comparison_v4.py
python analysis/reanalyze_minor_revision.py
python analysis/reanalyze_and_plot.py
python paper/make_figures.py
python paper/make_architecture.py
cd paper
for pass in 1 2 3 4; do
  pdflatex -interaction=nonstopmode -halt-on-error main.tex || exit 1
done
```

`reanalyze_proxy_comparison_v4.py` checks all 24 checkpoints, 72 candidates, and the ranking, negative-selection and replicate-sign counts. `reanalyze_and_plot.py` regenerates the empirical figures from the archived rounded snapshots and asserts the reported rank/sign counts. It also writes derived CSVs and `audit_summary.json`. Figure-generation commands can overwrite generated figures, so use a fresh extracted copy if you want to preserve the distributed PDFs exactly. The scenario and architecture diagrams are schematics, not additional experimental results. The included frozen bibliography is sufficient without BibTeX. Four passes were tested for V5.1; repeat pdfLaTeX if rerun warnings remain or pagination changes. With a complete TeX installation, `latexmk -pdf -bibtex- -interaction=nonstopmode -halt-on-error main.tex` is an alternative using the frozen bibliography, verified for V5.3. See `paper/README.md` for bibliography regeneration.

Expected aggregate checks for each of the predictive-MSE and gradient-cosine rankings: top-1 = 8/24; pairwise agreement = 35/72; negative selections = 16/24; all-three-negative = 7/24; negative despite a positive alternative = 9/24. The proxies differ in top choice at 19/24 checkpoints. The three minibatch replicates have mixed signs in 35/72 candidate cells. See `analysis/README.md` for source blob identifiers and full-precision alternatives.

`reanalyze_minor_revision.py` verifies the post-hoc $\pm5$ raw-return-unit deadband counts and the two examples' replicate sign consistency using the archived mean/min/max and gradient snapshots. Expected negative selections below -5: 14/24 (MSE), 15/24 (gradient); missed alternatives above +5: 8/24 and 9/24, respectively. The deadband is descriptive, not a validated practical significance threshold.

## 2. Verify against full-precision source results (optional)

The public source repository is https://github.com/lianbingqi/relevance-support-replay. The analysis provenance document records the archival commit and blob identifiers for the principal CSVs. The following commands use a separate checkout, not the manuscript directory:

```sh
git clone https://github.com/lianbingqi/relevance-support-replay
RSR_REPO="$(pwd)/relevance-support-replay" python analysis/reanalyze_proxy_comparison_v4.py
RSR_REPO="$(pwd)/relevance-support-replay" python analysis/reanalyze_and_plot.py
```

For archival comparison, use the recorded commit and blob identifiers in `analysis/README.md`, rather than assuming that a future repository HEAD is identical. These optional clone commands were not executed in the manuscript build environment. The distributed snapshot analyses were executed and passed their assertions.

## 3. Full RL-training reproduction (not rerun in this revision)

The original code and configurations are in the source repository, rather than duplicated in this LaTeX package. Use its `requirements.txt`, experiment-specific resolved configurations, manifests and archived source commits. Use a separate worktree or fresh clone: some runners write result folders or refuse to overwrite existing outputs. The following is a source-entry-point map, not a tested end-to-end command sequence. Check the runner arguments and dependency order against the matching archived commit before training.

| Report component | Original entry point under `scripts/` |
|---|---|
| Stationary and cross-context controls | `train_stationary_v2.py`, `check_context_transfer_v2.py` |
| Behavior-diverse encoder and frozen retrieval | `run_behavior_diverse_retrieval_pilot_v2.py`, `run_frozen_trajectory_control_v2.py` |
| Oracle and learned recurrence | `run_oracle_recovery_isolation_v2.py`, `run_oracle_recovery_3seed_v2.py`, `run_learned_replay_recurrence_pilot_v2.py`, `run_learned_replay_recurrence_3seed_v2.py` |
| Conventional replay | `run_uniform_nonstationary_postswitch_v2.py`, `run_per_nonstationary_postswitch_v2.py` |
| Novelty and gate diagnostics | `run_novelty_support_pilot_v2.py`, `run_support_compatibility_development_v2.py`, `run_support_aware_heldout_confirmation_v2.py`, `run_temporal_support_development_v2.py` |
| Local utility | `run_e2_matched_checkpoint_utility_development_v2.py` |
| Architectural diagnostic | `run_e1_history_conditioning_development_v2.py`, `run_e1b_policy_behavior_audit_v2.py`, `run_e1d_onpolicy_q_representation_ablation_v2.py` |

The original repository README documents the frozen binary regeneration command (`scripts/run_frozen_trajectory_control_v2.py --mode freeze`). The recorded experiments use CPU execution and contain within-runtime checks. Cross-runtime numerical drift is documented in the manuscript. Full training and regression tests were not independently rerun in this revision; identical results on a different machine are not guaranteed. Do not delete original archived output to force a rerun. Reserved post-switch confirmation seeds were not used by this revision.

## 4. Remaining submission checks

Confirm each author’s actual contributions (including video/renderer), note that the V5.5 PDF has ten pages including references (body ends on page 9), and test the full training sequence in the original environment if the rubric requires independent one-command training reproduction. The manuscript deliberately does not claim these tasks are complete.

V5.4 updates academic prose only. The frozen bibliography was used to rebuild the manuscript with `latexmk -pdf -bibtex- -interaction=nonstopmode -halt-on-error main.tex`. Full training was not rerun. See `V5_4_LANGUAGE_AUDIT.md` and `V5_4_TEXT_DIFF.patch` for the revision history.

## V5.5 scientific coherence update

The source-grounded descriptions of the no-history predictor and stationary checks are documented in `V5_5_SCIENTIFIC_COHERENCE.md`. Auxiliary intervention TD-loss values are recorded in `results/synthetic_v2/e2_matched_checkpoint_utility_development/fork_outcomes_all_development.csv` in the project repository (`td_heldout_before`, `td_heldout_after`, `td_heldout_change`). They are archived diagnostics, not additional utility-ranking results. The architecture controls are a separate matched comparison, as documented in `analysis/README.md`. No new training or changes to the empirical figures, snapshots, scripts, or bibliography were made.
