# Reproducing the course report results (V5.5)

This repository provides the RL implementations, experiment configurations, archived result CSVs, and the analysis and figure-generation code for the course report. The report itself is submitted separately. Reproduction below distinguishes software verification, archived-result analysis, and full training.

## 1. Software verification

From a clean checkout, in an isolated Python environment:

```sh
git -c core.autocrlf=false clone https://github.com/lianbingqi/relevance-support-replay.git
cd relevance-support-replay
python -m pip install -r requirements.txt
python -m pytest -q
```

The suite includes an end-to-end CPU smoke test that collects transitions and performs a few DDQN updates. It is not a performance or full-training reproduction test. The requirements list is not a lock file. Original run-specific environment manifests remain in the archived results.

## 2. Reproduce report tables, figures, and statistical checks

From the repository root:

```sh
python analysis/reproduce_all.py
```

Or choose a new output directory outside the checkout:

```sh
python analysis/reproduce_all.py --output-dir ../rsr-reproduced
```

No GPU, training, external dataset, or LaTeX installation is needed for this stage. The runner checks eight archived input Git blob identifiers, verifies the 216 paired utility contrasts against their 72 candidate summaries, checks the full-precision deadband counts, executes the five existing analysis/figure scripts in an isolated temporary copy, and regenerates all four report tables. A failed check stops execution. The explicit output path must not already exist. The default is a timestamped sibling directory. Archived data and committed figures are not overwritten.

Outputs:

- `tables/`: four CSV tables (stationary checks, recurrence AUC, held-out support gate, and proxy ranking counts). Tables 1–3 retain full precision; the script checks the values at the manuscript's displayed precision.
- `figures/`: four regenerated PDF figures (scenario, research architecture, paired AUC, E2 relationship).
- `analysis/`: generated ranking tables, sensitivity summaries, audit JSON and PNG figures.
- `reproduction_summary.json`: checked input hashes, source commit, runtime versions, quantitative checks and generated-file hashes.

The canonical full-precision repository CSVs are used by the proxy ranking and empirical plotting scripts. The legacy deadband script uses the frozen snapshots, with independent verification of the counts against the full-precision candidate summaries by the runner. See [analysis provenance](analysis/README.md) for archived source identifiers and diagnostic definitions. PDF byte identity across Matplotlib versions is not required or asserted. The two schematics visualize the design rather than new results.

Expected E2 counts: 24 checkpoints, 72 candidates, 216 paired contrasts. Each proxy yields top-1 = 8/24, pairwise agreement = 35/72, negative selections = 16/24, all-three-negative = 7/24, and negative despite a positive alternative = 9/24. The top choices differ in 19/24 checkpoints, and 35/72 candidate cells have mixed replicate signs. At the descriptive ±5 raw-return deadband, negative selections below -5 are 14/24 (MSE) and 15/24 (gradient); missed alternatives above +5 are 8/24 and 9/24. These are descriptive, dependent development observations, not independent trials or a prospective selector evaluation.

## 3. Full RL training reproduction (not rerun by the report analysis pipeline)

Use the original runner scripts, resolved configurations, experiment logs, runtime manifests, and archived code commits. Run in a separate clone or worktree: some runners write or replace result directories. The following is an entry-point map, not a verified one-command training sequence. Consult each runner's arguments, prior experiment dependencies and matching archived commit before launching training.

| Report component | Original entry point under `scripts/` |
|---|---|
| Stationary and cross-context controls | `train_stationary_v2.py`, `check_context_transfer_v2.py` |
| Behavior-diverse encoder and frozen retrieval | `run_behavior_diverse_retrieval_pilot_v2.py`, `run_frozen_trajectory_control_v2.py` |
| Oracle and learned recurrence | `run_oracle_recovery_isolation_v2.py`, `run_oracle_recovery_3seed_v2.py`, `run_learned_replay_recurrence_pilot_v2.py`, `run_learned_replay_recurrence_3seed_v2.py` |
| Conventional replay | `run_uniform_nonstationary_postswitch_v2.py`, `run_per_nonstationary_postswitch_v2.py` |
| Novelty and gate diagnostics | `run_novelty_support_pilot_v2.py`, `run_support_compatibility_development_v2.py`, `run_support_aware_heldout_confirmation_v2.py`, `run_temporal_support_development_v2.py` |
| Local utility | `run_e2_matched_checkpoint_utility_development_v2.py` |
| Architectural diagnostic | `run_e1_history_conditioning_development_v2.py`, `run_e1b_policy_behavior_audit_v2.py`, `run_e1d_onpolicy_q_representation_ablation_v2.py` |

The frozen trajectory binary must be generated before the corresponding comparison (`python scripts/run_frozen_trajectory_control_v2.py --mode freeze`, then the comparison mode; consult the runner for prerequisites). Original experiments used CPU execution and include within-runtime checks. Cross-runtime numerical drift is documented in the archived results and report. Full end-to-end training has not been independently rerun as part of the report analysis pipeline. Identical numerical trajectories on a different machine are not guaranteed. Do not overwrite original archived outputs or use reserved post-switch confirmation seeds merely to reproduce the report.
