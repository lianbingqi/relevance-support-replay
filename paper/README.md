# V5.5 scientific content and coherence revision

Build `main.tex` with `latexmk -pdf -bibtex- -interaction=nonstopmode -halt-on-error main.tex` using the frozen bibliography. See `../REPRODUCE.md` for current commands, archived analysis, and remaining submission checks. The current manuscript has 9 body pages and 10 pages including references. See `../V5_5_SCIENTIFIC_COHERENCE.md` and `../V5_5_TEXT_DIFF.patch` for the source-grounded revision. Historical notes follow.

# V5.2 related-work revision

Section 2 is rewritten for literature synthesis. All other manuscript sections and empirical artifacts remain unchanged. The current PDF has nine pages including references. See `../V5_REVISION_NOTES.md`.

# ACM-style empirical RL manuscript — V5.1 course submission (minor revision)

Build `main.tex`. The PDF is nine pages including references, with body extending into page 9. Use the current build instructions in `../REPRODUCE.md` rather than the historical instructions below. All three archived analysis scripts passed. Author contributions and full training reproduction remain outstanding. See `../V5_REVISION_NOTES.md` for the page-limit revision and `../REPRODUCE.md` for analysis and build commands. The following section preserves the previous revision history.

# ACM-style empirical RL manuscript — V4 integrated revision

This course report integrates the terminology-cleaned manuscript, corrects metric scales, intervention-level holdout semantics, candidate-set versus transition-pool notation, and missing density, regret, and gradient definitions. It unifies reader-facing method names, removes experiment-log phrasing, updates the Introduction, Abstract and Conclusion, adds a vector architecture overview and archived state-only architectural controls, and separates Implementation and Reproducibility from Author Contributions. All prior empirical figures, numerical results, source snapshots, bibliography and research-question identities are retained. The source has been shortened by about 12% by whitespace word count despite the added definitions. The compiled report is 12 pages including references. The two archived analysis scripts passed their assertions. Full training reproduction and author-contribution confirmation remain outstanding. See `../REPRODUCE.md` for tested manuscript/analysis commands and the original runner map.

## Previous revision notes

This is a **course research paper draft**, not an ACM publication submission. The ACM `sigconf,nonacm` class and bibliography in this package derive from the user's selected ACM template and the earlier revised manuscript. The bibliography is updated in step 2.

## Changes in v4 (step 8)

Revised the scientific conclusion in Section 8 to answer Q1--Q3, report the matched recurrence improvement and failed support confirmation, and summarize E2's descriptive predictive-MSE and exploratory gradient-alignment comparisons and reuse/selection distinction. Retained the benchmark-specific scope and the distinction between measured local relative utility and universal algorithmic superiority. The implementation/artifact and team-contribution paragraphs are unchanged pending the final artifact review. No new experiments, citations, data analyses, figures, tables, or numerical outcomes were added. All other sections and original results are unchanged.

## Changes in v4 (step 7)

Revised Discussion and Limitations only. Interprets the positive recurrence and negative novelty baseline comparisons, distinguishes offline-to-online gate validity from matched-checkpoint utility, and relates the post-hoc gradient comparison to loss-level transfer without claiming an evaluation of MER. Discusses the seven all-tested-candidates-negative and nine negative-selection-despite-positive-alternative cases per proxy. Adds a conceptual retrospective reference that includes current-only updating (zero relative utility); this is not a new evaluated algorithm or prospective oracle. Clarifies checkpoint dependence, finite-replicate noise, fixed historical fraction and update budget, destination-context confounding, and limits of external validation. No new experiments, data analyses, citations, figures, tables, or original numerical outcomes. All other sections remain byte-identical. PDF compiled with the frozen bibliography; the thirteen-page layout was rendered and reviewed, with one minor vertical-box warning and no unresolved citations/references.

## Changes in v4 (step 6)

Revised Results only. Verified the 05b/05c frozen-trajectory comparison, same-run RQ2 recurrence recovery and AUC, paired Uniform/PER adaptation outcomes and behavioral endpoints, seed-1 novelty pilot, support and OOD gate results, temporal support regrets, and E1 zero-latent ablation against their saved result files. The new Performance Summary reports each capability relative to its own comparator; it is not a unified method ranking. Refined the sampled-current-share interpretation to avoid a causal claim.

Added an explicitly post-hoc E2 comparison of pre-update predictive MSE (lower is better) and gradient cosine (higher is better) against observed mean local return utility, using the 72 existing candidate means. Both have 8/24 top-1 matches, 35/72 pairwise agreements, and 16/24 negative selections, but select different candidates in 19/24 checkpoint cells. All three tested mixtures are negative at seven checkpoints. For each proxy nine further negative selections occur despite an available positive-utility alternative. These are descriptive results on dependent development observations, not an implementation or performance evaluation of MER. No new RL training, confirmation seeds, thresholds, statistical significance claims, or original outcome modifications. The full-precision GitHub source was independently summarized and cross-checked against the packaged snapshot analysis; see `../analysis/README.md` and `../analysis/reanalyze_proxy_comparison_v4.py`. Run the latter from the package root with Python and pandas to reproduce all new counts.

Verification paths under `results/synthetic_v2/`: `behavior_diverse_retrieval_pilot/offline_summary.csv`, `frozen_trajectory_encoder_comparison/frozen_comparison.csv`, `learned_replay_recurrence_3seed/paired_advantages_all_3seeds.csv`, `per_nonstationary_postswitch_v2/{paired_auc_development,metrics_all_development,sampling_all_development,descriptive_summary}.csv`, `novelty_support_pilot/{adaptation_metrics,support_probe_summary}.csv`, `support_compatibility_development/candidate_summary.csv`, `support_aware_heldout_confirmation/{paired_contrasts_seeds23,gate_diagnostics_seeds23}.csv`, `temporal_support_development/regret_to_best_parent_seeds123.csv`, `e1d_onpolicy_q_representation_ablation/latent_ablation_B_endpoint.csv`, and `e2_matched_checkpoint_utility_development/checkpoint_utility_summary.csv`.

## Changes in v4 (step 5)

Revised only Experimental Protocol. Corrected random versus learned-policy episode splits, documented realized 05c window counts (8,375 train and 2,466 test), and distinguished the diagnostic label-balanced frozen bank from the label-free online bank. Quantified the 300,000 training interactions in the three-seed Uniform/PER experiment and the 288 E2 offline forks, 216 contrasts and 4,608 optimizer updates. E2's actual trajectory controls record 2,000 post-switch steps per schedule, not the 5,000-step plan in its protocol document. Clarified that seeds 4--6 are reserved for post-switch confirmation (stationary checks use seeds 1--5). Documented support-gate decision criteria, prior exposure of ABA controls, and the limited scope of within-runtime reproducibility. These are verified design counts and existing evidence, not additional experiments. All other manuscript sections, data, figures and references remain unchanged.

Verification sources (paths under `results/synthetic_v2/`): `behavior_diverse_retrieval_pilot/encoder_train_source_counts.csv`, `behavior_diverse_retrieval_pilot/offline_diagnostics_by_behavior.csv`, `learned_replay_recurrence_3seed/historical_bank_all_3seeds.csv`, `frozen_retrieval_trajectory/trajectory_manifest.json`, `frozen_trajectory_encoder_comparison/frozen_comparison_metadata.json`, `support_compatibility_development/data_summary.csv`, `e2_matched_checkpoint_utility_development/trajectory_controls_all_development.csv`, `e2_matched_checkpoint_utility_development/e2_metadata.json`, `e2_matched_checkpoint_utility_development/reproduction_checks_all_development.csv`, `per_nonstationary_postswitch_v2/fork_checks_all_development.csv`, `per_nonstationary_postswitch_v2/prior_uniform_cross_run_drift_audit.csv`, and `execution_reconciliation/reconciliation_summary.json`. Also checked `configs/synthetic_v2/stationary.yaml`, `manipulation.yaml`, `behavior_diverse_retrieval_pilot.yaml`, `support_aware_heldout_confirmation.yaml`, the experiment log, and the PER and E2 scripts. This revision does not constitute a new runtime reproduction.

## Changes in v4 (step 4)

Revised only Architecture and Methods to define DDQN and its fixed update rules, the standardized history predictor and label-free historical retrieval, prediction-space averaging in retrieved_mean_mse, PER sampling and importance weighting, the online gate's observation timing, and the matched E2 sampling-regime contrast. E2 uses 51 historical and 13 shared current examples per mixed batch of 64, a 32-transition TD-loss holdout, 16 updates per fork, and three minibatch replicates per candidate and checkpoint. Added a separate E1 architecture diagnostic paragraph. No new experiments, numerical outcomes, bibliography entries, or figures were introduced. All sections outside Section 4 remain unchanged. The frozen bibliography was retained and the PDF compiled with repeated pdfLaTeX passes.

Verification sources: repository `src/agents/ddqn.py`, `src/agents/context_encoder.py`, `src/replay/relevance.py`, `src/replay/prioritized.py`, `configs/base.yaml`, `configs/synthetic_v2/behavior_diverse_retrieval_pilot.yaml`, `configs/synthetic_v2/per_nonstationary_postswitch_v2.yaml`, `configs/synthetic_v2/support_aware_heldout_confirmation.yaml`, `configs/synthetic_v2/e2_matched_checkpoint_utility_development.yaml`, `scripts/run_support_aware_heldout_confirmation_v2.py`, `scripts/run_e2_matched_checkpoint_utility_development_v2.py`, `docs/e2_matched_checkpoint_utility_protocol.md`, and `docs/e1d_onpolicy_q_representation_ablation_protocol.md`.

## Changes in v4 (step 3)

Revised Problem and Benchmark to clarify the hidden-context observation model, behavior-dependent identifiability (including the No-op case), fixed environment parameters, recurrence/novelty design and its limitations, predeclared validation criteria, and normalized adaptation metrics. Corrected ABA normalization to the mean A1 evaluations at 16k/18k/20k and distinguished it from the stationary-D reference and five-seed sanity results. Two corresponding sentences in Experimental Protocol and Discussion were corrected for consistency. Added an accessible description to the existing scenario figure and refined its caption. No experimental data, protocols, bibliography, or numerical results changed.

Verification sources: repository `src/environments/rotated_actuator.py`, `configs/synthetic_v2/stationary.yaml`, `configs/synthetic_v2/oracle_recovery_isolation.yaml`, `docs/experiment_log.md`, `results/synthetic_v2/manipulation/context_manipulation_checks.csv`, `results/synthetic_v2/learned_replay_recurrence_pilot/A1_reference_evaluations.csv`, `results/synthetic_v2/uniform_nonstationary_postswitch_v2/seed_1/manifest.json`, and `scripts/run_uniform_nonstationary_postswitch_v2.py`.

## Changes in v4 (step 2)

Revised Related Work to distinguish conventional replay baselines from contextual literature, explain DEER, MER, ReF-ER and context inference, and position the local return contrast against the expected value of a planning backup and recent sampling-regime research. Added Mattar and Daw (2018) and Korniak et al. (NeurIPS 2026, accessible preprint), and corrected the PEARL author order to match PMLR. No new experiments or performance claims were added. All other manuscript sections are unchanged from step 1.

Source checks: [DEER preprint](https://arxiv.org/html/2509.15032v1) and [IEEE record](https://ieeexplore.ieee.org/abstract/document/11462501); [MER](https://openreview.net/forum?id=B1gTShAct7); [ReF-ER](https://proceedings.mlr.press/v97/novati19a.html); [PEARL](https://proceedings.mlr.press/v97/rakelly19a.html); [VariBAD](https://www.jmlr.org/papers/v22/21-0657.html); [Mattar and Daw](https://doi.org/10.1038/s41593-018-0232-z); [Korniak et al.](https://arxiv.org/html/2605.10236v1), accepted status corroborated by [BAIR](https://bairblog.github.io/2026/12/04/bair-at-neurips-2026/). These are conceptual comparisons, not newly implemented SoTA baselines.

## Changes in v4 (step 1)

Revised only the Introduction to articulate the research gap, distinguish relevance, predictive compatibility and learning utility, connect the three research questions, and foreground the existing quantitative performance and empirical findings. The existing bibliography, results, and other manuscript sections are unchanged. The PDF was compiled with the supplied frozen bibliography and checked for unresolved citations and references.

## Changes in v3

1. Replaced the Uniform/PER mean-plus-SD AUC bar chart with **three explicitly paired seed-level contrasts** in each of ABA and ABD. This does not mix independent experiment lineages.
2. Reanalyzed the existing E2 checkpoint/candidate comparison with a **within-checkpoint ranking check** and subgroup breakdown (ABA versus ABD), and illustrated the original MSE-versus-return measurements in a new two-row figure.
3. Added a descriptive rank-summary table and clarified the nonindependence of checkpoints, candidates, and minibatch replicates. No new training, evaluation trajectories, confirmation seeds, model selection, significance tests, or changes in prior numerical results.

## Build the paper

From `paper/`:

```bash
pdflatex -interaction=nonstopmode main.tex
bibtex8 main   # or bibtex main, if available
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

The frozen `main.bbl` is included for compatibility with minimal LaTeX installations. If you do not have BibTeX available, `pdflatex main.tex` can use the existing bibliography without modifying citations. Repeat until references and pagination stabilize (four passes were tested for V5.1). Required local files are `main.tex`, `references.bib`, `main.bbl`, `ACM-Reference-Format.bst`, `acmart.cls` and the four PDF figures under `figures/`.

## Regenerate v3 empirical figures

See `../analysis/README.md`, which records exact GitHub source paths and blob SHAs. In a full git clone, run from the package root:

```bash
RSR_REPO=/absolute/path/to/relevance-support-replay python analysis/reanalyze_and_plot.py
```

When the git clone is unavailable, the included rounded snapshot data reproduce every descriptive count and the displayed point values:

```bash
python analysis/reanalyze_and_plot.py
```

The `make_figures.py` script regenerates the unchanged actuator-scenario schematic only. The two empirically derived figures are generated by the separate `analysis/reanalyze_and_plot.py` script.

## Historical outstanding items (V4; superseded by current guide)

- Confirm all group members' specific contributions and remove the manuscript's deliberately preserved verification note.
- Ensure repository root README includes tested command-by-command reproduction instructions.
- Verify whether the instructor wants eight pages of **body** plus references or simply the ACM conference format; this draft currently has thirteen PDF pages including references (references begin on page twelve).
- No new baseline or external benchmark is implied by this revision.

## Manuscript terminology cleanup (after step 8)

Replaced internal experiment identifiers (E1, E1b, E2, 05b, 05c, RQ2, RQ3c) in the reader-facing manuscript with descriptive experiment names, including captions and the performance summary. Research questions Q1–Q3, context labels, numerical results, cross-reference keys, source data, figures, analysis scripts, and repository paths are unchanged. Internal identifiers remain in artifact documentation for traceability.
