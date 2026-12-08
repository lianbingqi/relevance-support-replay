# When Similar Experience Is Not Useful: Dynamics Compatibility and Learning Utility in Nonstationary Reinforcement Learning

**Bingqi Lian · Linfeng Cheng · Yiwei Jin**

University of Maryland, College Park | MSML635 / MSAI635 Reinforcement Learning | Fall 2026 final project

[Reproduction guide](REPRODUCE.md) · [Analysis provenance](analysis/README.md) · [Simulation demonstration](demo/README.md)

## Overview

Experience replay is central to off-policy reinforcement learning, but the value of past transitions can change when the environment dynamics change. Historical data may accelerate recovery when familiar dynamics return and interfere with adaptation when the agent encounters a new transition mechanism. This project examines when historical reuse helps, when it hurts, and whether predictive fit provides a useful signal for selecting experience.

The study separates three quantities:

- **Historical relevance:** similarity between recent interaction history and stored experience in a learned dynamics representation.
- **Predictive compatibility:** the error incurred when a historical dynamics representation is used to predict current transitions.
- **Local learning utility:** the difference in greedy policy return after matched historical-mixture and current-only DDQN updates at the same learner checkpoint.

The contribution is an empirical diagnostic study of these quantities, rather than a new replay algorithm or a claim of universal superiority over existing methods.

## Quick start

Use a clean checkout and an isolated Python environment. The original experiments and the report-analysis workflow use CPU execution.

```bash
git -c core.autocrlf=false clone https://github.com/lianbingqi/relevance-support-replay.git
cd relevance-support-replay
python -m pip install -r requirements.txt
python -m pytest -q
python analysis/reproduce_all.py
```

The final command checks archived inputs and regenerates the report's four tables, four figures, and supporting statistical analyses without retraining models. It writes to a new timestamped directory next to the repository, leaving the committed results intact. To specify a different, nonexistent output directory outside the checkout, run:

```bash
python analysis/reproduce_all.py --output-dir ../rsr-reproduced
```

See [REPRODUCE.md](REPRODUCE.md) for output definitions, input verification, experiment entry points, runtime considerations, and the distinction between archived-result reproduction and full training.

## Research questions and experimental design

**Q1. Historical representation and retrieval.** Can recent transition histories encode hidden dynamics sufficiently to retrieve relevant experience and accelerate recurrence adaptation?

**Q2. Replay effectiveness under changing dynamics.** How do conventional and learned replay strategies behave under recurrence and novelty, and can predictive compatibility reliably guide historical reuse?

**Q3. Predictive compatibility and learning utility.** At an identical learner checkpoint and fixed update budget, does greater compatibility correspond to a larger return contrast against current-only updating?

### Hidden actuator benchmark

The benchmark is a synthetic two-dimensional point-mass stabilization task. The agent observes position and velocity and chooses from five discrete actions (No-op and four cardinal directions). A hidden rotation changes how nominal actions affect physical motion, while the observation space, action space, reward and objective remain fixed.

| Context | Actuator rotation |
| --- | ---: |
| A | 0° |
| B | 90° |
| D | 180° |

The recurrence schedule (`A → B → A`) revisits familiar dynamics. The novelty schedule (`A → B → D`) enters a previously unseen context. Both have a 90° final change in rotation magnitude, although destination context and novelty are not separately identified. The [actuator scenario diagram (PDF)](paper/figures/scenario.pdf) illustrates the benchmark. Environment implementation and parameters are provided in [src/environments](src/environments/) and [configs/synthetic_v2](configs/synthetic_v2/).

In stationary controls across five seeds, the mean greedy return exceeds the random-policy mean in all three contexts, and no evaluation safety terminations are observed. This establishes learnability at the context-aggregate level, not a per-seed performance guarantee.

### Research framework

The primary value learner is a state-only Double DQN (DDQN). A self-supervised GRU encoder maps eight recent transitions to a 16-dimensional dynamics representation. Learned Relevance retrieves historical windows using cosine similarity without true context labels. The support-aware variant evaluates the prediction error of retrieved representations on recent transitions and falls back to Recent replay when the gate rejects a historical query. Uniform replay, Recent replay and prioritized experience replay (PER) provide conventional comparators. Oracle Relevant replay uses privileged context information for diagnostic comparison.

The matched-checkpoint utility experiment forks the learner at 24 checkpoints (three development seeds, two schedules and four post-switch steps). Three historical candidate pools are tested with 16 offline updates per arm and three minibatch replicates per candidate. Mixed batches contain 51 historical and 13 shared current transitions, compared with a current-only batch of 64. The 216 paired contrasts measure short-horizon return effects relative to current-only updating, not the intrinsic value of individual transitions.

See the [research architecture diagram (PDF)](paper/figures/research_architecture.pdf) and the [matched-checkpoint protocol](docs/e2_matched_checkpoint_utility_protocol.md).

## Main findings

### Q1. Relevant historical experience improves recurrence adaptation

The history encoder reduces dynamics-prediction MSE by 90.8% relative to the no-history control in the behavior-diverse offline comparison. The frozen-trajectory retrieval diagnostic nevertheless misses the prespecified early precision threshold, so offline representation quality alone does not establish reliable early retrieval.

Learned Relevance reduces mean sustained recovery from 1,000 to 400 environment transitions and increases normalized early adaptation AUC by 0.542 relative to its matched Recent baseline. All three development seeds show a positive AUC difference. The result establishes that label-free historical retrieval can support recovery under the tested recurring dynamics.

| Seed | Recent | Learned Relevance | Oracle Relevant | Learned − Recent |
| ---: | ---: | ---: | ---: | ---: |
| 1 | -0.259 | 0.916 | 0.908 | +1.175 |
| 2 | 0.616 | 0.928 | 0.968 | +0.311 |
| 3 | 0.737 | 0.876 | 0.925 | +0.139 |
| Mean | 0.365 | 0.907 | 0.934 | +0.542 |

The early AUC summarizes the normalized return curve over the first 2,000 post-switch transitions. Sustained recovery requires a normalized score of at least 0.9 at two consecutive evaluations. See the [recurrence results](results/synthetic_v2/learned_replay_recurrence_3seed/paired_advantages_all_3seeds.csv).

### Q2. Historical replay can hinder novel-dynamics adaptation

In a separate matched experiment with its own Recent branches, Uniform and PER improve early adaptation under recurrence but reduce it under novelty.

| Schedule | Uniform − Recent AUC | PER − Recent AUC |
| --- | ---: | ---: |
| ABA (recurrence) | +0.634 | +0.653 |
| ABD (novelty) | -0.522 | -0.686 |

All three Recent branches recover under ABD, while none of the Uniform or PER branches reaches sustained recovery within 10,000 transitions. These comparisons should not be pooled with the earlier Learned Relevance experiment into a single method ranking.

![Paired normalized early AUC contrasts for Uniform and PER under recurrence and novelty](analysis/paired_auc_seedwise.png)

*Each connected pair represents one development seed. Positive differences favor historical replay over the matched Recent branch. The plot does not imply inferential confidence intervals.*

Predictive compatibility also illustrates an offline-to-online gap. The development probe achieves an AUROC of approximately 0.995 for distinguishing recurrence from novelty, yet the fixed support gate accepts novel D queries at rates of 41.2% and 87.2% on seeds 2 and 3. Both exceed the predeclared 30% upper limit, so the joint confirmation criteria are not met.

### Q3. Predictive fit does not reliably rank local learning utility

At the matched checkpoints, lower predictive MSE and higher sampled gradient cosine show substantial disagreement with the observed ranking of local return effects.

| Diagnostic | Predictive MSE | Gradient alignment |
| --- | ---: | ---: |
| Highest-utility candidate selected | 8/24 | 8/24 |
| Within-checkpoint pairwise agreement | 35/72 | 35/72 |
| Selected candidate has negative utility | 16/24 | 16/24 |
| All three candidates have negative utility | 7/24 | 7/24 |
| Negative selection despite a positive alternative | 9/24 | 9/24 |

The two proxies select different candidates at 19 of 24 checkpoints, and 35 of 72 candidate cells have mixed utility signs across their three minibatch replicates. These are descriptive observations, not independent trials or evidence of statistical equivalence between the proxies. Gradient alignment is an exploratory diagnostic, not a full Meta-Experience Replay implementation.

![Predictive compatibility MSE versus local return utility, with within-checkpoint rank comparisons](analysis/e2_relationship.png)

*Utility is measured against current-only updating. The rank comparison is conducted within each checkpoint rather than pooling incompatible metric scales.*

Taken together, the results suggest separating the decision to reuse historical experience from the decision about which historical candidate to use.

## Reproducibility and repository structure

| Component | Location |
| --- | --- |
| Core DDQN, environment, replay and representation implementations | [src/](src/) |
| Original experiment runners | [scripts/](scripts/) |
| Experiment configurations | [configs/](configs/) |
| Archived quantitative results and run metadata | [results/](results/) |
| Archived experimental plots | [figures/](figures/) |
| Report analysis, data provenance and reproduction entry point | [analysis/](analysis/) |
| Report figures and schematic-generation scripts | [paper/](paper/) |
| Research protocols, development history and experiment logs | [docs/](docs/) |
| Unit and integration tests | [tests/](tests/) |
| Recorded simulation demonstration and renderer | [demo/](demo/) |

The repository provides software verification through pytest and archived-result reproduction through `analysis/reproduce_all.py`. The analysis runner checks eight archived input Git blob identifiers, verifies the 216 contrasts against the 72 candidate summaries, and produces four CSV tables, four PDF figures, supporting analysis outputs and `reproduction_summary.json` with output hashes and runtime versions. No external dataset, GPU or LaTeX installation is required for report analysis.

Original training runners and configurations are also provided, but full training has not been independently rerun end to end as part of the report reproduction pipeline. Cross-runtime numerical drift is documented, and `requirements.txt` is not a lock file. Use a separate checkout for training to avoid overwriting archived outputs. In particular, the frozen trajectory binary is intentionally excluded from version control and must be regenerated before the corresponding comparison. See [REPRODUCE.md](REPRODUCE.md) and the [analysis provenance](analysis/README.md) for the full instructions.

## Simulation demonstration

[Watch or download the simulation video](demo/MSAI635_Robot_Demo.mp4). The demonstration illustrates the same scripted right command in contexts A, B and D, then compares matched greedy rollouts from a seed-1 recurrence rerun at 500 post-switch steps. This is a qualitative simulator case study, not a physical robot experiment or additional independent evidence. The [demo guide](demo/README.md) explains how to regenerate the video from the recorded simulator states.

## Limitations and future work

The experiments use a single synthetic dynamics family, three development seeds and two held-out gate seeds. Novelty and destination context are confounded, and checkpoint/candidate observations share trajectories. The 16-update utility measurements do not establish long-term learning effects or a general ranking of replay algorithms. The support gate did not meet its confirmation criteria. Future work should examine additional nonstationary benchmarks, compare replay strategies from common pre-switch states, distinguish replay sampling from importance weighting effects, and prospectively evaluate learner-dependent utility predictors.

## Selected references

- Van Hasselt, Guez and Silver (2016). [Deep Reinforcement Learning with Double Q-Learning](https://doi.org/10.1609/aaai.v30i1.10295). AAAI.
- Schaul et al. (2016). [Prioritized Experience Replay](https://arxiv.org/abs/1511.05952). ICLR.
- Fedus et al. (2020). [Revisiting Fundamentals of Experience Replay](https://proceedings.mlr.press/v119/fedus20a.html). ICML.
- Rakelly et al. (2019). [Efficient Off-Policy Meta-Reinforcement Learning via Probabilistic Context Variables](https://proceedings.mlr.press/v97/rakelly19a.html). ICML.
- Riemer et al. (2019). [Learning to Learn Without Forgetting by Maximizing Transfer and Minimizing Interference](https://mlanthology.org/iclr/2019/riemer2019iclr-learning/). ICLR.
- Mattar and Daw (2018). [Prioritized Memory Access Explains Planning and Hippocampal Replay](https://doi.org/10.1038/s41593-018-0232-z). Nature Neuroscience.

## Author contributions

**Bingqi Lian:** Led the conceptualization, research methodology, experimental design, and implementation of the reinforcement learning framework. Conducted the quantitative experiments, statistical analyses, diagnostic investigations, and reproducibility validation.

**Linfeng Cheng:** Assisted in the selection of research methods, experimental design, and statistical analysis approaches. Developed the simulation demonstration and behavioral visualizations to illustrate agent responses under changing dynamics. Contributed to the qualitative interpretation of policy behavior and the presentation of the system architecture, evaluation protocol, and recurrence adaptation results.

**Yiwei Jin:** Contributed to literature search, research background synthesis, and scientific communication. Prepared the presentation slides and supporting transcript, and contributed to repository documentation, README preparation, and documentation validation.

All three contributors contributed to manuscript writing and final reviewing.
