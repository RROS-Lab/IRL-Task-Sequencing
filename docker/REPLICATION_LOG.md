---
venue: ICRA
year: 2023
repo: RROS-Lab__IRL-Task-Sequencing
url: https://github.com/RROS-Lab/IRL-Task-Sequencing
commit: 0da413c
paper: Inverse Reinforcement Learning Framework for Transferring Task Sequencing Policies from Humans to Robots in Manufacturing Applications
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/demo.py
base_image: python:3.8-slim
gpu_required: "no"
data: bundled (data/synthetic_data, 10 tools; data/real_data, 18 tools)
demo: "runs the repo's feature_interaction.py on the 4 tool sets of Table I, checks whether the demonstrated sequence is the Dijkstra-lowest-cost sequence on all 10 synthetic tools with the published weights (plus uniform/random baselines); optional stages run the max-margin IRL training and evaluate the learned weights"
run_command: "docker build -t osrr/rros-lab__irl-task-sequencing:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/rros-lab__irl-task-sequencing:demo /opt/irl-task-sequencing/docker/run_demo.sh table1 eval train"
result: partial
result_detail: "D_syn: Table I rho 0.222/0.222/0.167/0.222 vs paper 1.0/0.9/0.5/0.4 (FAIL); published weights make the demo the lowest-cost sequence on 10/10 tools (uniform weights 9/10, random 5/10); max-margin IRL (seed 0, 2 loops, 42 min) learns weights with cosine 0.9998 to the published ones but the demo is lowest on only 4/6 training and 1/4 test tools (loop-1 weights 4/6 and 4/4), paper claims all tools; effort stage not completed (hours)"
fixes: "no Dockerfile upstream: python:3.8-slim with numpy 1.24.4/scipy 1.10.1/pandas 1.5.3/matplotlib 3.7.5/seaborn 0.12.2; scripts run on a temp copy because they write into data/ and next to the repo; Table I tool sets without tool 1 crash (KeyError traj_id): tools renumbered 1..k in the copy; learned weights parsed from the final print because __main__ drops the return value; scripts run via runpy with a fixed seed (upstream is unseeded); own Dijkstra-based evaluator for train/test tools (repo has none)"
image_size: 450 MB
build_minutes: 1
work_minutes: 120
date: "2026-12-20"
---

## Summary

The repository is the authors' Python implementation (no neural networks) of max-margin inverse reinforcement learning for task sequencing in composite prepreg layup: a linear cost over 10 hand-designed region features is fitted with `scipy.optimize.minimize` so that the expert's region sequence becomes the shortest path through a graph of draping states, plus a feature-interaction coverage metric rho (Table I) and a 4-weight "effort" preference on the starting region. It builds in a plain `python:3.8-slim` image and all three upstream scripts run headless on the bundled synthetic dataset D_syn.

Against the paper:

- **Table I (rho on D_syn) is not reproduced.** The released `feature_interaction.py` with the released thresholds gives rho = 0.222, 0.222, 0.167, 0.222 for the four tool sets where the paper reports 1.0, 0.9, 0.5, 0.4. The thresholds in `data/feature_interaction.json` (e.g. z_height 10/24/30) are on the scale of the real-data features (the real z_height feature includes a 100/(20·z_max) term, 5–23 for the real z_max of 0.22–1.0), while the synthetic z_height feature values are 0–1.75 (`data/feature_values_num_10.csv`, raw synthetic z_max -2..3), so nearly every value bins as "L" and only 2 of the 9 level pairs per interaction can appear.
- **The authors' published performance weights** (`config/effort_learner.json`) make the demonstrated sequence the lowest-cost sequence on all 10 D_syn tools (6 training, 4 test), as the paper states. But uniform weights already do so on 9/10 tools and random weights on 5/10, so this check discriminates weakly.
- **Running the IRL training ourselves** (shipped config, seed 0, 2 aggregation loops, 42 min on one core) gives weights almost parallel to the published ones (cosine 0.9998), but the demonstrated sequence is lowest on only 4/6 training tools and 1/4 test tools. The loop-1 weights do better (4/6 and 4/4). An unseeded exploratory run gave nearly identical loop-1 weights with the same 4/6, 4/4 outcome. This does not match the paper's "lowest cost for all demonstration tools".
- The effort stage runs but did not finish within the time box: its `k_similar_paths` enumerates every sequence that costs no more than the demonstration (103 s for tool 2 alone, much longer for the 12-region tools).

Result: **partial**.

## Repository

- `src/feature_interaction.py`, `src/performance_preference_learning.py`, `src/effort_preference_learning.py`: the three stages, configured by `config/*.json` (default split: test tools 4, 5, 7, 10; train on 1, 2, 3, 6, 8, 9).
- `src/datastructures.py` (`Graph`: state graph with 2^N states, edge features), `src/utilities.py` (Dijkstra, Yen-style k shortest paths, sampling, plotting), `src/feature_utilities.py` (features).
- Data: `data/synthetic_data/Mold_1..10_Data.csv`, `data/real_data/Mold_*_Data.csv` (18 tools; ids 12 and 15 are missing).
- Python only, requirements `scipy numpy pandas seaborn` (unpinned), plus matplotlib (not listed). No Docker files, no tests, no evaluation script, no random seed.
- Paper: obtained from the authors' project site (Google Sites, linked from the README; a Google Drive PDF), text extracted with `pdftotext`. Not on arXiv.

## Steps

1. **Triage.** The method is IRL that fits a 10-element linear reward with L-BFGS-B, with no neural network and no RL policy training, so it is allowed to run. CPU only.
2. **Paper targets.** Table I: rho = 1.0 / 0.9 / 0.5 / 0.4 for D_syn tool sets {1..10}, {1,6,7,8,9,10}, {2,3,4,6,7}, {1,2,3,4,5}. Sec. VI and the Conclusion: "our method was able to achieve the lowest cost for all demonstration tools in both real and synthetic data". Fig. 4/5 give no numbers to compare.
3. **Pass criteria** (written before the demo runs, after one exploratory probe of `feature_interaction.py` on tool sets {1..10} and {1,6,7,8,9,10} that already showed 0.222):
   - C1 (Table I): rho from the repo's `feature_interaction.py` within 0.1 of the paper for all four sets.
   - C2: with weights learned by the repo's max-margin IRL (shipped `performance_learner.json`), the demonstrated sequence has the lowest cost (equal to the Dijkstra shortest path, tolerance 1e-6 relative) on all 6 training tools. Test tools are reported separately.
   - C3: the same check with the authors' published weights, on all 10 tools.
   - C4: the effort stage ranks the demonstrated start region lowest on all training tools.
4. **Image.** `python:3.8-slim` with numpy 1.24.4, scipy 1.10.1, pandas 1.5.3, matplotlib 3.7.5, seaborn 0.12.2 (early-2023 versions). It built first time (pip step 21 s). Non-root user `irl`. The image builds nothing in parallel and runs one Python process; every container used `--cpus=3`, `MAKEFLAGS=-j3` is set, and every run used `-e NVIDIA_VISIBLE_DEVICES=void`.
5. **Raw runs of the upstream scripts** in a copy of the repo:
   - `feature_interaction.py` with the shipped config runs and writes CSVs into `data/`. It prints only a per-interaction count dictionary, not rho: rho is `feature_interaction_obj.l2_no_of_captured_interactions` (captured level pairs / 9, per declared interaction). The demo averages it over the 2 declared interactions, so Eq. 6 is captured / possible over both.
   - A tool set without tool 1 crashes: `KeyError: 'traj_id'` (feature_interaction.py:357: the dictionary is initialised only when `i == start_index`, line 352, and `start_index` is fixed to 1). Workaround in the demo: copy the selected tools into the copy's `synthetic_data/` renumbered 1..k.
   - `performance_preference_learning.py`: each objective evaluation takes about 8 s (pure-Python Dijkstra over up to 4096 states, with deepcopies), and loop 1 converged after about 110 evaluations (unseeded run, stopped during loop 2). The learned weights are only printed, because `__main__` discards the return value of `automated_active_learning()`. The final "System Converged with weights" line is printed even when the loop stops at `max_iterations` without converging.
6. **Demo** (`docker/demo.py`). It copies the repo to `$IRL_OUT` or a temp folder and runs each upstream script as `__main__` with `runpy`, seeding `random` and `numpy.random` (`IRL_SEED`, default 0). Stages:
   - `table1`: computes rho for the four tool sets.
   - `eval`: own evaluator that, for each of the 10 D_syn tools, re-weights the repo's `Graph`, computes the cost of the demonstrated sequence with `utils.getPathCost`, and compares it with the cost of the Dijkstra shortest path (`utils.shortest_path_dijstra`). Ties count as lowest, because many sequences have equal cost. Runs with the published, uniform and random(seed 0) weights.
   - `train`: the shipped performance config, then the same evaluation and the cosine similarity to the published weights.
   - `evalw`: evaluates given weight vectors.
   - `effort`: the effort stage with the performance weights; checks the start-region ranking.
   - Default stages: `table1 eval` (about 5 min). Stdout is the `[demo] ...` lines, which are also written to `$IRL_OUT/demo.log`. The upstream prints go to per-stage log files.
7. **Effort stage.** It did not finish in 16 min (first default run) or in a second attempt. A probe timed `utils.k_similar_paths` with the published weights: tool 3 (6 regions) 0.6 s, 8 paths; tool 4 (8) 2.1 s, 7 paths; tool 9 (9) 5.1 s, 7 paths; tool 7 (9) 14 s, 15 paths; tool 2 (10) 103 s, 63 paths. Tool 1 (12 regions) had not finished after more than 30 s when the probe was stopped. The training set contains three tools with 11–12 regions, so the effort stage would take hours. It was removed from the default stages and is not reported (C4 not evaluated).
8. **Training run** (`run_demo.sh table1 eval train`, seed 0): 2552 s in total (upstream "Total Time for Training : 2498 s"). Loop 1 took about 165 objective evaluations and loop 2 about 66. The `[demo]` stdout of this run was lost when the `--rm` container exited, before `demo.log` was added. The learned weights are in `out_train/train_seed0.log`, and the evaluation of those weights was rerun deterministically with the `evalw` stage (`out_evalw/demo.log`), together with the seed-0 loop-1 weights and the loop-1 weights of the unseeded raw run.
9. **Real data (extra).** `feature_interaction.py` on all 18 real tools crashes while loading tool 13: `KeyError: '3'` in `feature_utilities.evaluate_boundary_opp_status` (feature_utilities.py:251). Tools 1–11, 14, 16, 17 load; the probe ended before 18–20. Not pursued further, so the real-data claims (rho = 1.0, lowest cost on all D_real tools) were not tested.
10. **Final default run** (`table1 eval`), written to `out_default/demo.log`. After it, only the Dockerfile header comment, our internal notes and a guard in `demo.py` (an unknown stage now prints FAIL instead of an empty PASS) changed. The image was rebuilt and checked: it runs as user `irl`, and the guard works.

## Result

Table I (D_syn; `out_default/demo.log` and `out_train/table1.log`; the same in all three runs):

| Tool set | Paper rho (Table I) | Ours | Level pairs seen (neighbor_angle,z_height / z_height,curvature) |
| --- | --- | --- | --- |
| {1,...,10} | 1.0 | 0.222 | HL, LL / LL, LM |
| {1,6,7,8,9,10} | 0.9 | 0.222 | HL, LL / LL, LM |
| {2,3,4,6,7} | 0.5 | 0.167 | HL, LL / LL |
| {1,2,3,4,5} | 0.4 | 0.222 | HL, LL / LL, LM |

Demonstrated sequence = lowest-cost sequence (Dijkstra) on D_syn tools:

| Weights | Training tools (1,2,3,6,8,9) | Test tools (4,5,7,10) | Source |
| --- | --- | --- | --- |
| Published (config/effort_learner.json) | 6/6 | 4/4 | out_default/demo.log |
| Uniform (all 1) | 6/6 | 3/4 (tool 7: 20.6788 vs 20.6759) | out_default/demo.log |
| Random U(0.1,10), seed 0 | 4/6 | 1/4 | out_default/demo.log |
| Learned, seed 0, after loop 2 (final) | 4/6 (tools 6, 8 violate: 38.2664 vs 38.1813; 32.8318 vs 32.7789) | 1/4 (4, 5, 7 violate) | out_evalw/demo.log |
| Learned, seed 0, after loop 1 | 4/6 (tools 1, 6 violate by 0.005) | 4/4 | out_evalw/demo.log |
| Learned, unseeded run, after loop 1 | 4/6 (tools 1, 6 violate by 0.002) | 4/4 | out_evalw/demo.log |
| Paper (Sec. VI, Conclusion) | all | all | - |

Learned weights (seed 0, final): `[0.1, 0.1, 0.1, 1.0467, 40.2717, 3.861, 3.861, 1.7776, 0.1, 3.0929]`. Published: `[0.1, 0.1, 0.1, 0.1, 11.360, 1.0917, 1.0917, 0.4535, 0.1, 0.8050]`. Cosine similarity 0.9998: the same direction, scaled about 3.5x.

Excerpt from the training run (`docker logs`, before the container exited):

```
[demo] Learned weights after 2 aggregation loop(s), 2552 s: [0.1, 0.1, 0.1, 1.0467, 40.2717, 3.861, 3.861, 1.7776, 0.1, 3.0929]
[demo] Cosine similarity of learned vs published performance weights: 0.9998
```

`out_evalw/demo.log`:

```
[demo]   given_w0   demonstrated sequence is lowest cost on 4/6 training and 1/4 test tools
[demo]   given_w1   demonstrated sequence is lowest cost on 4/6 training and 4/4 test tools
[demo]   given_w2   demonstrated sequence is lowest cost on 4/6 training and 4/4 test tools
```

Criteria: C1 FAIL, C2 FAIL (4/6), C3 PASS (10/10, but uniform weights reach 9/10), C4 not evaluated. The default demo prints `[demo] RESULT: FAIL` because of C1.

Final default run (`out_default/demo.log`, lines truncated at 200 characters):

```
[demo] Table I tools [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  paper rho 1.0  ours 0.222  DIFF  level pairs seen {'neighbor_angle,z_height': ['HL', 'LL'], 'z_height,curvature': ['LL', 'LM']}
[demo] Table I tools [1, 6, 7, 8, 9, 10]              paper rho 0.9  ours 0.222  DIFF  level pairs seen {'neighbor_angle,z_height': ['HL', 'LL'], 'z_height,curvature': ['LL', 'LM']}
[demo] Table I tools [2, 3, 4, 6, 7]                  paper rho 0.5  ours 0.167  DIFF  level pairs seen {'neighbor_angle,z_height': ['HL', 'LL'], 'z_height,curvature': ['LL']}
[demo] Table I tools [1, 2, 3, 4, 5]                  paper rho 0.4  ours 0.222  DIFF  level pairs seen {'neighbor_angle,z_height': ['HL', 'LL'], 'z_height,curvature': ['LL', 'LM']}
[demo]   uniform_w  tool  7 ( 9 regions, test ): demo cost    20.6788  shortest    20.6759  VIOLATION
[demo]   uniform_w  demonstrated sequence is lowest cost on 6/6 training and 3/4 test tools
[demo]   random_w   demonstrated sequence is lowest cost on 4/6 training and 1/4 test tools
[demo]   authors_w  tool  7 ( 9 regions, test ): demo cost     6.9063  shortest     6.9063  demo is lowest
[demo]   authors_w  demonstrated sequence is lowest cost on 6/6 training and 4/4 test tools
[demo] check table1 rho within 0.1 of paper for all 4 tool sets             FAIL
[demo] check published weights: demo lowest on all 10 tools                 PASS
[demo] RESULT: FAIL
```

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/RROS-Lab__IRL-Task-Sequencing.git
cd RROS-Lab__IRL-Task-Sequencing
docker build -t osrr/rros-lab__irl-task-sequencing:demo .
# Table I + published-weights evaluation (about 5 min)
docker run --rm --cpus=3 osrr/rros-lab__irl-task-sequencing:demo
# + max-margin IRL training and evaluation of the learned weights (about 45 min more)
mkdir -p <out> && chmod 777 <out>
docker run --rm --cpus=3 -e IRL_OUT=/out -e IRL_SEED=0 -v <out>:/out \
    osrr/rros-lab__irl-task-sequencing:demo /opt/irl-task-sequencing/docker/run_demo.sh table1 eval train
# evaluate given weight vectors
docker run --rm --cpus=3 -e IRL_WEIGHTS="0.1,0.1,0.1,1.0467,40.2717,3.861,3.861,1.7776,0.1,3.0929" \
    osrr/rros-lab__irl-task-sequencing:demo /opt/irl-task-sequencing/docker/run_demo.sh evalw
```

On a host whose default Docker runtime is `nvidia`, add `-e NVIDIA_VISIBLE_DEVICES=void`; no GPU is needed.

## Limitations / notes

- Only one seeded training run was completed, because each takes about 42 min on one core. A second run (unseeded, stopped after loop 1) gave nearly the same loop-1 weights and the same 4/6, 4/4 outcome. Does more aggregation (a larger `max_iterations`) reach 6/6? Not tested. Loop 2 made the test result worse (4/4 to 1/4), which is the opposite direction.
- The violations are small in absolute terms (0.002–0.17 cost units on costs of 24–49). The check is strict "lowest cost", and ties count as passes. The repo's own convergence test (`user_preferred_path_cost > cost_of_k_paths[0]`) is the same comparison.
- The paper says rho uses a Chi-squared uniformity test (alpha 0.05). The code uses a skewness threshold (kappa = 2), and on D_syn rho does not change between kappa = 2 and no threshold. Do the authors' Table I numbers come from different (synthetic-scale) thresholds or from a different interaction list? Not confirmed: the released JSON gives the values above.
- The uniform-weight baseline already reaches 9/10, so "demo is lowest" on D_syn is a weak test of the learned reward. The paper's ablations (Fig. 4: violations per loss term) have no numbers to compare against.
- Effort-based preference learning (Fig. 5) was not completed (see Steps 7). The real-dataset experiments and the robot trials (0.7 mm layup error) need hardware or a tool file that fails to load (tool 13), and were not attempted.
- Upstream issues worth reporting: KeyError when tool 1 is excluded (feature_interaction.py), tool 13 of the real data fails to load, learned weights not saved, "System Converged" printed even without convergence, no random seed, matplotlib missing from requirements.
- The `out_default/`, `out_train/` (table1.log, train_seed0.log) and `out_evalw/` folders named above are the `IRL_OUT` output folders of our runs (not part of this repository); the raw-run and probe logs and the paper text stayed on our machine.

## Reviewer note (2026-12-20)

Checked: `out_default/demo.log` gives Table I rho 0.222 / 0.222 / 0.167 / 0.222 against the paper's 1.0 / 0.9 / 0.5 / 0.4 and prints `[demo] RESULT: FAIL`. The code tests interactions with `scipy.stats.skew` (`src/feature_interaction.py:12`, called at line 133), while the paper (line 195 of our `pdftotext` extraction) describes a Chi-squared test. Recomputed independently: the weights learned with seed 0 (`out_train/train_seed0.log`, last line) have cosine 0.9998 with the authors' `performance_weights` in `config/effort_learner.json:6`. With the published weights the demonstration is the lowest-cost sequence on 10/10 tools, as `out_evalw/demo.log` shows; uniform weights already reach 9/10, so that test is weak.

The result stays `partial`: the IRL method runs and recovers weights almost parallel to the published ones, but Table I is not reproduced (the released thresholds are on the real-data scale), the learned weights make the demonstration lowest on only 4/6 training tools, the effort stage was not completed, real-data loading crashes, and one exploratory probe preceded the written criteria (the log says so).
