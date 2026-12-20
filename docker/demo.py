"""Headless demo of IRL-Task-Sequencing (Manyar et al., ICRA 2023).

Runs the repository's own code on the bundled synthetic dataset (D_syn) and
checks it against the paper:

  table1  feature interaction coverage rho for the four tool sets of Table I
          (feature_interaction.py, run once per tool set)
  eval    cost of the demonstrated sequence vs the Dijkstra shortest sequence
          on all 10 D_syn tools, with the performance weights the authors
          published in config/effort_learner.json (and two baselines)
  train   performance-based max-margin IRL (performance_preference_learning.py,
          default config: train on tools 1,2,3,6,8,9, test on 4,5,7,10), then
          the same evaluation with the learned weights; slow (about 35 min
          on one CPU core)
  effort  effort-based (starting region) preference learning
          (effort_preference_learning.py) with the performance weights; very
          slow (its k_similar_paths enumerates every sequence that costs no
          more than the demonstration: 103 s for tool 2 alone)

  evalw   the same evaluation for the weight vectors given in IRL_WEIGHTS
          (comma-separated values, several vectors separated by ";")

Usage: demo.py [stage ...]   (default: table1 eval, about 5 min;
                              "all" = table1 eval train effort)
Environment: IRL_OUT  output folder (default: a new temporary folder);
                      the [demo] lines are also appended to IRL_OUT/demo.log
             IRL_SEED random seed for the training stages (default 0)
"""

import contextlib
import io
import json
import os
import random
import runpy
import shutil
import sys
import tempfile
import time

import numpy as np

REPO = os.environ.get("IRL_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAPER_TABLE1 = [([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 1.0), ([1, 6, 7, 8, 9, 10], 0.9),
                ([2, 3, 4, 6, 7], 0.5), ([1, 2, 3, 4, 5], 0.4)]
TEST_TOOLS = [4, 5, 7, 10]
ALL_TOOLS = list(range(1, 11))


LOG_FILES = []


def log(msg):
    print("[demo] " + msg, flush=True)
    for name in LOG_FILES:
        with open(name, "a") as f:
            f.write("[demo] " + msg + "\n")


def make_workdir(out):
    """Copy the repository into out/repo; the scripts write next to it."""
    work = os.path.join(out, "repo")
    if os.path.exists(work):
        shutil.rmtree(work)
    shutil.copytree(REPO, work, ignore=shutil.ignore_patterns(".git", "docker"))
    return work


def run_script(work, script, config_name, config, logfile, seed=None):
    """Run one upstream script as __main__ inside the work copy; return its globals."""
    with open(os.path.join(work, "config", config_name), "w") as f:
        json.dump(config, f, indent=1)
    src = os.path.join(work, "src")
    old_argv, old_cwd, old_path = sys.argv, os.getcwd(), list(sys.path)
    sys.argv = [script, "-i", config_name]
    sys.path.insert(0, src)
    os.chdir(src)
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    try:
        with open(logfile, "a") as f, contextlib.redirect_stdout(f):
            result = runpy.run_path(os.path.join(src, script), run_name="__main__")
    finally:
        sys.argv, sys.path = old_argv, old_path
        os.chdir(old_cwd)
    return result


def stage_table1(out):
    work = make_workdir(out)
    logfile = os.path.join(out, "table1.log")
    syn = os.path.join(work, "data", "synthetic_data")
    full = os.path.join(work, "data", "synthetic_full")
    os.rename(syn, full)
    ok = True
    for tools, paper_rho in PAPER_TABLE1:
        # feature_interaction.py assumes tool 1 is in the set (KeyError 'traj_id'
        # otherwise): give the selected tools the ids 1..k in a fresh folder.
        os.makedirs(syn)
        for new_id, old_id in enumerate(tools, start=1):
            shutil.copy(os.path.join(full, "Mold_%d_Data.csv" % old_id),
                        os.path.join(syn, "Mold_%d_Data.csv" % new_id))
        cfg = {"data_type": "synthetic", "testing_molds": [], "plot_data": False,
               "dataset_count": len(tools), "feature_count": 10, "skewness_threshold": 2}
        try:
            g = run_script(work, "feature_interaction.py", "table1.json", cfg, logfile)
        finally:
            shutil.rmtree(syn)
        obj = g["feature_interaction_obj"]
        declared = [a + "," + b for a, b in obj.suspected_l2_interacting_features]
        captured = obj.l2_no_of_captured_interactions
        rho = float(np.mean([captured.get(k, 0.0) for k in declared]))
        types = {k: sorted(t for t, c in obj.l2_featurewise_interaction_type_count.get(k, {}).items() if c)
                 for k in declared}
        within = abs(rho - paper_rho) <= 0.1
        ok = ok and within
        log("Table I tools %-32s paper rho %.1f  ours %.3f  %s  level pairs seen %s"
            % (tools, paper_rho, rho, "ok" if within else "DIFF", types))
    os.rename(full, syn)
    return ok


def load_graphs(work, tools):
    sys.path.insert(0, os.path.join(work, "src"))
    import datastructures  # pylint: disable=import-outside-toplevel
    graphs = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for t in tools:
            fn = os.path.join(work, "data", "synthetic_data", "Mold_%d_Data.csv" % t)
            graphs[t] = datastructures.Graph(fn, "synthetic")
    return graphs


def evaluate(graphs, weights, label):
    """Demonstrated sequence cost vs Dijkstra shortest sequence cost per tool."""
    import utilities as utils  # pylint: disable=import-outside-toplevel
    lowest = {}
    for t, g in graphs.items():
        g.reinitialize_weights(np.asarray(weights, dtype=float))
        demo = utils.getPathCost(g.vert_dict, g.user_preferred_path_num)
        _, prev = utils.shortest_path_dijstra(g.vert_dict, g.source_node)
        path, _, _ = utils.get_dijstra_result(g.source_node, g.goal_node, prev)
        best = utils.getPathCost(g.vert_dict, path)
        is_lowest = demo <= best + 1e-6 * max(1.0, abs(best))
        lowest[t] = is_lowest
        log("  %-10s tool %2d (%2d regions, %s): demo cost %10.4f  shortest %10.4f  %s"
            % (label, t, g.no_of_regions, "test " if t in TEST_TOOLS else "train",
               demo, best, "demo is lowest" if is_lowest else "VIOLATION"))
    train_ok = sum(lowest[t] for t in lowest if t not in TEST_TOOLS)
    test_ok = sum(lowest[t] for t in lowest if t in TEST_TOOLS)
    log("  %-10s demonstrated sequence is lowest cost on %d/6 training and %d/4 test tools"
        % (label, train_ok, test_ok))
    return train_ok, test_ok


def published_weights():
    with open(os.path.join(REPO, "config", "effort_learner.json")) as f:
        return json.load(f)["performance_weights"]


def stage_eval(out, weights=None, label="authors_w"):
    work = make_workdir(out)
    graphs = load_graphs(work, ALL_TOOLS)
    if weights is None:
        weights = published_weights()
        log("Published performance weights (config/effort_learner.json): %s" % weights)
        rng = np.random.default_rng(0)
        evaluate(graphs, np.ones(len(weights)), "uniform_w")
        evaluate(graphs, rng.uniform(0.1, 10.0, len(weights)), "random_w")
    return evaluate(graphs, weights, label)


def stage_train(out, seed):
    work = make_workdir(out)
    logfile = os.path.join(out, "train_seed%d.log" % seed)
    with open(os.path.join(REPO, "config", "performance_learner.json")) as f:
        cfg = json.load(f)
    cfg["plot_data"] = False
    log("Performance-based max-margin IRL, config %s, seed %d (log: %s)" % (cfg, seed, logfile))
    t0 = time.time()
    g = run_script(work, "performance_preference_learning.py", "perf.json", cfg, logfile, seed)
    obj = g["max_margin_obj"]
    # automated_active_learning() returns the weights but __main__ drops them:
    # read them back from its final print (numpy may wrap them over lines).
    with open(logfile) as f:
        text = f.read()
    tail = text.split("System Converged with weights:", 1)[1].split("Total Active", 1)[0]
    weights = [float(v) for v in tail.replace("[", " ").replace("]", " ").split()]
    log("Learned weights after %d aggregation loop(s), %.0f s: %s"
        % (obj.total_maxmargin_iterations, time.time() - t0, np.round(weights, 4).tolist()))
    return weights


def stage_effort(out, weights, seed):
    work = make_workdir(out)
    logfile = os.path.join(out, "effort_seed%d.log" % seed)
    with open(os.path.join(REPO, "config", "effort_learner.json")) as f:
        cfg = json.load(f)
    cfg["performance_weights"] = [float(v) for v in weights]
    cfg["plot_data"] = False
    g = run_script(work, "effort_preference_learning.py", "effort.json", cfg, logfile, seed)
    obj = g["preference_learner_obj"]
    w = obj.starting_preference_weights
    hits = 0
    for i in range(1, obj.no_of_molds + 1):
        start = int(obj.mold_user_preferred_path[str(i)][0])
        mold = obj.mold_data_dict[str(i)]
        costs = {}
        for r in range(1, mold.no_of_regions + 1):
            c = mold.region_information_dict[chr(ord("a") + r - 1)].region_centroid
            costs[r] = w[0] * c[0] + w[1] * (1 - c[0]) + w[2] * c[1] + w[3] * (1 - c[1])
        best = min(costs, key=costs.get)
        hit = costs[start] <= costs[best] + 1e-9
        hits += hit
        log("  effort: training tool #%d demonstrated start region %d cost %.4f, lowest region %d cost %.4f %s"
            % (i, start, costs[start], best, costs[best], "ok" if hit else "MISS"))
    log("  effort: start-region weights %s; demonstrated start region is lowest cost on %d/%d training tools"
        % (np.round(w, 4).tolist(), hits, obj.no_of_molds))
    return hits, obj.no_of_molds


def main():
    stages = sys.argv[1:] or ["table1", "eval"]
    if "all" in stages:
        stages = ["table1", "eval", "train", "effort"]
    out = os.environ.get("IRL_OUT") or tempfile.mkdtemp(prefix="irl_demo_")
    os.makedirs(out, exist_ok=True)
    seed = int(os.environ.get("IRL_SEED", "0"))
    LOG_FILES.append(os.path.join(out, "demo.log"))
    log("Output folder: %s; stages: %s" % (out, stages))
    verdict, weights = {}, None

    if "table1" in stages:
        verdict["table1 rho within 0.1 of paper for all 4 tool sets"] = stage_table1(out)
    if "eval" in stages:
        tr, te = stage_eval(out)
        verdict["published weights: demo lowest on all 10 tools"] = (tr == 6 and te == 4)
    if "evalw" in stages:
        for n, vec in enumerate(os.environ.get("IRL_WEIGHTS", "").split(";")):
            w = [float(v) for v in vec.split(",")]
            log("Weights #%d: %s" % (n, w))
            tr, te = stage_eval(out, w, "given_w%d" % n)
            verdict["given weights #%d: demo lowest on all 10 tools" % n] = (tr == 6 and te == 4)
    if "train" in stages:
        weights = stage_train(out, seed)
        pub = np.asarray(published_weights(), dtype=float)
        cos = float(np.dot(weights, pub) / (np.linalg.norm(weights) * np.linalg.norm(pub)))
        log("Cosine similarity of learned vs published performance weights: %.4f" % cos)
        tr, te = stage_eval(out, weights, "learned_w")
        verdict["learned weights: demo lowest on all 6 training tools"] = (tr == 6)
        verdict["learned weights: demo lowest on all 4 test tools"] = (te == 4)
    if "effort" in stages:
        hits, n = stage_effort(out, weights if weights is not None else published_weights(), seed)
        verdict["effort: demonstrated start region lowest on all training tools"] = (hits == n)

    for k, v in verdict.items():
        log("check %-62s %s" % (k, "PASS" if v else "FAIL"))
    passed = bool(verdict) and all(verdict.values())
    if not verdict:
        log("no known stage given (table1 eval evalw train effort all)")
    log("RESULT: %s" % ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
