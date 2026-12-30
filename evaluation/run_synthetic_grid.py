"""Run the pipeline and the evaluation on every log of the synthetic grid (Experiment 1).

For every log <grid>/c<k>/event_log_c<k>_d<d>_n<nn>.csv (one seed), the integrated analysis of
check_conformance.py is run (activation conditions with and without reduction), the conditions of the
baselines are added (BL_maggi and BL^P_maggi of baseline_mpdeclare.py, BL+S, and BL_leno of baseline_leno.py
if LENO_JAR is set), and the exported conditions are evaluated with evaluation_measures.py against the
planted conditions of complexity k.
The outputs of each run are written to <results>/c<k>_d<d>_n<nn>/output/, and all evaluation rows are
collected in <results>/grid_results.csv.

Usage: python evaluation/run_synthetic_grid.py [--grid datasets/synthetic/grid/seed2026] [--results output/grid/seed2026]
                                               [--complexity 2 4 6] [--distractors 0 3 6] [--noise 0 5 10 20]
"""
import argparse
import contextlib
import glob
import io
import json
import os
import re
import sys
import time
from types import SimpleNamespace

import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "evaluation"))
from load_data import load_data_function
from check_conformance import check_conformance_function
import evaluation_measures as em
import baseline_mpdeclare
import baseline_leno
import normalised_size

LOG_PATTERN = re.compile(r"event_log_c(?P<c>\d+)_d(?P<d>\d+)_n(?P<n>\d+)\.csv$")


def run_cell(log_path, constraints_path, ground_truth, ground_truth_conditions, cell_dir, baseline=True):
    """Run the integrated analysis and the evaluation for one log; return the evaluation rows."""
    log_path, constraints_path = os.path.abspath(log_path), os.path.abspath(constraints_path)
    os.makedirs(cell_dir, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(cell_dir)  # check_conformance.py writes to ./output
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            logs, constraints, irrelevant, discrete, selection, tree = load_data_function(log_path, constraints_path)
            name = os.path.splitext(os.path.basename(log_path))[0]
            check_conformance_function(logs, constraints, "2", irrelevant, discrete, selection, name, tree)
        conditions_path = sorted(glob.glob(os.path.join("output", f"conditions_{name}_*.json")))[-1]
        if baseline:  # adds the conditions of the data-aware discovery baseline as a further variant
            with contextlib.redirect_stdout(io.StringIO()):
                baseline_mpdeclare.add_baseline(log_path, conditions_path, irrelevant=irrelevant)
                # BL+S: the unpruned baseline on the attributes kept by Steps 3 and 4
                baseline_mpdeclare.add_shapley_baseline(log_path, conditions_path, irrelevant=irrelevant)
            # BL_leno (Leno et al. 2020) only if the jar is given (LENO_JAR); LENO_AR_AS_RESPONSE=1 passes
            # alternate response as response if no case has the activation twice (see baseline_leno.py)
            if os.environ.get("LENO_JAR"):
                with contextlib.redirect_stdout(io.StringIO()):
                    baseline_leno.add_baseline(log_path, conditions_path, irrelevant=irrelevant,
                                               ar_as_response=os.environ.get("LENO_AR_AS_RESPONSE") == "1")
        args = SimpleNamespace(constraint=None, matching="pipeline", save_traces=False, output_dir="output")
        with contextlib.redirect_stdout(io.StringIO()):
            rows = em.evaluate_dataset(name, log_path, conditions_path, args, ground_truth, ground_truth_conditions)
        with open(conditions_path, encoding="utf-8") as file:
            exported = {c["id"]: c for c in json.load(file)["constraints"]}
        domains = normalised_size.domains_of(pd.read_csv(log_path))
        for row in rows:
            c = exported.get(row["constraint"], {})
            kept = c.get("kept_attributes")
            row["kept_attributes"] = "; ".join(kept) if kept else ("none" if kept == [] else "")
            # size in the tree's own form: differs from size only for the baseline (see baseline_mpdeclare.py)
            tree_form = c.get(row["variant"].replace("activation_conditions_", "") + "_tree_form")
            row["size_tree"] = baseline_mpdeclare.condition_size(tree_form) if tree_form is not None else row["size"]
            # size after rewriting all variants into the same notation (see normalised_size.py)
            row["size_normalised"] = normalised_size.variant_sizes(c, domains).get(row["variant"], float("nan"))
        return rows
    finally:
        os.chdir(cwd)


COLUMNS = ["complexity", "distractors", "noise", "constraint", "variant", "rules", "predicates", "distinct_predicates",
           "attributes", "size", "size_tree", "size_normalised", "reduction", "support", "coverage", "pred_precision", "pred_recall", "pred_f1",
           "gt_agreement", "gt_precision", "gt_recall", "gt_f1", "kept_attributes"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--grid", default=os.path.join(PROJECT_DIR, "datasets", "synthetic", "grid", "seed2026"))
    parser.add_argument("--results", default=os.path.join(PROJECT_DIR, "output", "grid", "seed2026"))
    parser.add_argument("--complexity", nargs="+", type=int)
    parser.add_argument("--distractors", nargs="+", type=int)
    parser.add_argument("--noise", nargs="+", type=int)
    parser.add_argument("--no-baseline", action="store_true", help="skip the data-aware discovery baseline")
    args = parser.parse_args()
    table = run_grid(args.grid, args.results, args.complexity, args.distractors, args.noise,
                     baseline=not args.no_baseline)
    path = os.path.join(os.path.abspath(args.results), "grid_results.csv")
    table.to_csv(em.long_path(path), index=False)
    print(f"\nResults of {len(table)} rows are exported as {path}.")


def run_grid(grid, results, complexity=None, distractors=None, noise=None, prefix="", baseline=True):
    """Run all logs of a grid folder; return the evaluation rows as a DataFrame."""
    constraints_path = os.path.join(grid, "constraints_taxation_grid.json")   # customs logs
    if not os.path.exists(constraints_path):
        constraints_path = os.path.join(grid, "constraints_grid.json")         # generate_synthetic_domains.py
    results_dir = os.path.abspath(results)

    all_rows = []
    for log_path in sorted(glob.glob(os.path.join(grid, "c*", "event_log_c*_d*_n*.csv"))):
        m = LOG_PATTERN.search(os.path.basename(log_path))
        c, d, n = int(m["c"]), int(m["d"]), int(m["n"])
        if (complexity and c not in complexity) or (distractors and d not in distractors) or (noise and n not in noise):
            continue
        folder = os.path.dirname(log_path)
        start = time.time()
        rows = run_cell(log_path, constraints_path,
                        os.path.abspath(os.path.join(folder, f"ground_truth_c{c}.csv")),
                        os.path.abspath(os.path.join(folder, f"ground_truth_conditions_c{c}.json")),
                        os.path.join(results_dir, f"c{c}_d{d}_n{n:02d}"), baseline)
        for row in rows:
            row.update(complexity=c, distractors=d, noise=n)
        all_rows += rows
        summary = {r["constraint"]: (r.get("pred_f1"), r["size"]) for r in rows if r["variant"] == "activation_conditions_reduced"}
        print(f"{prefix}c{c} d{d} n{n:02d}: done in {time.time() - start:.1f}s; reduced (pred F1, size): {summary}")

    table = pd.DataFrame(all_rows)
    os.makedirs(results_dir, exist_ok=True)
    return table[[c for c in COLUMNS if c in table.columns]]


if __name__ == "__main__":
    main()
