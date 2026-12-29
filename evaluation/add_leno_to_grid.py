"""Add BL_leno to finished Experiment 1 results without rerunning Steps 1-4 or BL_maggi.

For every seed and grid cell, the latest conditions file in <results>/seed<seed>/<cell>/output/ is
read, the Leno et al. (2020) conditions are learned on the same log (baseline_leno.py), and only this
variant is evaluated. The original files are not changed: the Leno conditions are written next to
them as leno_<conditions file>, and the evaluation rows go to <out>/grid_results_seeds.csv together
with the existing rows, so that run_synthetic_grid_seeds.py --summarize-only --results <out> redoes
tables and figure with BL_leno.

Requires LENO_JAR (or --jar). The run can be resumed: finished cells are kept in <out>/leno_rows.csv.

Usage: python evaluation/add_leno_to_grid.py --domain finance [--seeds 2026 ...] [--ar-as-response]
       [--results experimental_results/synthetic/finance] [--out experimental_results/synthetic_leno/finance]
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
sys.path.insert(0, os.path.join(PROJECT_DIR, "evaluation"))
import baseline_leno
import evaluation_measures as em
import normalised_size

CELL = re.compile(r"c(\d+)_d(\d+)_n(\d+)$")


def run_cell(log_path, conditions_path, gt, gt_conditions, args):
    with open(conditions_path, encoding="utf-8") as file:
        data = json.load(file)
    for c in data["constraints"]:  # keep only the constraint definitions
        for key in [k for k in c if k.startswith("activation_conditions") or k.endswith(("_tree_form", "_info"))]:
            del c[key]
    out_path = os.path.join(os.path.dirname(conditions_path), "leno_" + os.path.basename(conditions_path))
    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
    started = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        baseline_leno.add_baseline(log_path, out_path, jar=args.jar, ar_as_response=args.ar_as_response,
                                   timeout=args.timeout, irrelevant=data.get("irrelevant_columns"))
    seconds = time.time() - started
    name = os.path.splitext(os.path.basename(log_path))[0]
    ns = SimpleNamespace(constraint=None, matching="pipeline", save_traces=False, output_dir=".")
    with contextlib.redirect_stdout(io.StringIO()):
        rows = em.evaluate_dataset(name, log_path, out_path, ns, gt, gt_conditions)
    with open(out_path, encoding="utf-8") as file:
        exported = {c["id"]: c for c in json.load(file)["constraints"]}
    domains = normalised_size.domains_of(pd.read_csv(log_path))
    result = []
    for row in rows:
        c = exported[row["constraint"]]
        info = c.get("leno_info", {})
        if row["variant"] == "none":
            # the variant is empty ("no condition"): keep one row so that it is counted
            if c.get(baseline_leno.KEY):
                continue
            row = {**row, "variant": baseline_leno.KEY}
            for key in ("rules", "predicates", "distinct_predicates", "attributes", "size"):
                row[key] = 0
            # no predicate learned: nothing planted is recovered; precision is undefined
            row.update(pred_recall=0.0, pred_f1=0.0, pred_precision=float("nan"))
        elif row["variant"] != baseline_leno.KEY:
            continue
        row["size_tree"] = row.get("size")
        row["size_normalised"] = normalised_size.variant_sizes(c, domains).get(baseline_leno.KEY, float("nan"))
        row["kept_attributes"] = ""
        row["leno_status"] = info.get("status", "")
        row["leno_template"] = info.get("constraint", "")
        row["leno_seconds"] = info.get("seconds", round(seconds, 2))
        result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--domain", required=True, choices=["customs", "healthcare", "finance"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028, 2029, 2030])
    parser.add_argument("--results", help="default: experimental_results/synthetic/<domain>")
    parser.add_argument("--out", help="default: experimental_results/synthetic_leno/<domain>")
    parser.add_argument("--grid-root", help="default: datasets/synthetic/<grid or domain>")
    parser.add_argument("--jar")
    parser.add_argument("--ar-as-response", action="store_true")
    parser.add_argument("--timeout", type=int, default=120, help="seconds per constraint and log")
    args = parser.parse_args()
    folder = "grid" if args.domain == "customs" else args.domain
    results = args.results or os.path.join(PROJECT_DIR, "experimental_results", "synthetic", args.domain)
    out = args.out or os.path.join(PROJECT_DIR, "experimental_results", "synthetic_leno", args.domain)
    grid_root = args.grid_root or os.path.join(PROJECT_DIR, "datasets", "synthetic", folder)
    os.makedirs(out, exist_ok=True)
    rows_path = os.path.join(out, "leno_rows.csv")
    done = pd.read_csv(rows_path) if os.path.exists(rows_path) else pd.DataFrame()
    finished = set(zip(done["seed"], done["cell"])) if len(done) else set()
    for seed in args.seeds:
        for cell_dir in sorted(glob.glob(os.path.join(results, f"seed{seed}", "c*_d*_n*"))):
            cell = os.path.basename(cell_dir)
            if (seed, cell) in finished:
                continue
            c, d, n = map(int, CELL.search(cell).groups())
            files = sorted(f for f in glob.glob(os.path.join(cell_dir, "output", "conditions_*.json")))
            if not files:
                print(f"seed {seed} {cell}: no conditions file", flush=True)
                continue
            data_dir = os.path.join(grid_root, f"seed{seed}", f"c{c}")
            log_path = os.path.join(data_dir, f"event_log_{cell}.csv")
            rows = run_cell(log_path, files[-1], os.path.join(data_dir, f"ground_truth_c{c}.csv"),
                            os.path.join(data_dir, f"ground_truth_conditions_c{c}.json"), args)
            for row in rows:
                row.update(seed=seed, cell=cell, complexity=c, distractors=d, noise=n)
            frame = pd.DataFrame(rows)
            frame.to_csv(rows_path, mode="a", header=not os.path.exists(rows_path), index=False)
            print(f"seed {seed} {cell}: " + "; ".join(f"{r['constraint']} F1={r.get('pred_f1')} "
                                                    f"({r['leno_status']})" for r in rows), flush=True)
    leno = pd.read_csv(rows_path)
    original = pd.read_csv(os.path.join(results, "grid_results_seeds.csv"))
    original = original[original["variant"] != baseline_leno.KEY]
    combined = pd.concat([original, leno[[c for c in original.columns if c in leno.columns]]], ignore_index=True)
    combined.to_csv(os.path.join(out, "grid_results_seeds.csv"), index=False)
    print(f"Written to {out}: run_synthetic_grid_seeds.py --summarize-only --domain {args.domain} --results {out}")


if __name__ == "__main__":
    main()
