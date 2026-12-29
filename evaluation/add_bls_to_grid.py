"""Add BL+S to finished Experiment 1 results without rerunning Steps 1-4 or the other baselines.

BL+S is the unpruned baseline of Maggi et al. (baseline_mpdeclare.py) learned only on the attributes that
Steps 3 and 4 kept for the constraint (kept_attributes). As the learner is that of BL_maggi, comparing both
isolates the attribute selection.

For every seed and grid cell, the latest conditions file in <results>/seed<seed>/<cell>/output/ is read,
BL+S is learned on the same log, and only this variant is evaluated. The original files are not changed:
the BL+S conditions are written next to them as bls_<conditions file>, and the evaluation rows go to
<out>/bls_rows.csv. <out>/grid_results_seeds.csv is then rebuilt from the existing rows and all
*_rows.csv in <out> (e.g., also leno_rows.csv of add_leno_to_grid.py), so that
run_synthetic_grid_seeds.py --summarize-only --results <out> redoes tables and figure with all baselines.

The run can be resumed: finished cells are kept in <out>/bls_rows.csv.

Usage: python evaluation/add_bls_to_grid.py --domain finance [--seeds 2026 ...]
       [--results experimental_results/synthetic/finance] [--out experimental_results/synthetic_baselines/finance]
"""
import argparse
import contextlib
import glob
import io
import json
import os
import re
import sys
from types import SimpleNamespace

import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "evaluation"))
import baseline_mpdeclare
import evaluation_measures as em
import normalised_size

KEY = baseline_mpdeclare.KEY_SHAPLEY
INFO = KEY.replace("activation_conditions_", "") + "_info"
TREE_FORM = KEY.replace("activation_conditions_", "") + "_tree_form"
CELL = re.compile(r"c(\d+)_d(\d+)_n(\d+)$")


def run_cell(log_path, conditions_path, gt, gt_conditions):
    with open(conditions_path, encoding="utf-8") as file:
        data = json.load(file)
    for c in data["constraints"]:  # keep the constraint definitions and kept_attributes only
        for key in [k for k in c if k.startswith("activation_conditions") or k.endswith(("_tree_form", "_info"))]:
            del c[key]
    out_path = os.path.join(os.path.dirname(conditions_path), "bls_" + os.path.basename(conditions_path))
    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
    with contextlib.redirect_stdout(io.StringIO()):
        baseline_mpdeclare.add_shapley_baseline(log_path, out_path, irrelevant=data.get("irrelevant_columns"))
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
        info = c.get(INFO, {})
        if row["variant"] == "none":
            if c.get(KEY) or INFO not in c:
                continue
            # no condition (e.g., too few samples per class): nothing planted is recovered
            row = {**row, "variant": KEY}
            for key in ("rules", "predicates", "distinct_predicates", "attributes", "size"):
                row[key] = 0
            row.update(pred_recall=0.0, pred_f1=0.0, pred_precision=float("nan"))
        elif row["variant"] != KEY:
            continue
        row["size_tree"] = baseline_mpdeclare.condition_size(c.get(TREE_FORM) or c.get(KEY, []))
        row["size_normalised"] = normalised_size.variant_sizes(c, domains).get(KEY, float("nan"))
        kept = c.get("kept_attributes")
        row["kept_attributes"] = "; ".join(kept) if kept else ("none" if kept == [] else "")
        row["bls_status"] = info.get("status", "")
        row["bls_seconds"] = info.get("seconds")
        result.append(row)
    return result


def combine(results, out):
    """Existing rows plus all *_rows.csv in out (one per added variant)."""
    original = pd.read_csv(os.path.join(results, "grid_results_seeds.csv"))
    frames = [original]
    for path in sorted(glob.glob(os.path.join(out, "*_rows.csv"))):
        added = pd.read_csv(path)
        frames[0] = frames[0][~frames[0]["variant"].isin(set(added["variant"]))]
        frames.append(added[[c for c in original.columns if c in added.columns]])
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(os.path.join(out, "grid_results_seeds.csv"), index=False)
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--domain", required=True, choices=["customs", "healthcare", "finance"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028, 2029, 2030])
    parser.add_argument("--results", help="default: experimental_results/synthetic/<domain>")
    parser.add_argument("--out", help="default: experimental_results/synthetic_baselines/<domain>")
    parser.add_argument("--grid-root", help="default: datasets/synthetic/<grid or domain>")
    args = parser.parse_args()
    folder = "grid" if args.domain == "customs" else args.domain
    results = args.results or os.path.join(PROJECT_DIR, "experimental_results", "synthetic", args.domain)
    out = args.out or os.path.join(PROJECT_DIR, "experimental_results", "synthetic_baselines", args.domain)
    grid_root = args.grid_root or os.path.join(PROJECT_DIR, "datasets", "synthetic", folder)
    os.makedirs(out, exist_ok=True)
    rows_path = os.path.join(out, "bls_rows.csv")
    done = pd.read_csv(rows_path) if os.path.exists(rows_path) else pd.DataFrame()
    finished = set(zip(done["seed"], done["cell"])) if len(done) else set()
    for seed in args.seeds:
        for cell_dir in sorted(glob.glob(os.path.join(results, f"seed{seed}", "c*_d*_n*"))):
            cell = os.path.basename(cell_dir)
            if (seed, cell) in finished:
                continue
            c, d, n = map(int, CELL.search(cell).groups())
            files = sorted(glob.glob(os.path.join(cell_dir, "output", "conditions_*.json")))
            if not files:
                print(f"seed {seed} {cell}: no conditions file", flush=True)
                continue
            data_dir = os.path.join(grid_root, f"seed{seed}", f"c{c}")
            rows = run_cell(os.path.join(data_dir, f"event_log_{cell}.csv"), files[-1],
                            os.path.join(data_dir, f"ground_truth_c{c}.csv"),
                            os.path.join(data_dir, f"ground_truth_conditions_c{c}.json"))
            for row in rows:
                row.update(seed=seed, cell=cell, complexity=c, distractors=d, noise=n)
            pd.DataFrame(rows).to_csv(rows_path, mode="a", header=not os.path.exists(rows_path), index=False)
            print(f"seed {seed} {cell}: " + "; ".join(f"{r['constraint']} F1={r.get('pred_f1')} ({r['bls_status']})"
                                                    for r in rows), flush=True)
    combine(results, out)
    print(f"Written to {out}: run_synthetic_grid_seeds.py --summarize-only --domain {args.domain} --results {out}")


if __name__ == "__main__":
    main()
