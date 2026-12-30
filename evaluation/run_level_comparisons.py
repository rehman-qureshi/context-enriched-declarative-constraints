"""Run-level comparisons between variants on the synthetic grid.

A run is one combination of seed x number of predicates x distractor level x
noise level x constraint (360 runs). For each pair of variants and each measure,
counts in how many runs the first variant is better, equal, or worse than the
second one. Used for the run counts reported in Section 5.

Usage:
    python evaluation/run_level_comparisons.py <grid_results_seeds.csv> [--out <csv>]
"""
import argparse
import os

import pandas as pd

RUN_KEYS = ["seed", "complexity", "distractors", "noise", "constraint"]

VARIANT_NAMES = {
    "activation_conditions_mpdeclare_unpruned": "Baseline (unpruned)",
    "activation_conditions_mpdeclare": "Baseline (pruned)",
    "activation_conditions": "Ours w/o reduction",
    "activation_conditions_reduced": "Ours w/ reduction",
}

# (variant, reference): counts are for variant compared with reference
PAIRS = [
    ("activation_conditions_reduced", "activation_conditions"),
    ("activation_conditions_reduced", "activation_conditions_mpdeclare"),
    ("activation_conditions_reduced", "activation_conditions_mpdeclare_unpruned"),
    ("activation_conditions", "activation_conditions_mpdeclare"),
]

MEASURES = ["pred_precision", "pred_recall", "pred_f1", "gt_precision", "gt_recall", "gt_f1",
            "size", "size_tree", "size_normalised"]

# for size measures a smaller value is better
SMALLER_IS_BETTER = {"size", "size_tree", "size_normalised"}


def compare(results, decimals=9):
    rows = []
    for variant, reference in PAIRS:
        a = results[results["variant"] == variant].set_index(RUN_KEYS)
        b = results[results["variant"] == reference].set_index(RUN_KEYS)
        a, b = a.align(b, join="inner", axis=0)
        for measure in MEASURES:
            if measure not in a.columns:
                continue
            valid = a[measure].notna() & b[measure].notna()
            diff = (a.loc[valid, measure] - b.loc[valid, measure]).round(decimals)
            if measure in SMALLER_IS_BETTER:
                diff = -diff
            rows.append({
                "variant": VARIANT_NAMES[variant],
                "reference": VARIANT_NAMES[reference],
                "measure": measure,
                "better": int((diff > 0).sum()),
                "equal": int((diff == 0).sum()),
                "worse": int((diff < 0).sum()),
                "runs": int(valid.sum()),
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", help="grid_results_seeds.csv")
    parser.add_argument("--out", help="output CSV (default: grid_run_comparisons_seeds.csv next to the input)")
    args = parser.parse_args()
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.results)), "grid_run_comparisons_seeds.csv")
    table = compare(pd.read_csv(args.results))
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
