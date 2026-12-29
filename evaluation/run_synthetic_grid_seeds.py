"""Repeat Experiment 1 for several seeds and report mean and standard deviation.

For every seed, the synthetic grid is generated (generate_synthetic_grid.py) into
<grid-root>/seed<seed>/ and evaluated (run_synthetic_grid.py) into <results>/seed<seed>/.
The predicate-level measures are first averaged over the two constraints per seed and grid cell,
and then summarized over the seeds as mean and sample standard deviation.

Outputs in <results>/:
  grid_results_seeds.csv     all evaluation rows with a seed column
  grid_summary_seeds.csv     mean and standard deviation per grid cell and variant (mean of C1 and C2)
  fig_grid_pred_f1_seeds.pdf / .png   predicate-level F1 with error bars (if matplotlib is installed)
  tab_grid_pred_f1_seeds.tex          LaTeX table with mean +- sd per grid cell (F1)
  grid_factors_seeds.csv / tab_grid_factors_seeds.tex   P/R/F1 overall and per factor level

Usage: python evaluation/run_synthetic_grid_seeds.py [--seeds 2026 2027 2028 2029 2030]
       [--domain customs|healthcare|finance] [--grid-root datasets/synthetic/<grid or domain>]
       [--results output/<grid or domain>] [--skip-generation] [--summarize-only]
"""
import argparse
import os
import sys

import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "evaluation"))
from generate_synthetic_grid import generate
import generate_synthetic_domains
from run_synthetic_grid import run_grid
import evaluation_measures as em

# order of the paper: BL_maggi, BL^P_maggi, BL_leno, BL+S, then our variants
# names as in the paper (math text: valid in LaTeX tables and in matplotlib labels)
VARIANTS = {"activation_conditions_mpdeclare_unpruned": "$BL_{maggi}$",
            "activation_conditions_mpdeclare": "$BL^P_{maggi}$",
            "activation_conditions_leno": "$BL_{leno}$",
            "activation_conditions_mpdeclare_shapley": "$BL_{+S}$",
            "activation_conditions": "$Ours_{noRed}$", "activation_conditions_reduced": "$Ours$"}
SHORT = {"activation_conditions_leno": "B-leno", "activation_conditions_mpdeclare_unpruned": "B-unpr.", "activation_conditions_mpdeclare": "B-pr.",
         "activation_conditions_mpdeclare_shapley": "B+S",
         "activation_conditions": "w/o red.", "activation_conditions_reduced": "w/ red."}
MEASURES = ["pred_f1", "pred_precision", "pred_recall", "size", "size_tree", "size_normalised", "reduction", "support"]


def summarize(results):
    """Mean of C1 and C2 per seed and cell, then mean and standard deviation over the seeds."""
    rows = results[results["variant"].isin(VARIANTS)]
    keys = ["complexity", "distractors", "noise", "variant"]
    per_seed = rows.groupby(["seed"] + keys)[MEASURES].mean().reset_index()
    summary = per_seed.groupby(keys)[MEASURES].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index()
    summary["seeds"] = per_seed["seed"].nunique()
    return summary


def plot(results, path):
    """Predicate-level F1 per complexity level and noise, one line per variant (mean over distractor levels
    and both constraints per seed; error bars: standard deviation over seeds)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#9c9c9c",
                         "axes.linewidth": 0.6, "xtick.color": "#555", "ytick.color": "#555", "axes.labelcolor": "#333"})
    style = {"activation_conditions_leno": ("#8a5cc7", "D", "-."),
             "activation_conditions_mpdeclare_unpruned": ("#b5b5b5", "v", ":"),
             "activation_conditions_mpdeclare_shapley": ("#2a9d8f", "P", "--"),
             "activation_conditions_mpdeclare": ("#6e6e6e", "^", "--"),
             "activation_conditions": ("#f47230", "s", "-"),
             "activation_conditions_reduced": ("#257de0", "o", "-")}
    rows = results[results["variant"].isin(VARIANTS)]
    per_seed = rows.groupby(["seed", "variant", "complexity", "noise"])["pred_f1"].mean().reset_index()
    stats = per_seed.groupby(["variant", "complexity", "noise"])["pred_f1"].agg(["mean", "std"]).reset_index()
    variants = [v for v in VARIANTS if v in set(stats.variant)]
    width = 1.6 / max(len(variants), 1)  # spread the variants around each noise level
    offsets = {v: (i - (len(variants) - 1) / 2) * width for i, v in enumerate(variants)}
    levels = sorted(stats["complexity"].unique())
    fig, axes = plt.subplots(1, len(levels), figsize=(7.2, 2.6), sharey=True)
    for ax, k in zip(axes, levels):
        for v in variants:
            color, marker, line = style[v]
            s = stats[(stats.complexity == k) & (stats.variant == v)].sort_values("noise")
            ax.errorbar(s.noise + offsets[v], s["mean"], yerr=s["std"].fillna(0), color=color, marker=marker,
                        linestyle=line, markersize=4, linewidth=1.4, elinewidth=0.8, capsize=1.5,
                        markeredgecolor="white", markeredgewidth=0.6, label=VARIANTS[v])
        ax.set_title(f"{k} predicates", fontsize=8.5, color="#222")
        ax.set_xticks([0, 5, 10, 20])
        ax.set_xlabel("Noise (%)")
        ax.set_ylim(0, 1.08)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Predicate-level F1")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(variants), frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=200)


def latex_table(summary, seeds):
    """LaTeX table: predicate-level F1 per grid cell and variant (mean over seeds)."""
    variants = [v for v in VARIANTS if v in set(summary.variant)]
    distractors = sorted(summary["distractors"].unique())
    n = len(variants)
    max_sd = summary.loc[summary.variant.isin(variants), "pred_f1_std"].max()
    lines = [r"\begin{table}[t]", r"\centering",
             rf"\caption{{Predicate-level F1 per configuration on the synthetic logs (mean of both constraints and "
             rf"{seeds} seeds; standard deviation over seeds $\leq$ {max_sd:.2f}). "
             + "; ".join(f"{SHORT[v]}: {VARIANTS[v]}" for v in variants) + ".}",
             r"\label{tab:synthetic-grid}", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{rr " + " ".join("c" * n for _ in distractors) + "}", r"\toprule",
             "& & " + " & ".join(rf"\multicolumn{{{n}}}{{c}}{{{d} distractors}}" for d in distractors) + r"\\",
             "".join(rf"\cmidrule(lr){{{3 + i * n}-{2 + (i + 1) * n}}}" for i in range(len(distractors))),
             r"Pred. & Noise (\%) & " + " & ".join(SHORT[v] for _ in distractors for v in variants) + r"\\", r"\midrule"]
    levels = sorted(summary["complexity"].unique())
    for k in levels:
        for noise in sorted(summary["noise"].unique()):
            cells = []
            for d in distractors:
                for variant in variants:
                    row = summary[(summary.complexity == k) & (summary.noise == noise) & (summary.distractors == d)
                                  & (summary.variant == variant)].iloc[0]
                    cells.append(f"{row.pred_f1_mean:.2f}")
            lines.append((f"{k}" if noise == 0 else "") + f" & {noise} & " + " & ".join(cells) + r"\\")
        if k != levels[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


FACTORS = [("Distractors", "distractors", ""), ("Noise", "noise", r"\,\%"), ("Predicates", "complexity", "")]
PRF = ["pred_precision", "pred_recall", "pred_f1"]
SIZE = ["size_normalised"]  # normalised size of the activation conditions (see normalised_size.py)


def factor_summary(results):
    """P/R/F1 per variant overall and per level of each factor: mean of C1 and C2 and of all other cells per seed,
    then mean and standard deviation over the seeds."""
    rows = results[results["variant"].isin(VARIANTS)]
    measures = PRF + [m for m in SIZE if m in rows.columns]
    out = []
    for label, column, _ in [("Overall", None, "")] + FACTORS:
        keys = ["seed", "variant"] + ([column] if column else [])
        per_seed = rows.groupby(keys)[measures].mean().reset_index()
        stats = per_seed.groupby(["variant"] + ([column] if column else []))[measures].agg(["mean", "std"])
        stats.columns = [f"{m}_{s}" for m, s in stats.columns]
        stats = stats.reset_index().rename(columns={column: "level"} if column else {})
        stats.insert(0, "factor", label)
        if not column:
            stats.insert(1, "level", "")
        out.append(stats)
    return pd.concat(out, ignore_index=True)


def factor_table(factors, seeds):
    """LaTeX table: one row per variant with overall P/R/F1 and size, and F1 per level of each factor."""
    variants = [v for v in VARIANTS if v in set(factors.variant)]
    max_sd = factors[[f"{m}_std" for m in PRF]].max().max()
    with_size = "size_normalised_mean" in factors.columns
    overall_columns = ["P", "R", "F1"] + (["Size"] if with_size else [])
    n_overall = len(overall_columns)
    groups = [(label, sorted(factors[factors.factor == label].level.unique()), unit) for label, _, unit in FACTORS]
    n_levels = [len(levels) for _, levels, _ in groups]
    header = ["Variant"] + overall_columns + [f"{level}" for _, levels, _ in groups for level in levels]
    spans, start = [], 2 + n_overall
    for (label, levels, unit), n in zip(groups, n_levels):
        spans.append((label + (" (\\%)" if unit else ""), start, start + n - 1))
        start += n
    lines = [r"\begin{table}[t]", r"\centering",
             rf"\caption{{Predicate-level precision (P), recall (R), and F1 on the synthetic logs, overall and F1 per level "
             rf"of each factor (means over both constraints, all other factor levels, and {seeds} seeds; standard "
             rf"deviation over seeds $\leq$ {max_sd:.2f}). F1 is averaged per run."
             + (" Size: normalised size of the activation conditions (see Section~5.3)." if with_size else "") + "}",
             r"\label{tab:synthetic-results}", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{l " + "c" * n_overall + " " + " ".join("c" * n for n in n_levels) + "}", r"\toprule",
             rf"& \multicolumn{{{n_overall}}}{{c}}{{Overall}} & " + " & ".join(rf"\multicolumn{{{b - a + 1}}}{{c}}{{F1 by {lab.lower()}}}"
                                                              for lab, a, b in spans) + r"\\",
             rf"\cmidrule(lr){{2-{1 + n_overall}}}" + "".join(rf"\cmidrule(lr){{{a}-{b}}}" for _, a, b in spans),
             " & ".join(header) + r"\\", r"\midrule"]
    for v in variants:
        overall = factors[(factors.factor == "Overall") & (factors.variant == v)].iloc[0]
        cells = [f"{overall[f'{m}_mean']:.2f}" for m in PRF]
        if with_size:
            cells.append(f"{overall['size_normalised_mean']:.0f}")
        for label, levels, _ in groups:
            part = factors[(factors.factor == label) & (factors.variant == v)].set_index("level")
            cells += [f"{part.loc[level, 'pred_f1_mean']:.2f}" for level in levels]
        lines.append(VARIANTS[v] + " & " + " & ".join(cells) + r"\\")
        if v == [w for w in variants if w not in ("activation_conditions", "activation_conditions_reduced")][-1]:
            # line between the baselines and our variants
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028, 2029, 2030])
    parser.add_argument("--domain", default="customs", choices=["customs"] + sorted(generate_synthetic_domains.DOMAINS),
                        help="customs: generate_synthetic_grid.py; healthcare, finance: generate_synthetic_domains.py")
    parser.add_argument("--grid-root", help="default: datasets/synthetic/grid (customs) or datasets/synthetic/<domain>")
    parser.add_argument("--results", help="default: output/grid (customs) or output/<domain>")
    parser.add_argument("--skip-generation", action="store_true", help="use logs generated before")
    parser.add_argument("--summarize-only", action="store_true",
                        help="only redo tables and figure from <results>/grid_results_seeds.csv")
    args = parser.parse_args()
    folder = "grid" if args.domain == "customs" else args.domain
    args.grid_root = args.grid_root or os.path.join(PROJECT_DIR, "datasets", "synthetic", folder)
    args.results = args.results or os.path.join(PROJECT_DIR, "output", folder)
    results_dir = os.path.abspath(args.results)
    os.makedirs(results_dir, exist_ok=True)
    if args.summarize_only:
        results = pd.read_csv(em.long_path(os.path.join(results_dir, "grid_results_seeds.csv")))
        write_summaries(results, results_dir)
        return

    tables = []
    for seed in args.seeds:
        grid = os.path.join(args.grid_root, f"seed{seed}")
        if not args.skip_generation:
            if args.domain == "customs":
                generate(grid, seed, verbose=False)
            else:
                generate_synthetic_domains.generate(args.domain, grid, seed, verbose=False)
            print(f"seed {seed}: logs generated in {grid}")
        table = run_grid(grid, os.path.join(results_dir, f"seed{seed}"), prefix=f"seed {seed}: ")
        table.insert(0, "seed", seed)
        tables.append(table)
    results = pd.concat(tables, ignore_index=True)
    results.to_csv(em.long_path(os.path.join(results_dir, "grid_results_seeds.csv")), index=False)
    write_summaries(results, results_dir)


def write_summaries(results, results_dir):
    seeds = results["seed"].nunique()
    factors = factor_summary(results)
    factors.to_csv(em.long_path(os.path.join(results_dir, "grid_factors_seeds.csv")), index=False)
    with open(em.long_path(os.path.join(results_dir, "tab_grid_factors_seeds.tex")), "w", encoding="utf-8") as file:
        file.write(factor_table(factors, seeds))
    summary = summarize(results)
    summary.to_csv(em.long_path(os.path.join(results_dir, "grid_summary_seeds.csv")), index=False)
    with open(em.long_path(os.path.join(results_dir, "tab_grid_pred_f1_seeds.tex")), "w", encoding="utf-8") as file:
        file.write(latex_table(summary, seeds))
    try:
        plot(results, os.path.join(results_dir, "fig_grid_pred_f1_seeds"))
    except ImportError:
        print("matplotlib is not installed, so the figure is not drawn.")
    print(f"\nResults of {seeds} seeds are exported to {results_dir}.")


if __name__ == "__main__":
    main()
