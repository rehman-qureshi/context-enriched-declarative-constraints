"""Reproduce the numbers of the running example (Sections 2 to 4 of the paper) with the code of the approach.

The event log of Table 1 (running_example.csv) has 13 cases; Satisfied means that Add Tariff follows
Receive Goods. As in the paper, the example is computed for illustration:
- Step 2: on all 13 traces, without balancing and without the minimum node size, with the item values
  grouped into the goods excluded from the duty relief, L* = {alcohol, tobacco, perfume};
- Step 3: with Item grouped by L* and Amount split at 150 EUR.
With the default settings of the pipeline (balancing, at least ten traces per node, raw item values,
five quantile bins), 13 traces are too few to reproduce these numbers.

Usage (from the repository root): python examples/running_example/running_example.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from build_decision_trees import Node, entropy, information_gain, collect_satisfied_paths, format_path_as_condition
from find_shapley_values import conditional_shapley_with_binning

L_STAR = {"alcohol", "tobacco", "perfume"}

log = pd.read_csv(os.path.join(HERE, "running_example.csv"))
log["Item"] = np.where(log["Item"].isin(L_STAR), "in L*", "not in L*")
print("Step 1: satisfied cases", log.loc[log.Outcome == "Satisfied", "case"].tolist(),
      "| violated cases", log.loc[log.Outcome == "Violated", "case"].tolist())
print(f"H(L_act) = {entropy(log.Outcome.tolist()):.4f}\n")


def ig_categorical(data, attribute):
    return information_gain(data.Outcome.tolist(),
                            [data[data[attribute] == v].Outcome.tolist() for v in data[attribute].unique()])


def ig_threshold(data, attribute, threshold):
    return information_gain(data.Outcome.tolist(),
                            [data[data[attribute] <= threshold].Outcome.tolist(),
                             data[data[attribute] > threshold].Outcome.tolist()])


# Step 2: information gain per node (Table 2)
not_in = log[log.Item == "not in L*"]
low = not_in[not_in.Amount <= 150]
print("Step 2: information gain (Table 2)")
print(f"  Root                      Item {ig_categorical(log, 'Item'):.4f}  Amount {ig_threshold(log, 'Amount', 150):.4f}"
      f"  Carrier {ig_categorical(log, 'Carrier'):.4f}")
print(f"  Item not in L*            Amount {ig_threshold(not_in, 'Amount', 150):.4f}  Carrier {ig_categorical(not_in, 'Carrier'):.4f}")
print(f"  Item not in L*, Amt<=150  Carrier {ig_categorical(low, 'Carrier'):.4f}\n")

data = log[["Item", "Amount", "Carrier", "Outcome"]]
tree = Node(data, ["Item", "Amount", "Carrier"], max_depth=6, min_samples=1)
print("Decision tree of Step 2:")
tree.print_tree()
paths = []
collect_satisfied_paths(tree, [], paths)
print("Paths to satisfied leaves:")
for p in paths:
    print("  ", format_path_as_condition(p))

# Step 3: coalition values and Shapley contributions
shapley_data = pd.DataFrame({"Item": log.Item, "Amount": np.where(log.Amount > 150, "> 150", "<= 150"),
                             "Carrier": log.Carrier, "Outcome": log.Outcome})
print("\nStep 3: coalition values v(S) in bits")
for coalition in (["Item"], ["Amount"], ["Carrier"], ["Item", "Amount"], ["Item", "Carrier"],
                  ["Amount", "Carrier"], ["Item", "Amount", "Carrier"]):
    values, _ = conditional_shapley_with_binning(shapley_data[coalition + ["Outcome"]])
    print(f"  v({{{', '.join(coalition)}}}) = {sum(values.values()):.3f}")
values, h = conditional_shapley_with_binning(shapley_data)
highest = max(values.values())
print("Shapley contributions (share of H(L_act), relative to the highest):")
for attribute, value in values.items():
    print(f"  {attribute:8s} {value:.3f}  {100 * value / h:5.1f}%  {100 * value / highest:5.1f}%")

# Step 4: rebuild the tree without Carrier
reduced = Node(data[["Item", "Amount", "Outcome"]], ["Item", "Amount"], max_depth=6, min_samples=1)
paths = []
collect_satisfied_paths(reduced, [], paths)
print("\nStep 4: activation condition without Carrier")
for p in paths:
    print("  ", format_path_as_condition(p))
