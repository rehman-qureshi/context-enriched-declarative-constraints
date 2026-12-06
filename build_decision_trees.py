# Use this file to build a complete decision tree

# Decision Tree Entropy & Information Gain Computation
# Generalized for datasets with n attributes and Satisfied/Violated outcome labels
# Extended to build full decision tree with recursive branch node calculations
# Added Graphviz visualization

import math
import numpy as np
import pandas as pd
from collections import Counter
from graphviz import Digraph
import html
import os
# -----------------------------
# Calculate Entropy and Information Gain
def entropy(labels):
    """Compute entropy of a list of class labels"""
    total = len(labels)
    if total == 0:
        return 0.0
    counts = Counter(labels)
    ent = 0.0
    for c in counts.values():
        p = c / total
        ent -= p * math.log2(p)
    return ent
# -----------------------------
def information_gain(parent_labels, subsets):
    """Compute information gain given parent labels and subsets"""
    parent_entropy = entropy(parent_labels)
    total = len(parent_labels)
    if total == 0:
        return 0.0
    weighted_entropy = 0.0
    for subset in subsets:
        weighted_entropy += (len(subset) / total) * entropy(subset)
    return parent_entropy - weighted_entropy
# -----------------------------
def best_threshold_positions(values, labels, sorted_vals, tolerance=1e-9):
    """Return the positions i for which splitting between sorted_vals[i] and sorted_vals[i + 1]
    has the highest information gain (up to the tolerance), in ascending order.

    All splits are evaluated at once with cumulative class counts per distinct value.
    """
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    present = ~np.isnan(numeric)
    positions = np.searchsorted(np.asarray(sorted_vals, dtype=float), numeric[present])
    classes = pd.factorize(labels)[0][present]

    counts = np.zeros((len(sorted_vals), classes.max() + 1))
    np.add.at(counts, (positions, classes), 1)
    left = counts.cumsum(axis=0)
    right = left[-1] - left
    left, right = left[:-1], right[:-1]

    def weighted_entropy(class_counts):
        sizes = class_counts.sum(axis=1, keepdims=True)
        p = class_counts / sizes
        return -(class_counts * np.log2(np.where(p > 0, p, 1))).sum(axis=1)

    # The lowest weighted entropy is the highest information gain
    remaining = (weighted_entropy(left) + weighted_entropy(right)) / len(values)
    return np.flatnonzero(remaining <= remaining.min() + tolerance)
# -----------------------------
def integer_thresholds(lower, upper):
    """Return the integer thresholds to evaluate for a split between two neighbouring values.

    Every integer t with lower <= t < upper splits the cases exactly like the midpoint. Among
    these, the roundest one is used (a multiple of 1000, 500, 100, 50, 10, 5, or else any integer),
    because thresholds in business rules are usually round numbers. The step is at most half of
    the lower value, so that the threshold stays close to the data. Only if no integer lies in
    [lower, upper), the two nearest integers are returned; their splits differ slightly from the
    midpoint split and are evaluated with their own information gain.
    """
    for step in (1000, 500, 100, 50, 10, 5, 1):
        if step > 1 and step > abs(lower) / 2:
            continue
        t = math.ceil(lower / step) * step
        if t < upper:
            return [int(t)]
    return [int(math.floor(lower)), int(math.ceil(upper))]
# -----------------------------
# Decision Tree Node Class
# -----------------------------
class Node:
    _node_counter = 0  # Class variable for unique node IDs
    
    def __init__(self, data, attributes, depth=0, max_depth=10, min_samples=5):
        self.attribute = None
        self.threshold = None
        self.children = {}
        self.is_leaf = False
        self.label = None
        self.depth = depth
        self.max_depth = max_depth
        self.min_samples = min_samples
        self.node_id = Node._node_counter  # Unique ID for graphviz
        Node._node_counter += 1

        labels = data.iloc[:, -1].tolist()
        if not labels:
            # Ensure attributes exist even when there is no data for this node
            self.entropy = 0.0
            self.samples = 0
            self.is_leaf = True
            self.label = None
            return

        self.entropy = entropy(labels)
        self.samples = len(labels)

        # Check stopping conditions
        if depth >= max_depth or len(attributes) == 0 or len(set(labels)) == 1 or self.samples < min_samples:
            self.is_leaf = True
            self.label = Counter(labels).most_common(1)[0][0]
            return

        # Find best split
        best_ig = -1
        best_attr = None
        best_thresh = None
        best_subsets = None

        for attr in attributes:
            #if data[attr].dtype == 'object':  # Categorical
            if not pd.api.types.is_numeric_dtype(data[attr]):  # Categorical (works for object and pandas 3 string dtype)
                unique_vals = data[attr].unique()
                subsets = [data[data[attr] == val][data.columns[-1]].tolist() for val in unique_vals]
                if any(len(s) == 0 for s in subsets):
                    continue
                ig = information_gain(labels, subsets)
                if ig > best_ig:
                    best_ig = ig
                    best_attr = attr
                    best_subsets = subsets
                    best_thresh = None
            else:  # Numeric
                #sorted_vals = sorted(data[attr].unique()) # It creates parsing issue on Adrian's machine, so I will use the following instead
                # Use pd.to_numeric to ensure numeric conversion and handle non-numeric values
                #errors="coerce" will convert non-numeric values to NaN, which will be dropped in the next step
                #dropna() will remove NaN values, ensuring that we only consider valid numeric values for threshold calculation
                sorted_vals = sorted(
                   pd.to_numeric(data[attr], errors="coerce").dropna().unique()
                )
                if len(sorted_vals) <= 1:
                    continue
                # Only the thresholds that may have the highest information gain are evaluated exactly
                for i in best_threshold_positions(data[attr], data.iloc[:, -1], sorted_vals):
                    for thresh in integer_thresholds(sorted_vals[i], sorted_vals[i + 1]):
                        left = data[data[attr] <= thresh][data.columns[-1]].tolist()
                        right = data[data[attr] > thresh][data.columns[-1]].tolist()
                        if len(left) == 0 or len(right) == 0:
                            continue
                        ig = information_gain(labels, [left, right])
                        if ig > best_ig:
                            best_ig = ig
                            best_attr = attr
                            best_thresh = thresh
                            best_subsets = [left, right]

        if best_attr is None:
            self.is_leaf = True
            self.label = Counter(labels).most_common(1)[0][0]
            return

        self.attribute = best_attr
        self.threshold = best_thresh

        # Split data and recurse
        remaining_attrs = [a for a in attributes if a != best_attr]
        if best_thresh is None:  # Categorical
            unique_vals = data[best_attr].unique()
            for val, subset_labels in zip(unique_vals, best_subsets):
                subset_data = data[data[best_attr] == val]
                self.children[val] = Node(subset_data, remaining_attrs, depth + 1, max_depth, min_samples)
        else:  # Numeric
            # The threshold is already a natural number (see integer_thresholds)
            left_data = data[data[best_attr] <= best_thresh]
            right_data = data[data[best_attr] > best_thresh]
            self.children['<=' + str(best_thresh)] = Node(left_data, remaining_attrs, depth + 1, max_depth, min_samples)
            self.children['>' + str(best_thresh)] = Node(right_data, remaining_attrs, depth + 1, max_depth, min_samples)

    def print_tree(self, indent=0):
        # If violated then fill with red color, if satisfied then fill with green color
        prefix = "  " * indent
        if self.is_leaf:
            print(f"{prefix}Leaf: {self.label} (samples={self.samples}, entropy={round(self.entropy, 4)})")
        else:
            print(f"{prefix}Node: {self.attribute} (samples={self.samples}, entropy={round(self.entropy, 4)})")
            for key, child in self.children.items():
                print(f"{prefix}  {key}:")
                child.print_tree(indent + 2)

    def build_graphviz(self, dot):
        """Build Graphviz Digraph recursively"""        

        if self.is_leaf: 
            label = f"""<
            <TABLE BORDER="0" CELLBORDER="0" CELLPADDING="2">
            <TR><TD><B>{self.label}</B></TD></TR>
            <TR><TD><B>Entropy: {round(self.entropy, 4)}</B></TD></TR>
            <TR><TD><B>Samples: {self.samples}</B></TD></TR>
            </TABLE>
            >"""

            if self.label == "Satisfied":
                # larger font size and bold for better visibility
                dot.node(str(self.node_id), label=label, style="filled", fillcolor="lightgreen", fontsize="100")
            elif self.label == "Violated":
                dot.node(str(self.node_id), label=label, style="filled", fillcolor="lightcoral", fontsize="100")
            else:
                dot.node(str(self.node_id), label=label, fontsize="100")

        else:
            label = f"""<
            <TABLE BORDER="0" CELLBORDER="0" CELLPADDING="2">
            <TR><TD><B>{self.attribute}</B></TD></TR>
            <TR><TD><B>Entropy: {round(self.entropy, 4)}</B></TD></TR>
            <TR><TD><B>Samples: {self.samples}</B></TD></TR>
            </TABLE>
            >"""
            
            dot.node(str(self.node_id), label=label, fontsize="100")

        
        for edge_label, child in self.children.items():   
            
            # Transform edge label to be more descriptive and visually appealing
            safe_label = html.escape(str(edge_label))  # VERY IMPORTANT
            # If the edge label is None or empty, we can assign a default value to avoid issues in Graphviz rendering
            """if edge_label is None or str(edge_label).strip() == "":
                safe_label = "unknown"
            else:
                safe_label = html.escape(str(edge_label))"""

            edge_label_transform = f'<<B>{safe_label}</B>>'  # note spaces
            dot.edge(str(self.node_id), str(child.node_id), label=edge_label_transform, fontsize="100")
            child.build_graphviz(dot)
#------------------------------
def collect_satisfied_paths(node, path, results):
    if node.is_leaf:
        # Check if the leaf node is labeled "Satisfied" and has more than 10 samples
        #if node.label == "Satisfied" and node.samples>10:
        if node.label == "Satisfied":    
            results.append(list(path))
        return

    for edge_label, child in node.children.items():
        next_path = path + [(node.attribute, edge_label)]
        collect_satisfied_paths(child, next_path, results)
#---------------------------------------------------------
def format_path_as_condition(path):
        conditions = []
        for attribute, edge_label in path:
            #if attribute is None or attribute in ["Cumulative net worth (EUR)","case:Spend classification text","case:Spend area text"]:
            if attribute is None:
                continue

            if str(edge_label).startswith("<="):
                conditions.append(f"{attribute} <= {edge_label[2:]}")
            elif str(edge_label).startswith(">"):
                conditions.append(f"{attribute} > {edge_label[1:]}")
            else:
                value_repr = repr(edge_label) if isinstance(edge_label, str) else str(edge_label)
                conditions.append(f"{attribute} == {value_repr}")

        return " AND ".join(conditions) if conditions else "root"
#------------------------------
# Default stopping rule of the decision trees. It can be changed with "decision_tree" in the constraints JSON file.
#   max_depth:   maximum depth of the tree; as each attribute is tested at most once on a path, a learned
#                condition has at most max_depth predicates
#   min_samples: a node with fewer traces is not split further
DEFAULT_DECISION_TREE = {"max_depth": 6, "min_samples": 10}
#------------------------------
def build_decision_trees_function(constraint_id,prepared_df,discrete_numeric_columns,decision_tree=None):
    
    print("Building decision trees based on event logs and constraints...")
    # Placeholder for decision tree building logic
    attributes = prepared_df.columns[:-1] # All columns except the last one
    labels = prepared_df.iloc[:, -1].tolist()
    print("Total cases:", len(labels))
    print("Class distribution:", Counter(labels))
    print("Root Entropy H(S):", round(entropy(labels), 4))
    # Build Decision Tree
    print("\nBuilding Decision Tree, please wait...")
    settings = {**DEFAULT_DECISION_TREE, **(decision_tree or {})}
    root = Node(prepared_df, attributes, max_depth=int(settings["max_depth"]), min_samples=int(settings["min_samples"]))

    print("\nDecision Tree Structure:")
    root.print_tree()

    # Visualize Decision Tree with Graphviz
    print("\nGenerating Graphviz visualization...")
    dot = Digraph(
        comment="Decision Tree",
        format="svg"  # change to "png" if you prefer
    )
    dot.attr(rankdir="TB", size="100,100") # Set larger size for better readability
    #dot.attr(fontsize="50")  # Adjust font size for better readability

    root.build_graphviz(dot)

    # Export locally as PDF
    # Create output folder if it does not exist
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    filename=f"{constraint_id}-decision-tree"
    filepath=os.path.join(output_dir,filename)
    dot.render(filepath, format="pdf", cleanup=True)
    print(f"Visualization saved as '{filepath}.pdf'")
    
    # Extract the  each unique path from the root node to the leaf node where label is "Satisfied" and then return it as the activation condition
    satisfied_paths = []
    collect_satisfied_paths(root, [], satisfied_paths)

    unique_paths = []
    seen_paths = set()
    for path in satisfied_paths:
        normalized_path = tuple(path)
        if normalized_path not in seen_paths:
            seen_paths.add(normalized_path)
            unique_paths.append(normalized_path)

    activation_conditions = [format_path_as_condition(path) for path in unique_paths]

    # Return the activation conditions for further use in the conformance analysis
    return activation_conditions
#------------------------------------    
