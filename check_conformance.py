
import csv
import json
import os
from datetime import datetime
import pandas as pd
from collections import defaultdict
from find_shapley_values import conditional_shapley_with_binning
from build_decision_trees import build_decision_trees_function, DEFAULT_DECISION_TREE
from drop_irrelevant_attributes import drop_irrelevant_columns_hardcoded
import numpy as np
#---------------------------------------------
def has_alternate_precedence(events, A_list, B_list):
    """Return True if the trace satisfies AlternatePrecedence(A,B).

    Alternate Precedence means:
    - Every occurrence of an event in B_list must be preceded by at least an event in A_list.
    - Between two consecutive B events there must be at least one A event.

    This implementation treats traces with no B events as not satisfying the constraint,
    because this script classifies cases with first event but no second event as False.
    """
    last_relevant = None
    has_b = False

    for e in events:
        if e in A_list:
            last_relevant = "A"
        elif e in B_list:
            has_b = True
            # B must be preceded by an A, and the last relevant event must be A
            if last_relevant != "A":
                return False
            last_relevant = "B"

    return has_b
#---------------------------------------------
def has_alternate_response(events, A_list, B_list):
    """Return True if the trace satisfies AlternateResponse(A,B).

    Alternate Response means:
    - Every occurrence of an event in A_list must eventually be followed by an event in B_list.
    - Between two consecutive A events there must be at least one B event.

    A_list and B_list are assumed to be disjoint (no self-loop).
    Traces with no A events (no activation) are treated as not satisfying the
    constraint, analogous to has_alternate_precedence.
    """
    has_a = False
    pending_a = False  # True while the latest A is still waiting for a B

    for e in events:
        if e in A_list:
            has_a = True
            # A second A occurred before the previous A was answered by a B
            if pending_a:
                return False
            pending_a = True
        elif e in B_list:
            pending_a = False

    # The last A must also have been followed by a B
    return has_a and not pending_a
#---------------------------------------------
def has_alternate_precedence_self_loop(events, A_list, B_list):
    """
    Modified Alternate Precedence

    - At least one activity from B_list must occur.
    - Every B must be preceded by one previously unmatched A.
    """

    available_A = 0
    seen_B = False

    for e in events:

        if e in B_list:
            seen_B = True

            if available_A == 0:
                return False

            available_A -= 1

        if e in A_list:
            available_A += 1

    return seen_B
#------------------------------------------------------
def has_alternate_precedence_self_loop_and_vacous_satisfication(events, A_list, B_list):
    """
    Modified Alternate Precedence with vacuous satisfaction = all.

    Rule:
    - If no B occurs, the constraint is vacuously satisfied.
    - If a B occurs, it must be preceded by one previously unmatched A.
    - Each A can match at most one B.
    """

    available_A = 0

    for e in events:

        # B requires a previously unmatched A
        if e in B_list:
            if available_A == 0:
                return False

            available_A -= 1

        # A becomes available for a future B
        if e in A_list:
            available_A += 1

    return True
#-------------------------------------------------
def has_at_most_one(events, A_list):
    """Return True if the trace satisfies AtMostOne(A).

    At Most One means:
    - For every event type listed in A_list, there can be at most one occurrence in the trace.
    """
    for a in A_list:
        if events.count(a) > 1:
            return False
    return True
# -----------------------------
def has_at_least_one(events, A_list):
    """Return True if the trace satisfies AtLeastOne(A).

    At Least One means:
    - For every event type listed in A_list, there must be at least one occurrence in the trace.
    """
    for a in A_list:
        if a not in events:
            return False
    return True
#-------------------------------------------------------------
def has_end(events, A_list):
    """Return True if the trace satisfies End(A).

    End means:
    - The last event in the trace must be an event in A_list.
    """
    return events[-1] in A_list if events else False
#---------------------------------------------
# Display activation conditions for better readability 
def build_format_activation_conditions(conditions):
    tree = lambda: defaultdict(tree)
    root = tree()

    for condition in conditions:
        parts = condition.split(" AND ")
        node = root

        for part in parts:
            node = node[part]

    return root
#---------------------------------------------
def to_roman(num):
    values = [
        (1000, "m"), (900, "cm"), (500, "d"), (400, "cd"),
        (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
        (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")
    ]

    result = ""
    for value, symbol in values:
        while num >= value:
            result += symbol
            num -= value

    return result
#---------------------------------------------
def print_format_activation_conditions(node, level=0):
    for idx, (key, child) in enumerate(node.items(), start=1):
        indent = "    " * level

        if level == 0:
            print(f"\n{key}")
        else:
            print(f"{indent}{to_roman(idx)}. {key}")

        print_format_activation_conditions(child, level + 1) 
#---------------------------------------------
def format_activation_conditions(node, level=0, lines=None):
    if lines is None:
        lines = []

    for idx, (key, child) in enumerate(node.items(), start=1):
        indent = "    " * level

        if level == 0:
            lines.append(f"{key}")
        else:
            lines.append(f"{indent}{to_roman(idx)}. {key}")

        format_activation_conditions(child, level + 1, lines)

    return lines

#----------------------------------------------
def first_non_null_per_case(df, case_col="case:concept:name"):
    """Return one row per case, taking the first non-null value for each column."""
    if df.empty or case_col not in df.columns:
        return df

    # first() skips missing values
    result = df.groupby(case_col, sort=False, as_index=False).first()
    return result.where(result.notna(), np.nan).infer_objects()
#---------------------------------------------
def has_alternate_response_self_loop(events, A_list, B_list):
    """
    Modified Alternate Response (mirror image of has_alternate_precedence_self_loop)

    - At least one activity from A_list must occur.
    - Every A must be followed by one previously unmatched B.
    """
    return has_alternate_precedence_self_loop(events[::-1], A_list=B_list, B_list=A_list)
#---------------------------------------------
# Supported binary templates:
# - activation:      which side activates the constraint ("source" = A, "target" = B)
# - check:           checker when A and B are disjoint
# - check_self_loop: checker when A and B share at least one activity
BINARY_TEMPLATES = {
    "AlternatePrecedence": {
        "activation": "target",
        "check": has_alternate_precedence,
        "check_self_loop": has_alternate_precedence_self_loop,
        "violation": "B occurs without proper A",
    },
    "AlternateResponse": {
        "activation": "source",
        "check": has_alternate_response,
        "check_self_loop": has_alternate_response_self_loop,
        "violation": "A occurs without proper B",
    },
}
#---------------------------------------------
def classify_binary_cases(df, constraint, traces=None):
    """Return (activated, satisfying, violating) case ids for a binary constraint."""
    template = constraint["template"]
    config = BINARY_TEMPLATES[template]
    first_events = constraint["source"]
    second_events = constraint["target"]

    grouped = traces
    if grouped is None:
        grouped = df.groupby("case:concept:name")["concept:name"].agg(list)

    # The constraint is activated by B for AlternatePrecedence and by A for AlternateResponse
    if config["activation"] == "source":
        activation_events, activation_label = first_events, "A (first event)"
    else:
        activation_events, activation_label = second_events, "B (second event)"
    activated = grouped[grouped.apply(lambda x: any(e in x for e in activation_events))].index

    # Self-loop: an activity occurs in both the source and the target
    self_loop = any(e in first_events for e in second_events)
    check = config["check_self_loop"] if self_loop else config["check"]
    satisfying = grouped[grouped.apply(lambda x: check(x, A_list=first_events, B_list=second_events))].index
    violating = activated.difference(satisfying)

    print("Total cases:", len(grouped))
    print(f"Cases with {activation_label}:", len(activated))
    print(f"Cases satisfying {template}:", len(satisfying))
    print(f"Cases violating {template} ({config['violation']}):", len(violating))
    return activated, satisfying, violating
#---------------------------------------------
def build_binary_case_dataframe(df, constraint, activated, satisfying):
    """Return one row per activated case, with its attributes and Outcome as last column."""
    first_events = constraint["source"]
    second_events = constraint["target"]

    df = df[df["case:concept:name"].isin(activated)].copy()
    df["Outcome"] = np.where(df["case:concept:name"].isin(satisfying), "Satisfied", "Violated")

    # One representative row per case to capture the case-level attributes
    df_case_attributes = df.drop_duplicates(subset=["case:concept:name"], keep="first")
    # First occurrence of A in each case
    df_source_attributes = df[df["concept:name"].isin(first_events)].drop_duplicates(subset=["case:concept:name"], keep="first")

    if BINARY_TEMPLATES[constraint["template"]]["activation"] == "source":
        # AlternateResponse: use the activating event A and fill its missing values from the
        # case-level row. Attributes of B are deliberately not used: B occurs after A, and its
        # presence would reveal the outcome (data leakage).
        source = df_source_attributes.set_index("case:concept:name")
        case = df_case_attributes.set_index("case:concept:name")
        result = source.where(source.notna(), case.reindex(source.index))
        return result.reset_index()[df.columns]

    # AlternatePrecedence: combine case-level, A and B attributes
    # First occurrence of B in each case
    df_target_attributes = df[df["concept:name"].isin(second_events)].drop_duplicates(subset=["case:concept:name"], keep="first")

    # Merge the three DataFrames
    result = df_target_attributes.merge(
        df_source_attributes,
        on="case:concept:name",
        how="outer",
        suffixes=("_second", "_first")
    )

    result = result.merge(
        df_case_attributes,
        on="case:concept:name",
        how="left"
    )

    # Find all logical attribute names
    base_attributes = set()

    for col in result.columns:
        if col == "case:concept:name":
            continue
        elif col.endswith("_second"):
            base_attributes.add(col[:-7])      # remove "_second"
        elif col.endswith("_first"):
            base_attributes.add(col[:-6])      # remove "_first"
        else:
            base_attributes.add(col)

    # Create one final column for each attribute
    for attr in base_attributes:
        second_col = f"{attr}_second"
        first_col = f"{attr}_first"

        # Ensure the case-level column exists
        if attr not in result.columns:
            result[attr] = None

        # Priority: case_attributes > source_attributes (_first) > target_attributes (_second):
        # the case-level value is kept, and only missing values are filled, first from A, then from B
        if first_col in result.columns:
            #result[attr] = result[first_col].combine_first(result[attr])
            result[attr] = result[attr].fillna(result[first_col])

        if second_col in result.columns:
            #result[attr] = result[second_col].combine_first(result[attr])
            result[attr] = result[attr].fillna(result[second_col])

    # Remove temporary event-specific columns
    cols_to_drop = [
        col for col in result.columns
        if col.endswith("_first") or col.endswith("_second")
    ]

    return result.drop(columns=cols_to_drop)
#---------------------------------------------
# Supported unary templates and their checkers
UNARY_TEMPLATES = {
    "AtMostOne": has_at_most_one,
    "AtLeastOne": has_at_least_one,
    "End": has_end,
}
# Constraints with at least this support are skipped in the integrated analysis
SUPPORT_THRESHOLD = 0.98
# Default rule to select the attributes that are kept for the reduced activation conditions.
# It can be changed with "attribute_selection" in the constraints JSON file.
#   method "relative":   keep attributes with a contribution >= threshold % of the top contribution
#   method "cumulative": keep the top attributes until they cover threshold % of the explained information
#   method "absolute":   keep attributes with a contribution >= threshold % of the outcome entropy
#   min_explained:       if all attributes together explain less than this share (%) of the outcome
#                        entropy, no context of applicability is found and no reduced condition is built
DEFAULT_ATTRIBUTE_SELECTION = {"method": "relative", "threshold": 5.0, "min_explained": 2.0}
#---------------------------------------------
def classify_unary_cases(df, constraint, traces=None):
    """Return (all, satisfying, violating) case ids for a unary constraint."""
    template = constraint["template"]
    check = UNARY_TEMPLATES[template]
    if traces is None:
        traces = df.groupby("case:concept:name")["concept:name"].agg(list)

    satisfied = traces.apply(lambda x: check(x, A_list=constraint["activity"])).astype(bool)
    satisfying, violating = traces[satisfied].index, traces[~satisfied].index

    print("Total cases:", len(traces))
    print(f"Cases satisfying {template}:", len(satisfying))
    print(f"Cases violating {template}:", len(violating))
    return traces.index, satisfying, violating
#---------------------------------------------
def build_unary_case_dataframe(df, constraint, satisfying, fill_missing):
    """Return one row per case with its attributes and Outcome as last column.

    fill_missing only affects End: use the first non-null value of each attribute per case
    instead of the values of the first event.
    """
    if constraint["template"] == "End":
        result = first_non_null_per_case(df) if fill_missing else df.drop_duplicates(subset=["case:concept:name"])
        result = result.copy()
    else:
        # First row of each case in which one of the activities occurs
        result = df[df["concept:name"].isin(constraint["activity"])].drop_duplicates(subset=["case:concept:name"]).copy()
    result["Outcome"] = np.where(result["case:concept:name"].isin(satisfying), "Satisfied", "Violated")
    return result
#---------------------------------------------
def report_shapley_values(df, violation_rate):
    """Print the Shapley values and return the contribution (in %) of each feature.

    The contribution of a feature is its Shapley value divided by the entropy of the outcome:
    the share of the uncertainty about Satisfied/Violated that the feature explains.
    """
    shap_values, outcome_entropy = conditional_shapley_with_binning(df)
    # Sort the Shapley contributions in descending order for better readability
    shap_values = dict(sorted(shap_values.items(), key=lambda item: item[1], reverse=True))

    print("\nConditional Shapley values (information in bits about Satisfied/Violated):")
    print(f"Violation rate: {round(violation_rate,4)}")
    print(f"Entropy of the outcome: {round(outcome_entropy,4)} bits")
    print(f"Explained by all features together: {round(sum(shap_values.values()),4)} bits")
    contribution_dict = {}
    for f, v in shap_values.items():
        contribution = (v/outcome_entropy)*100 if outcome_entropy != 0 else 0.0  # Avoid division by zero
        print(f"{f}: {round(v,4)}, contribution: {round(contribution,2)}%")
        contribution_dict[f] = round(contribution,2)
    return contribution_dict
#---------------------------------------------
def long_path(path):
    """Return an absolute path that also works beyond the 260-character limit of Windows."""
    path = os.path.abspath(path)
    if os.name == "nt" and not path.startswith("\\\\"):
        path = "\\\\?\\" + path
    return path
#---------------------------------------------
def select_attributes(contributions, attribute_selection=None):
    """Select the attributes kept for the reduced activation conditions.

    contributions: Shapley contribution (% of the outcome entropy) per attribute.
    Returns (kept attributes ordered by contribution, share of the outcome entropy explained by all
    attributes together). An empty list means that no context of applicability was found.
    """
    settings = {**DEFAULT_ATTRIBUTE_SELECTION, **(attribute_selection or {})}
    method, threshold = settings["method"], float(settings["threshold"])
    ranked = sorted(((f, c) for f, c in contributions.items() if c > 0), key=lambda x: x[1], reverse=True)
    explained = sum(c for _, c in ranked)
    if not ranked or explained < float(settings["min_explained"]):
        return [], explained

    if method == "relative":
        cut = threshold / 100 * ranked[0][1]
        kept = [f for f, c in ranked if c >= cut]
    elif method == "cumulative":
        kept, covered = [], 0.0
        for f, c in ranked:
            kept.append(f)
            covered += c
            if covered >= threshold / 100 * explained:
                break
    elif method == "absolute":
        kept = [f for f, c in ranked if c >= threshold]
    else:
        raise ValueError(f"Unknown attribute selection method: {method}")
    return kept, explained
#---------------------------------------------
def balance_cases(df, interactive):
    """Return an equal number of satisfied and violated cases, or None if a class is empty.

    The larger class is reduced to the size of the smaller one: usually the satisfied cases are sampled
    (as the support of most constraints is high); if violated cases are the majority, they are sampled.
    """
    df_violated = df[df["Outcome"] == "Violated"]
    df_satisfied = df[df["Outcome"] == "Satisfied"]
    n = len(df_violated)

    print("\nNow we are building the decision tree")
    print("Dataframe shape before balancing:", df.shape)
    print("Number of cases with Outcome = Violated:", n)
    print("Number of cases with Outcome = Satisfied:", len(df_satisfied))

    # Check if there are enough cases to build a decision tree
    if n == 0 or len(df_satisfied) == 0:
        print("Not enough cases to build a decision tree. Skipping decision tree building.")
        return None

    if len(df_satisfied) > n:
        choice = "1"
        if interactive:
            while True:
                print("\nHow would you like to sample the 'Satisfied' cases to balance the dataset?")
                print("1. Random sample of 'Satisfied' cases equal to the number of 'Violated' cases:")
                print("2. Sample from beginning of 'Satisfied' cases equal to the number of 'Violated' cases:")
                print("3. Sample from end of 'Satisfied' cases equal to the number of 'Violated' cases:")
                choice = input("Enter your choice (1-3): ")
                if choice in ["1", "2", "3"]:
                    break
                print("Invalid choice. Please try again.")
        else:
            print("Random sample is selected for integrated analysis, so we will sample an equal number of 'Satisfied' cases to match the number of 'Violated' cases.")

        if choice == "1":
            df_satisfied = df_satisfied.sample(n=n, random_state=42)
        elif choice == "2":
            df_satisfied = df_satisfied.head(n)
        else:
            df_satisfied = df_satisfied.tail(n)

    elif n > len(df_satisfied):
        # Violated cases are the majority: sample as many of them as there are satisfied cases
        print("Violated cases are the majority, so we sample an equal number of 'Violated' cases to match the number of 'Satisfied' cases.")
        df_violated = df_violated.sample(n=len(df_satisfied), random_state=42)

    prepared_df = pd.concat([df_violated, df_satisfied])
    print("Dataframe shape after balancing:", prepared_df.shape)
    return prepared_df
#---------------------------------------------
def analyze_constraint(event_logs, traces, constraint, irrelevant_columns, discrete_numeric_columns, integrated, attribute_selection=None,
                       decision_tree=None):
    """Analyze one constraint.

    Returns a dictionary with the support, Shapley contributions, activation conditions, kept
    attributes, and reduced activation conditions, or None if the constraint was skipped.

    The reduced activation conditions are learned by a second decision tree on the same balanced
    cases, restricted to the attributes selected from the Shapley contributions.
    """
    template = constraint["template"]
    binary = constraint.get("type") == "Binary"
    templates = BINARY_TEMPLATES if binary else UNARY_TEMPLATES

    if binary:
        print(f"Source activities: {constraint['source']}")
        print(f"Target activities: {constraint['target']}")
    else:
        print(f"Activity: {constraint['activity']}")

    if template not in templates:
        print(f"{'Binary' if binary else 'Unary'} template {template} is not supported. Supported templates: {', '.join(templates)}")
        return None

    classify = classify_binary_cases if binary else classify_unary_cases
    activated, satisfying, violating = classify(event_logs, constraint, traces)
    if len(activated) == 0:
        print(f"Constraint {constraint['id']} is never activated. Skipping the analysis.")
        return None

    support = len(satisfying) / len(activated)
    if integrated:
        print(f"Support for constraint {constraint['id']} - {template}: {round(support,4)}")
        if support >= SUPPORT_THRESHOLD:
            print(f"Skipping Shapley value calculation and decision tree building for constraint {constraint['id']} - {template} due to Support >= {SUPPORT_THRESHOLD}.")
            return None
    elif template == "AtLeastOne":
        # Only the counts are reported for AtLeastOne when a single constraint is analyzed
        return None

    # One row per case with its attributes and the Outcome column
    if binary:
        df = build_binary_case_dataframe(event_logs, constraint, activated, satisfying)
    else:
        df = build_unary_case_dataframe(event_logs, constraint, satisfying, fill_missing=not integrated)
    print("Dataframe shape:", df.shape)
    df = drop_irrelevant_columns_hardcoded(df, irrelevant_columns)

    result = {"conformance_rate": support, "shapley_contributions": {}, "activation_conditions": [],
              "kept_attributes": None, "explained_share": None, "reduced_activation_conditions": []}
    # Shapley values are not computed for End when a single constraint is analyzed
    if integrated or template != "End":
        # Violation rate among the activated cases
        result["shapley_contributions"] = report_shapley_values(df, len(violating) / len(activated))
        kept, explained = select_attributes(result["shapley_contributions"], attribute_selection)
        result["kept_attributes"], result["explained_share"] = kept, round(explained, 2)
        print_kept_attributes(constraint['id'], kept, explained)

    prepared_df = balance_cases(df, interactive=not integrated)
    if prepared_df is not None:
        result["activation_conditions"] = build_decision_trees_function(constraint['id'], prepared_df, discrete_numeric_columns, decision_tree)
        kept = result["kept_attributes"]
        if kept:
            features = [c for c in prepared_df.columns if c != "Outcome"]
            if set(kept) == set(features):
                # All attributes are kept, so the reduced tree equals the full tree
                result["reduced_activation_conditions"] = result["activation_conditions"]
            else:
                # Same balanced cases, restricted to the kept attributes (the outcome stays the last column)
                reduced_df = prepared_df[[c for c in features if c in kept] + ["Outcome"]]
                result["reduced_activation_conditions"] = build_decision_trees_function(
                    f"{constraint['id']}-reduced", reduced_df, discrete_numeric_columns, decision_tree)
        if not integrated:
            print_activation_conditions(constraint['id'], result["activation_conditions"])
            if kept is not None:
                print_activation_conditions(constraint['id'], result["reduced_activation_conditions"], reduced=True)
    return result
#---------------------------------------------
def print_activation_conditions(constraint_id, activation_conditions, reduced=False):
    label = "Reduced activation conditions" if reduced else "Activation conditions"
    if activation_conditions:
        print(f"\n{label} for constraint {constraint_id} ({len(activation_conditions)}):")
        for idx, condition in enumerate(activation_conditions, start=1):
            print(f"{idx}. {condition}")
    else:
        print(f"\nNo {label.lower()} found for constraint {constraint_id}.")
#---------------------------------------------
def print_kept_attributes(constraint_id, kept, explained):
    if kept:
        print(f"\nAttributes kept for the reduced activation conditions of {constraint_id}: {', '.join(kept)}")
    else:
        print(f"\nAll attributes together explain only {round(explained,2)}% of the outcome of {constraint_id}: "
              "no context of applicability is found, so the violations are treated as genuine deviations "
              "and no reduced activation conditions are built.")
#---------------------------------------------
def format_constraint(constraint):
    if constraint.get("type") == "Binary":
        return f"{constraint['template']}({{{', '.join(constraint['source'])}}}, {{{', '.join(constraint['target'])}}})"
    return f"{constraint['template']}({{{', '.join(constraint['activity'])}}})"
#---------------------------------------------
def report_integrated_results(constraints, conformance_results, irrelevant_columns=None,
                              discrete_numeric_columns=None, attribute_selection=None, log_name=None, decision_tree=None):
    """Print the results, ranked from the lowest to the highest support, and export them as CSV.

    The activation conditions are also exported as a constraints JSON file that can be passed to
    evaluation/evaluation_measures.py.
    """
    constraints_by_id = {c["id"]: c for c in constraints}
    ranked_constraints = sorted(conformance_results.items(), key=lambda x: x[1]['conformance_rate'])

    print("Constraints ranked from lowest to highest Support:")
    for constraint_id, result in ranked_constraints:
        # \033[1m {variable} \033[0m is used to make the text bold in the terminal output
        print(f"{constraint_id}. {format_constraint(constraints_by_id[constraint_id])}: \033[1m{round(result['conformance_rate'],4)}\033[0m")
        print_activation_conditions(constraint_id, result["activation_conditions"])
        print(f"\nShapley contributions (share of outcome entropy) for constraint {constraint_id}:")
        for f, contribution in result["shapley_contributions"].items():
            print(f"  {f}: {round(contribution,2)}%")
        if result["kept_attributes"] is not None:
            print_kept_attributes(constraint_id, result["kept_attributes"], result["explained_share"])
            if result["kept_attributes"]:
                print_activation_conditions(constraint_id, result["reduced_activation_conditions"], reduced=True)

    if not ranked_constraints:
        print(f"No constraint has Support less than {SUPPORT_THRESHOLD}, so no report is exported.")
        return

    # Store the integrated experience as csv file for further analysis
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"integrated_{timestamp}.csv"
    with open(long_path(os.path.join(output_dir, filename)), mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Constraint ID', 'Constraint', 'Support', 'Count (Activation Conditions)','Activation Conditions',
                         'Shapley Contributions (Share of Outcome Entropy)', 'Explained by All Attributes (%)',
                         'Kept Attributes', 'Count (Reduced Activation Conditions)', 'Reduced Activation Conditions'])
        for constraint_id, result in ranked_constraints:
            conditions = result["activation_conditions"]
            reduced = result["reduced_activation_conditions"]
            kept = result["kept_attributes"]
            writer.writerow([
                constraint_id,
                format_constraint(constraints_by_id[constraint_id]) + " ",
                round(result['conformance_rate'],4),
                len(conditions),
                "; ".join(f"{idx}. {condition}\n" for idx, condition in enumerate(conditions, start=1)),
                "; ".join(f"{f}: {round(contribution,2)}%" for f, contribution in result["shapley_contributions"].items()),
                result["explained_share"],
                "; ".join(kept) if kept else "none (no context of applicability found)",
                len(reduced),
                "; ".join(f"{idx}. {condition}\n" for idx, condition in enumerate(reduced, start=1))
            ])
        writer.writerow([])  # Add an empty row for better readability
        writer.writerow([f'Note: Only constraints with Support less than {SUPPORT_THRESHOLD} are included in this report.'])
        settings = {**DEFAULT_ATTRIBUTE_SELECTION, **(attribute_selection or {})}
        writer.writerow([f'Attribute selection for the reduced activation conditions: {settings}'])
        writer.writerow([f'Decision trees: {({**DEFAULT_DECISION_TREE, **(decision_tree or {})})}'])
    print(f"Integrated analysis experience is exported as {filename}.")

    # Constraints with their activation conditions, in the format of the input constraints file
    exported = []
    for constraint in constraints:
        entry = dict(constraint)
        result = conformance_results.get(constraint["id"])
        if result is not None:
            entry["activation_conditions"] = result["activation_conditions"]
            entry["activation_conditions_reduced"] = result["reduced_activation_conditions"]
            entry["kept_attributes"] = result["kept_attributes"]
            entry["shapley_contributions"] = result["shapley_contributions"]
            entry["support"] = round(result["conformance_rate"], 4)
        exported.append(entry)
    json_name = f"conditions_{log_name + '_' if log_name else ''}{timestamp}.json"
    with open(long_path(os.path.join(output_dir, json_name)), "w", encoding="utf-8") as file:
        json.dump({
            "constraints": exported,
            "irrelevant_columns": irrelevant_columns or [],
            "discrete_numeric_columns": discrete_numeric_columns or [],
            "attribute_selection": {**DEFAULT_ATTRIBUTE_SELECTION, **(attribute_selection or {})},
            "decision_tree": {**DEFAULT_DECISION_TREE, **(decision_tree or {})},
        }, file, indent=2, ensure_ascii=False)
    print(f"Activation conditions are exported as {json_name} (input for evaluation/evaluation_measures.py).")
#--------------------------------------------
def check_conformance_function(event_logs, constraints, selected_option, irrelevant_columns,discrete_numeric_columns, attribute_selection=None, log_name=None,
                               decision_tree=None):

    # Selected_option is either '1' for a particular constraint analysis or '2' for integrated analysis of all constraints
    if selected_option not in ('1', '2'):
        print("Wrong option selected.") # Not possible to reach here because of the input validation in driver.py
        return

    # Sequence of activities per case, shared by all constraints
    traces = event_logs.groupby("case:concept:name")["concept:name"].agg(list)

    if selected_option == '1':
        # constraints is a single constraint dictionary when selected_option is '1'
        constraint = constraints
        print(f"Analyzing constraint: {constraint['id']} - {constraint['template']}")
        analyze_constraint(event_logs, traces, constraint, irrelevant_columns, discrete_numeric_columns, integrated=False,
                           attribute_selection=attribute_selection, decision_tree=decision_tree)
        return

    print("\nIntegrated analysis experience on the most promising constraints is started.")
    print(f"If Support is less than {SUPPORT_THRESHOLD}, we will proceed to calculate Shapley values and build decision trees for that constraint, otherwise we will skip it.")
    conformance_results = {}
    for constraint in constraints:
        print(f"\nStarting analysis for constraint: {constraint['id']} - {constraint['template']}")
        result = analyze_constraint(event_logs, traces, constraint, irrelevant_columns, discrete_numeric_columns, integrated=True,
                                    attribute_selection=attribute_selection, decision_tree=decision_tree)
        if result is not None:
            conformance_results[constraint["id"]] = result
    print("\nIntegrated analysis experience of most promising constraints is completed.")
    report_integrated_results(constraints, conformance_results, irrelevant_columns, discrete_numeric_columns,
                              attribute_selection, log_name, decision_tree)
