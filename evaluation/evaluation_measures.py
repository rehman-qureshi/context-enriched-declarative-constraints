"""Evaluate the activation conditions of declarative constraints on an event log.

Every variant of the activation conditions of a constraint (each key of the constraint that starts
with "activation_conditions") is compared with the constraint without activation conditions:

- base cases: cases that contain an activating event (Binary) or all cases (Unary)
- activated:  base cases that fulfil at least one activation condition
- support:    satisfied activated cases / activated cases
- coverage:   activated cases / all cases
- size:       predicates + distinct predicates + activation conditions (rules) + relevant attributes
- reduction:  1 - size of a variant / size of "activation_conditions" (the conditions before reduction)

The constraints JSON file exported by driver.py (output/conditions_<log>_<time>.json)
contains "activation_conditions" and "activation_conditions_reduced" and can be passed directly.

If a ground truth is given (--ground-truth, used automatically for the synthetic dataset), the
activation decided by each variant is compared case by case with the activation decided by the true
activation rules, over the base cases:

- gt_agreement:  base cases where the variant and the true rules decide the same / base cases
- gt_precision:  cases activated by both / cases activated by the variant (low: too broad)
- gt_recall:     cases activated by both / cases activated by the true rules (low: too narrow)
- gt_f1:         harmonic mean of gt_precision and gt_recall

The ground truth is a CSV file with the column case:concept:name and, per constraint, the column
<constraint id>_rules_fired ("none" if the true rules do not activate the constraint), as in
ground_truth_c<k>.csv of the synthetic logs. Unlike support, these measures are not affected by
noise in the log: they show whether the learned conditions are the true ones.

If the true activation rules are given as predicates (--ground-truth-conditions, used automatically
for the synthetic datasets), the distinct predicates of each variant are also compared with the
planted predicates. Predicates are compared by the base cases they select, so that a rule may be
expressed at another level of an attribute hierarchy (e.g., ItemName == 'headset' for
ItemType == 'electronics'). Two attributes are related if they are equal or if one determines the
other in the log (each value of the one occurs with only one value of the other).

- A learned predicate is correct if a planted predicate q on a related attribute exists such that
  the learned predicate selects only cases of q or only cases of not q (categorical), or exactly
  the cases of q or of not q (numeric, i.e., the same threshold).
- A planted predicate q is recovered if a learned predicate on a related attribute selects a
  non-empty subset of the cases of q (categorical), or exactly the cases of q or of not q (numeric).

- pred_precision: correct learned predicates / distinct learned predicates
- pred_recall:    recovered planted predicates / planted predicates
- pred_f1:        harmonic mean of pred_precision and pred_recall

Usage:
    python evaluation/evaluation_measures.py                        (all datasets in DATASETS)
    python evaluation/evaluation_measures.py --dataset BPIC17
    python evaluation/evaluation_measures.py <events_logs_path> <declarative_constraints_path>
    python evaluation/evaluation_measures.py <events_logs_path> <declarative_constraints_path> --ground-truth <file>
        --ground-truth-conditions <file>
"""
import argparse
import json
import operator
import os
import re
import sys
import warnings
from datetime import datetime

import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
from check_conformance import BINARY_TEMPLATES, UNARY_TEMPLATES, format_constraint
from load_data import load_events_logs

CASE = "case:concept:name"
ACTIVITY = "concept:name"
BASELINE = "none"
FULL = "activation_conditions"  # activation conditions before reduction

# Event log and constraints (relative to the datasets folder)
DATASETS = {
    "BPIC19": ("BPIC19/event_log_BPIC19.csv", "BPIC19/constraints_conditions_BPIC19.json"),
    "BPIC17": ("BPIC17/event_log_BPIC17_offer.csv", "BPIC17/constraints_conditions_BPIC17_offer.json"),
    # single taxation log of an earlier version (not used in the paper, not in the repository)
    "synthetic": ("synthetic/event_log_taxation.csv", "synthetic/constraints_conditions_taxation.json"),
    "synthetic_noise05": ("synthetic/event_log_taxation_noise05.csv", "synthetic/constraints_conditions_noise_taxation.json"),
}

# Ground truth of the true activation rules (relative to the datasets folder), used with --dataset
GROUND_TRUTH = {
    "synthetic": "synthetic/ground_truth_taxation.csv",
    "synthetic_noise05": "synthetic/ground_truth_taxation.csv",
}
# True activation rules as predicates (relative to the datasets folder), used with --dataset
GROUND_TRUTH_CONDITIONS = {
    "synthetic": "synthetic/ground_truth_conditions_taxation.json",
    "synthetic_noise05": "synthetic/ground_truth_conditions_taxation.json",
}

OPERATORS = {
    "<=": operator.le, ">=": operator.ge, "==": operator.eq,
    "!=": operator.ne, "<": operator.lt, ">": operator.gt,
}
PREDICATE_PATTERN = re.compile(r"^(?P<field>.+?)\s*(?P<operator><=|>=|==|!=|<|>)\s*(?P<value>.+)$")
#----------------------------------------
def long_path(path):
    """Return an absolute path that also works beyond the 260-character limit of Windows."""
    path = os.path.abspath(path)
    if os.name == "nt" and not path.startswith("\\\\"):
        path = "\\\\?\\" + path
    return path
#----------------------------------------
def load_constraints(file_path):
    with open(long_path(file_path), "r", encoding="utf-8") as file:
        return json.load(file)["constraints"]
#----------------------------------------
def load_log(file_path, fields):
    """Load the event log. From a CSV file, only the columns needed for the evaluation are read."""
    if os.path.splitext(file_path)[1].lower() != ".csv":
        return load_events_logs(file_path)
    # Conditions may refer to `case:Item` as well as to `Item`
    needed = {CASE, ACTIVITY} | fields | {field.removeprefix("case:") for field in fields}
    return pd.read_csv(long_path(file_path), usecols=lambda column: column in needed)
#----------------------------------------
def convert_value(raw_value):
    value = raw_value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1]
    if value in ("True", "False"):
        return value == "True"
    try:
        return float(value) if "." in value else int(value)
    except ValueError:
        return value
#----------------------------------------
def parse_rule(rule):
    """Parse "a <= 1 AND b == 'x'" into a tuple of (field, operator, value) predicates."""
    # Rules copied from the console output may still start with their number, e.g., "1. "
    rule = re.sub(r"^\s*\d+\.\s+", "", rule)
    predicates = []
    for predicate in re.split(r"\s+AND\s+", rule.strip()):
        match = PREDICATE_PATTERN.match(predicate.strip())
        if not match:
            raise ValueError(f"Invalid activation condition: {predicate}")
        predicates.append((match["field"].strip(), match["operator"], convert_value(match["value"])))
    return tuple(predicates)
#----------------------------------------
def parse_rules(conditions):
    """Return the distinct rules (OR) of a variant. Blank rules are ignored."""
    if isinstance(conditions, str):
        conditions = [conditions]
    return list(dict.fromkeys(parse_rule(rule) for rule in conditions if rule.strip()))
#----------------------------------------
def get_variants(constraint):
    """Return the parsed rules of every non-empty activation condition variant of a constraint."""
    variants = {}
    for key, conditions in constraint.items():
        if key.startswith("activation_conditions"):
            rules = parse_rules(conditions)
            if rules:
                variants[key] = rules
    return variants
#----------------------------------------
def match_rules(attributes, rules):
    """Return a boolean Series that tells which cases fulfil at least one rule."""
    cache = {}

    def match_predicate(predicate):
        if predicate not in cache:
            field, symbol, value = predicate
            column = field if field in attributes.columns else field.removeprefix("case:")
            if column not in attributes.columns:
                print(f"  Warning: attribute '{field}' is not in the event log, so its rules never match.")
                cache[predicate] = pd.Series(False, index=attributes.index)
            else:
                # Missing values never match, except for !=
                cache[predicate] = OPERATORS[symbol](attributes[column], value)
        return cache[predicate]

    activated = pd.Series(False, index=attributes.index)
    for rule in rules:
        matches = pd.Series(True, index=attributes.index)
        for predicate in rule:
            matches &= match_predicate(predicate)
        activated |= matches
    return activated
#----------------------------------------
class EventLog:
    """Event log with the data that is shared by all constraints."""

    def __init__(self, df):
        self.df = df
        groups = df.groupby(CASE, sort=False)
        self.traces = groups[ACTIVITY].agg(tuple)
        # Attribute values of the first event of each case (as in check_conformance.py)
        self.case_attributes = df.drop_duplicates(subset=[CASE]).set_index(CASE).drop(columns=ACTIVITY)

    def attributes(self, activation_events=None):
        """Return one row of attributes per base case.

        The values of the first activating event (or of the first event of the case) are used.
        Values missing there are filled with the values of the first event of the case (case_attributes),
        so values recorded only after the activation are not used.
        """
        rows = self.df
        if activation_events is not None:
            rows = rows[rows[ACTIVITY].isin(activation_events)]
        rows = rows.drop_duplicates(subset=[CASE]).set_index(CASE).drop(columns=ACTIVITY)
        return rows.where(rows.notna(), self.case_attributes.reindex(rows.index))
#----------------------------------------
def get_checker(constraint, matching):
    """Return (checker of a trace, activating events or None for unary constraints)."""
    template = constraint["template"]
    if constraint["type"] == "Unary":
        check = UNARY_TEMPLATES[template]
        return (lambda trace: check(trace, constraint["activity"])), None

    config = BINARY_TEMPLATES[template]
    source, target = constraint["source"], constraint["target"]
    counting = matching == "counting" or any(event in source for event in target)
    check = config["check_self_loop"] if counting else config["check"]
    activation_events = source if config["activation"] == "source" else target
    return (lambda trace: check(trace, source, target)), activation_events
#----------------------------------------
def load_ground_truth(file_path):
    """Return a DataFrame indexed by case with one column <constraint id>_rules_fired per constraint."""
    ground_truth = pd.read_csv(long_path(file_path), dtype=str, keep_default_na=False)
    return ground_truth.set_index(CASE)
#----------------------------------------
def true_activation(ground_truth, constraint_id, cases):
    """Return a boolean Series (True: the true rules activate the constraint) for the given cases,
    or None if the ground truth does not cover this constraint or these cases."""
    column = f"{constraint_id}_rules_fired"
    if ground_truth is None or column not in ground_truth.columns:
        return None
    rules_fired = ground_truth[column].reindex(cases.astype(str))
    if rules_fired.isna().any():
        missing = int(rules_fired.isna().sum())
        print(f"Ground truth: {missing} cases of the log are missing in the ground truth, so it is not used.")
        return None
    return pd.Series((rules_fired != "none").to_numpy(), index=cases)
#----------------------------------------
def ground_truth_measures(activated, truth):
    """Case-level agreement, precision and recall of the activation of a variant with the true rules."""
    both = int((activated & truth).sum())
    n_activated, n_true = int(activated.sum()), int(truth.sum())
    precision = both / n_activated if n_activated else float("nan")
    recall = both / n_true if n_true else float("nan")
    # F1 is 0 if precision and recall are 0 (nothing correct), and undefined only if one of them is
    f1 = (2 * precision * recall / (precision + recall) if precision + recall > 0
          else 0.0 if precision == 0 and recall == 0 else float("nan"))
    return {
        "gt_agreement": float((activated == truth).mean()) if len(truth) else float("nan"),
        "gt_precision": precision,
        "gt_recall": recall,
        "gt_f1": f1,
    }
#----------------------------------------
def load_ground_truth_conditions(file_path):
    """Return {constraint id: list of planted predicates (field, operator, value)} without duplicates."""
    with open(long_path(file_path), "r", encoding="utf-8") as file:
        data = json.load(file)["constraints"]
    planted = {}
    for constraint_id, entry in data.items():
        predicates = []
        for rule in entry["rules"].values():
            for predicate in rule:
                value = predicate["value"]
                key = (predicate["attribute"], predicate["operator"], tuple(value) if isinstance(value, list) else value)
                if key not in predicates:
                    predicates.append(key)
        planted[constraint_id] = predicates
    return planted
#----------------------------------------
def attribute_column(attributes, field):
    """Return the column of a field in the attributes, or None (conditions may omit the case: prefix)."""
    for column in (field, field.removeprefix("case:"), "case:" + field):
        if column in attributes.columns:
            return column
    return None
#----------------------------------------
def predicate_cases(attributes, predicate):
    """Return a boolean Series with the base cases that fulfil a predicate (missing values: False)."""
    field, symbol, value = predicate
    column = attribute_column(attributes, field)
    if column is None:
        return pd.Series(False, index=attributes.index)
    values = attributes[column]
    if symbol == "in":
        selected = values.isin(list(value))
    else:
        selected = OPERATORS[symbol](values, value)
    return selected.fillna(False).astype(bool) & values.notna()
#----------------------------------------
def related_attributes(attributes, field_a, field_b, cache):
    """True if the fields are equal or one determines the other (categorical attributes only)."""
    column_a, column_b = attribute_column(attributes, field_a), attribute_column(attributes, field_b)
    if column_a is None or column_b is None:
        return False
    if column_a == column_b:
        return True
    key = tuple(sorted((column_a, column_b)))
    if key not in cache:
        related = False
        if not (pd.api.types.is_numeric_dtype(attributes[column_a]) or pd.api.types.is_numeric_dtype(attributes[column_b])):
            pair = attributes[[column_a, column_b]].dropna()
            for first, second in ((column_a, column_b), (column_b, column_a)):
                # An identifier-like attribute determines everything, so it is not counted as related
                if pair[first].nunique() < len(pair) / 2 and pair.groupby(first)[second].nunique().max() <= 1:
                    related = True
        cache[key] = related
    return cache[key]
#----------------------------------------
def predicate_measures(attributes, rules, planted, cache):
    """Predicate-level precision, recall and F1 of the learned predicates against the planted ones.

    Returns (measures, learned predicates that are not correct, planted predicates that are not recovered).
    """
    learned = list(dict.fromkeys(predicate for rule in rules for predicate in rule))
    planted_cases = {q: predicate_cases(attributes, q) for q in planted}
    known = {q: attributes[attribute_column(attributes, q[0])].notna() if attribute_column(attributes, q[0]) else
             pd.Series(False, index=attributes.index) for q in planted}

    def numeric(field):
        column = attribute_column(attributes, field)
        return column is not None and pd.api.types.is_numeric_dtype(attributes[column])

    correct, recovered = set(), set()
    for p in learned:
        p_cases = predicate_cases(attributes, p)
        if not p_cases.any():
            continue
        for q in planted:
            if not related_attributes(attributes, p[0], q[0], cache):
                continue
            q_cases, q_not = planted_cases[q], known[q] & ~planted_cases[q]
            if numeric(p[0]) or numeric(q[0]):
                same_boundary = p_cases.equals(q_cases) or p_cases.equals(q_not)
                if same_boundary:
                    correct.add(p)
                    recovered.add(q)
            else:
                inside, outside = not (p_cases & ~q_cases).any(), not (p_cases & q_cases).any()
                if inside or outside:
                    correct.add(p)
                if inside:
                    recovered.add(q)
    precision = len(correct) / len(learned) if learned else float("nan")
    recall = len(recovered) / len(planted) if planted else float("nan")
    # F1 is 0 if precision and recall are 0 (nothing correct), and undefined only if one of them is
    f1 = (2 * precision * recall / (precision + recall) if precision + recall > 0
          else 0.0 if precision == 0 and recall == 0 else float("nan"))
    measures = {"pred_precision": precision, "pred_recall": recall, "pred_f1": f1}
    return measures, [p for p in learned if p not in correct], [q for q in planted if q not in recovered]
#----------------------------------------
def format_predicate(predicate):
    field, symbol, value = predicate
    if symbol == "in":
        return f"{field} in {{{', '.join(map(str, value))}}}"
    return f"{field} {symbol} {value!r}" if isinstance(value, str) else f"{field} {symbol} {value}"
#----------------------------------------
def evaluate_constraint(log, constraint, matching, ground_truth=None, planted=None):
    """Return (list of result rows, DataFrame with the outcome of each base case per variant)."""
    check, activation_events = get_checker(constraint, matching)
    attributes = log.attributes(activation_events)
    traces = log.traces.reindex(attributes.index)
    # Many cases share the same sequence of activities, so each sequence is checked only once
    outcome = {trace: bool(check(trace)) for trace in set(traces)}
    satisfied = pd.Series([outcome[trace] for trace in traces], index=traces.index, dtype=bool)

    truth = true_activation(ground_truth, constraint["id"], attributes.index)
    planted = planted.get(constraint["id"]) if planted else None
    dependency_cache, predicate_details = {}, {}

    results = []
    outcomes = pd.DataFrame({"trace": traces.map(" -> ".join)})
    if truth is not None:
        outcomes["true_activation"] = truth
    for variant, rules in {BASELINE: [], **get_variants(constraint)}.items():
        if rules:
            activated = match_rules(attributes, rules)
        else:
            activated = pd.Series(True, index=attributes.index)
        n_activated = int(activated.sum())
        n_satisfied = int((activated & satisfied).sum())
        predicates = [predicate for rule in rules for predicate in rule]
        attributes_used = {field for field, _, _ in predicates}
        size = (len(predicates) + len(set(predicates)) + len(rules) + len(attributes_used)) if rules else float("nan")
        results.append({
            "constraint": constraint["id"],
            "description": format_constraint(constraint),
            "variant": variant,
            "rules": len(rules),
            "predicates": len(predicates),
            "distinct_predicates": len(set(predicates)),
            "attributes": len(attributes_used),
            "size": size,
            "total_cases": len(log.traces),
            "base_cases": len(attributes),
            "activated": n_activated,
            "satisfied": n_satisfied,
            "violated": n_activated - n_satisfied,
            "support": n_satisfied / n_activated if n_activated else float("nan"),
            "coverage": n_activated / len(log.traces) if len(log.traces) else float("nan"),
            **(ground_truth_measures(activated, truth) if truth is not None else {}),
        })
        if planted:
            if rules:
                measures, wrong, missed = predicate_measures(attributes, rules, planted, dependency_cache)
                predicate_details[variant] = (wrong, missed)
            else:
                measures = {"pred_precision": float("nan"), "pred_recall": float("nan"), "pred_f1": float("nan")}
            results[-1].update(measures)
        outcomes[variant] = satisfied.map({True: "Satisfied", False: "Violated"}).where(activated, "Not activated")

    # Reduction ratio of every variant relative to the activation conditions before reduction
    full_size = next((row["size"] for row in results if row["variant"] == FULL), float("nan"))
    for row in results:
        if row["variant"] in (BASELINE, FULL) or not full_size == full_size:  # nan check
            row["reduction"] = float("nan")
        else:
            row["reduction"] = 1 - row["size"] / full_size
    for variant, (wrong, missed) in predicate_details.items():
        if wrong or missed:
            print(f"  {variant}:")
            if wrong:
                print(f"    learned predicates that are not correct ({len(wrong)}): "
                      + "; ".join(format_predicate(p) for p in wrong))
            if missed:
                print(f"    planted predicates that are not recovered ({len(missed)}): "
                      + "; ".join(format_predicate(q) for q in missed))
    return results, outcomes
#----------------------------------------
def evaluate_dataset(name, log_path, constraints_path, args, ground_truth_path=None, ground_truth_conditions_path=None):
    constraints = load_constraints(constraints_path)
    planted = load_ground_truth_conditions(ground_truth_conditions_path) if ground_truth_conditions_path else None
    if args.constraint:
        constraints = [c for c in constraints if c["id"] in args.constraint]
    fields = {
        field
        for constraint in constraints
        for rules in get_variants(constraint).values()
        for rule in rules
        for field, _, _ in rule
    }
    # The planted predicates need their attributes too
    fields |= {field for predicates in (planted or {}).values() for field, _, _ in predicates}
    print(f"\n=== {name} ===")
    if not constraints:
        print("No matching constraints.")
        return []
    log = EventLog(load_log(log_path, fields))
    print(f"Cases: {len(log.traces)}")
    ground_truth = None
    if ground_truth_path:
        ground_truth = load_ground_truth(ground_truth_path)
        print(f"Ground truth: {ground_truth_path}")
    if planted:
        print(f"Ground truth conditions: {ground_truth_conditions_path}")

    results = []
    for constraint in constraints:
        templates = UNARY_TEMPLATES if constraint["type"] == "Unary" else BINARY_TEMPLATES
        if constraint["template"] not in templates:
            print(f"{constraint['id']}: template {constraint['template']} is not supported.")
            continue
        print(f"\n{constraint['id']}. {format_constraint(constraint)}")
        rows, outcomes = evaluate_constraint(log, constraint, args.matching, ground_truth, planted)
        results += [{"dataset": name, **row} for row in rows]
        table = pd.DataFrame(rows).drop(columns=["constraint", "description", "total_cases"])
        print(table.round(4).to_string(index=False))
        if len(rows) == 1:
            print("No activation conditions are given, so only the baseline is reported.")
        if constraint.get("kept_attributes") == []:
            print("No context of applicability was found (no attribute explains the violations), "
                  "so there are no reduced activation conditions.")
        if args.save_traces:
            file_name = f"traces_{name}_{constraint['id']}.csv"
            outcomes.to_csv(long_path(os.path.join(args.output_dir, file_name)))
    return results
#----------------------------------------
def parse_arguments():
    parser = argparse.ArgumentParser(description="Evaluate activation conditions of declarative constraints.")
    parser.add_argument("events_logs_path", nargs="?")
    parser.add_argument("declarative_constraints_path", nargs="?")
    parser.add_argument("--dataset", nargs="+", choices=list(DATASETS), help="datasets to evaluate (default: all)")
    parser.add_argument("--constraint", nargs="+", metavar="ID", help="only evaluate these constraints")
    parser.add_argument("--matching", choices=["pipeline", "counting"], default="pipeline",
                        help="pipeline: same checkers as check_conformance.py (strict unless self-loop); "
                             "counting: each A is matched with at most one B, also without a self-loop")
    parser.add_argument("--save-traces", action="store_true", help="export the outcome of each case as CSV")
    parser.add_argument("--ground-truth", metavar="FILE",
                        help="CSV with the true activation of each case (<constraint id>_rules_fired); "
                             "used automatically for the synthetic dataset with --dataset")
    parser.add_argument("--ground-truth-conditions", metavar="FILE",
                        help="JSON with the true activation rules as predicates; "
                             "used automatically for the synthetic datasets with --dataset")
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()
    if args.events_logs_path and not args.declarative_constraints_path:
        parser.error("provide both <events_logs_path> and <declarative_constraints_path>")
    if args.events_logs_path and args.dataset:
        parser.error("provide either paths or --dataset")
    return args
#----------------------------------------
def main():
    # Ignore warnings related to rustxes when reading XES files
    warnings.filterwarnings("ignore", message=r".*rustxes.*")
    args = parse_arguments()
    os.makedirs(long_path(args.output_dir), exist_ok=True)

    if args.events_logs_path:
        name = os.path.splitext(os.path.basename(args.events_logs_path))[0]
        runs = {name: (args.events_logs_path, args.declarative_constraints_path, args.ground_truth,
                       args.ground_truth_conditions)}
    else:
        runs = {}
        for name in (args.dataset or DATASETS):
            log_path, constraints_path = (os.path.join(PROJECT_DIR, "datasets", path) for path in DATASETS[name])
            ground_truth_path = args.ground_truth
            if ground_truth_path is None and name in GROUND_TRUTH:
                ground_truth_path = os.path.join(PROJECT_DIR, "datasets", GROUND_TRUTH[name])
            conditions_path = args.ground_truth_conditions
            if conditions_path is None and name in GROUND_TRUTH_CONDITIONS:
                conditions_path = os.path.join(PROJECT_DIR, "datasets", GROUND_TRUTH_CONDITIONS[name])
            runs[name] = (log_path, constraints_path, ground_truth_path, conditions_path)

    results = []
    for name, (log_path, constraints_path, ground_truth_path, conditions_path) in runs.items():
        results += evaluate_dataset(name, log_path, constraints_path, args, ground_truth_path, conditions_path)
    if results:
        file_name = f"evaluation_{args.matching}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        pd.DataFrame(results).to_csv(long_path(os.path.join(args.output_dir, file_name)), index=False)
        print(f"\nResults are exported as {os.path.join(args.output_dir, file_name)}.")
#----------------------------------------
if __name__ == "__main__":
    main()
