"""Data-aware discovery baseline: activation conditions as in the MP-Declare discovery of Maggi et al. (BPM 2013).

Maggi, F.M., Dumas, M., Garcia-Banuelos, L., Montali, M.: Discovering data-aware declarative process models
from event logs. In: BPM 2013, LNCS 8094, pp. 81-96. Springer (2013)

For each constraint, the activations are labelled as fulfilled or violated, and a decision tree that
separates fulfillments from violations is learned on the attribute values of the activations. The
activation condition is the disjunction of the paths that lead to a leaf predicting fulfillment.
A condition is only learned if both classes have at least 10 x (number of attributes) samples.

The original paper does not fix the classifier ("decision tree learning", combined with Daikon), so this
reimplementation makes the following choices, which are independent of the approach under evaluation:
- learner: scikit-learn CART with the entropy criterion on all activations (no balancing, no attribute
  selection); categorical attributes are one-hot encoded, so splits are attr == v / attr != v;
- pruning: two variants are produced, both with at least 2 samples per leaf (the default of J48 in Weka):
  "pruned" uses minimal cost-complexity pruning with the strength chosen by stratified 5-fold
  cross-validation (accuracy); "unpruned" grows the tree without pruning, as the original paper
  reports no pruning;
- samples: one per activated trace (the values at the first activating event, completed with the
  first values of the trace), labelled by the outcome of the constraint on the trace, i.e., with the
  same semantics as evaluation_measures.py; in the synthetic logs, every trace has one activation;
- since the constraints are given, the candidate selection (minActivations) and the filter on the
  compliance ratio (minRatio) of the original discovery do not apply.
- numeric splits are written as in J48: x <= a / x > a, where a is the largest observed value on the
  lower side (scikit-learn splits at midpoints, computed in single precision);
- J48 splits a nominal attribute into one branch per value; to obtain the same form, a path that only
  excludes values of a categorical attribute (attr != v, from the one-hot encoding) is expanded into one
  rule attr == w per value w that occurs in its leaf, and per rule, thresholds on the same attribute
  are reduced to the tightest ones. With --no-expansion, the exclusions are kept as attr != v
  predicates (the tree's own form, one rule per leaf), e.g., to report the size of conditions on logs
  with many categorical values; attr == v is still used if all but one value of the domain are excluded.
  The tree's own form is always stored as well (keys mpdeclare_tree_form, mpdeclare_unpruned_tree_form),
  so the size of the conditions can be reported in the same form for all logs (see condition_size).

Usage (standalone): python evaluation/baseline_mpdeclare.py <event_log> <constraints.json> [--out file.json]
                    [--no-expansion] [--shapley]
With --shapley, the input must be a conditions file of the approach, and BL+S is added: the unpruned tree
learned only on the attributes kept by Steps 3 and 4 (key "activation_conditions_mpdeclare_shapley").
The output is the constraints file with the keys "activation_conditions_mpdeclare" (pruned) and
"activation_conditions_mpdeclare_unpruned" per constraint, which evaluation_measures.py evaluates as variants.
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "evaluation"))
import evaluation_measures as em

KEY = "activation_conditions_mpdeclare"                    # pruned tree
KEY_UNPRUNED = "activation_conditions_mpdeclare_unpruned"  # unpruned tree
KEY_SHAPLEY = "activation_conditions_mpdeclare_shapley"    # unpruned tree on the attributes kept by Steps 3 and 4
MIN_PER_ATTRIBUTE = 10    # samples per class and attribute (Maggi et al. 2013)
MIN_SAMPLES_LEAF = 2      # default minimum number of instances per leaf of J48
FOLDS = 5
MAX_ALPHAS = 30           # candidate pruning strengths evaluated by cross-validation
RANDOM_STATE = 42
N_JOBS = -1               # cross-validation folds in parallel threads on all cores (same result, faster);
                          # threads instead of processes, so no worker re-imports pandas (crashes on some Windows setups)


def load_full_log(log_path):
    if os.path.splitext(log_path)[1].lower() != ".csv":
        return em.load_events_logs(log_path)
    return pd.read_csv(em.long_path(log_path))


def training_data(log, constraint, irrelevant, matching="pipeline"):
    """Attribute values per activated trace and whether the trace satisfies the constraint."""
    check, activation_events = em.get_checker(constraint, matching)
    attributes = log.attributes(activation_events)
    traces = log.traces.reindex(attributes.index)
    outcome = {trace: bool(check(trace)) for trace in set(traces)}
    satisfied = np.array([outcome[trace] for trace in traces], dtype=bool)
    features = attributes.drop(columns=[c for c in attributes.columns if c in irrelevant or c in (em.CASE, em.ACTIVITY)])
    features = features.loc[:, features.notna().any()]
    return features, satisfied


def encode(features):
    """Numeric attributes as they are (missing values allowed), categorical attributes one-hot encoded."""
    numeric = [c for c in features.columns if pd.api.types.is_numeric_dtype(features[c])
               and not pd.api.types.is_bool_dtype(features[c])]
    categorical = [c for c in features.columns if c not in numeric]
    columns, meaning = [], []
    for c in numeric:
        columns.append(features[c].astype(float).to_numpy())
        meaning.append((c, None))
    domains = {}
    for c in categorical:
        values = features[c].dropna().astype(str)
        domains[c] = sorted(values.unique())
        as_text = features[c].astype(str).where(features[c].notna(), None)
        for v in domains[c]:
            columns.append((as_text == v).to_numpy(dtype=float))
            meaning.append((c, v))
    X = np.column_stack(columns) if columns else np.empty((len(features), 0))
    observed = {c: np.unique(features[c].dropna().astype(float).to_numpy()) for c in numeric}
    return X, meaning, domains, observed


def j48_threshold(values, threshold):
    """Largest observed value that the split sends to the lower side (scikit-learn compares in float32)."""
    lower = values[values.astype(np.float32) <= np.float32(threshold)]
    return float(lower.max()) if len(lower) else float(threshold)


def fit_tree(X, y, pruned=True):
    """CART (entropy), with cost-complexity pruning chosen by stratified cross-validation if pruned."""
    base = dict(criterion="entropy", min_samples_leaf=MIN_SAMPLES_LEAF, random_state=RANDOM_STATE)
    if not pruned:
        return DecisionTreeClassifier(**base).fit(X, y), 0.0
    path = DecisionTreeClassifier(**base).cost_complexity_pruning_path(X, y)
    alphas = np.unique(path.ccp_alphas[:-1].clip(min=0))  # the last alpha prunes the tree to its root
    if len(alphas) > MAX_ALPHAS:
        alphas = np.unique(np.quantile(alphas, np.linspace(0, 1, MAX_ALPHAS)))
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=RANDOM_STATE)
    with parallel_backend("threading", n_jobs=N_JOBS):
        scores = [cross_val_score(DecisionTreeClassifier(**base, ccp_alpha=a), X, y, cv=folds).mean() for a in alphas]
    best = max(scores)
    alpha = max(a for a, s in zip(alphas, scores) if s >= best - 1e-12)  # simplest tree among the best ones
    return DecisionTreeClassifier(**base, ccp_alpha=alpha).fit(X, y), alpha


def number(x):
    text = f"{x:.10g}"
    return text if ("." in text or "e" in text) else text + ".0"


def simplify(path, domains, leaf_values, expand=True):
    """Rules of one path: tightest thresholds per numeric attribute; a categorical attribute with only
    exclusions becomes attr == w for each remaining value w that occurs in the leaf (J48 nominal split)."""
    lower, upper, equal, excluded, order = {}, {}, {}, {}, []
    for attribute, op, value in path:
        if attribute not in order:
            order.append(attribute)
        if op == ">":
            lower[attribute] = max(lower.get(attribute, -np.inf), value)
        elif op == "<=":
            upper[attribute] = min(upper.get(attribute, np.inf), value)
        elif op == "==":
            equal[attribute] = value
        else:
            excluded.setdefault(attribute, set()).add(value)
    options = []   # per attribute: alternative predicates (more than one only for expanded exclusions)
    for attribute in order:
        if attribute in lower:
            options.append([f"{attribute} > {number(lower[attribute])}"])
        if attribute in upper:
            options.append([f"{attribute} <= {number(upper[attribute])}"])
        if attribute in equal:
            options.append([f"{attribute} == '{equal[attribute]}'"])
        elif attribute in excluded and not expand:
            remaining = [v for v in domains[attribute] if v not in excluded[attribute]]
            if len(remaining) == 1:
                options.append([f"{attribute} == '{remaining[0]}'"])
            else:
                options.append([" AND ".join(f"{attribute} != '{v}'" for v in sorted(excluded[attribute]))])
        elif attribute in excluded:
            remaining = [v for v in domains[attribute] if v not in excluded[attribute] and v in leaf_values[attribute]]
            if remaining:
                options.append([f"{attribute} == '{v}'" for v in remaining])
            else:  # only missing values reach the leaf
                options.append([f"{attribute} != '{v}'" for v in sorted(excluded[attribute])])
                options[-1] = [" AND ".join(options[-1])]
    return [" AND ".join(choice) for choice in itertools.product(*options)]


def extract_rules(tree, X, features, meaning, domains, observed, expand=True):
    """Disjunction of the paths to leaves that predict fulfillment (class True)."""
    t = tree.tree_
    positive = list(tree.classes_).index(True)
    leaf_of = tree.apply(X)
    rules = []

    def walk(node, path):
        if t.children_left[node] == -1:
            if np.argmax(t.value[node][0]) == positive:
                in_leaf = features[leaf_of == node]
                leaf_values = {c: set(in_leaf[c].dropna().astype(str)) for c in domains}
                rules.extend(simplify(path, domains, leaf_values, expand))
            return
        attribute, value = meaning[t.feature[node]]
        threshold = j48_threshold(observed[attribute], t.threshold[node]) if value is None else None
        if value is None:   # numeric: left x <= threshold (missing values follow the learned direction)
            left, right = (attribute, "<=", threshold), (attribute, ">", threshold)
        else:               # one-hot: left 0 (attr != v), right 1 (attr == v)
            left, right = (attribute, "!=", value), (attribute, "==", value)
        walk(t.children_left[node], path + [left])
        walk(t.children_right[node], path + [right])

    walk(0, [])
    return rules


def discover(log, constraint, irrelevant, matching="pipeline", pruned=True, expand=True):
    """Return (activation conditions, info) for one constraint."""
    features, y = training_data(log, constraint, irrelevant, matching)
    info = {"activations": int(len(y)), "fulfilled": int(y.sum()), "attributes": int(features.shape[1])}
    needed = MIN_PER_ATTRIBUTE * features.shape[1]
    if features.shape[1] == 0 or min(y.sum(), (~y).sum()) < needed:
        info["status"] = f"too few samples per class (need {needed})"
        return [], info, []
    X, meaning, domains, observed = encode(features)
    tree, alpha = fit_tree(X, y, pruned)
    info.update(status="ok", ccp_alpha=float(alpha), leaves=int(tree.get_n_leaves()), depth=int(tree.get_depth()))
    rules = list(dict.fromkeys(extract_rules(tree, X, features, meaning, domains, observed, expand)))
    tree_rules = rules if not expand else list(dict.fromkeys(
        extract_rules(tree, X, features, meaning, domains, observed, expand=False)))
    if rules == [""]:   # the root predicts fulfillment: no condition is needed
        rules, tree_rules = [], []
        info["status"] = "tree without split"
    return rules, info, tree_rules


def condition_size(rules):
    """Size as in evaluation_measures.py: predicates + distinct predicates + rules + attributes (nan if none)."""
    parsed = em.parse_rules(rules)
    predicates = [predicate for rule in parsed for predicate in rule]
    if not parsed:
        return float("nan")
    return len(predicates) + len(set(predicates)) + len(parsed) + len({field for field, _, _ in predicates})


def add_baseline(log_path, constraints_path, out_path=None, irrelevant=None, matching="pipeline", verbose=True,
                 expand=True):
    """Add the baseline conditions to a constraints (or conditions) file; return the path written."""
    with open(em.long_path(constraints_path), encoding="utf-8") as file:
        data = json.load(file)
    irrelevant = set(irrelevant if irrelevant is not None else data.get("irrelevant_columns", []))
    log = em.EventLog(load_full_log(log_path))
    for constraint in data["constraints"]:
        templates = em.UNARY_TEMPLATES if constraint["type"] == "Unary" else em.BINARY_TEMPLATES
        if constraint["template"] not in templates:
            continue
        for key, pruned in ((KEY, True), (KEY_UNPRUNED, False)):
            started = time.time()
            rules, info, tree_rules = discover(log, constraint, irrelevant, matching, pruned, expand)
            info["seconds"] = round(time.time() - started, 1)
            constraint[key] = rules
            constraint[key.replace("activation_conditions_", "") + "_tree_form"] = tree_rules
            constraint[key.replace("activation_conditions_", "") + "_info"] = info
            if verbose:
                print(f"{constraint['id']} ({'pruned' if pruned else 'unpruned'}): {len(rules)} rules; {info}", flush=True)
    out_path = out_path or constraints_path
    with open(em.long_path(out_path), "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
    return out_path


def add_shapley_baseline(log_path, conditions_path, out_path=None, irrelevant=None, matching="pipeline",
                         verbose=True, expand=True):
    """Add BL+S to a conditions file of the approach: the unpruned baseline learned only on the attributes
    that Steps 3 and 4 kept for the constraint (kept_attributes). The learner is the same as for BL_maggi,
    so comparing both isolates the attribute selection. Constraints without kept_attributes (not analysed)
    are skipped; if no attribute was kept, there is no condition (status "no attribute kept")."""
    with open(em.long_path(conditions_path), encoding="utf-8") as file:
        data = json.load(file)
    irrelevant = set(irrelevant if irrelevant is not None else data.get("irrelevant_columns", []))
    log = em.EventLog(load_full_log(log_path))
    columns = set(log.df.columns)
    base = KEY_SHAPLEY.replace("activation_conditions_", "")
    for constraint in data["constraints"]:
        templates = em.UNARY_TEMPLATES if constraint["type"] == "Unary" else em.BINARY_TEMPLATES
        kept = constraint.get("kept_attributes")
        if constraint["template"] not in templates or kept is None:
            continue
        started = time.time()
        if not kept:
            rules, info, tree_rules = [], {"status": "no attribute kept"}, []
        else:
            restricted = irrelevant | (columns - set(kept))
            rules, info, tree_rules = discover(log, constraint, restricted, matching, False, expand)
        info.update(seconds=round(time.time() - started, 1), kept_attributes=list(kept))
        constraint[KEY_SHAPLEY], constraint[base + "_tree_form"], constraint[base + "_info"] = rules, tree_rules, info
        if verbose:
            print(f"{constraint['id']} (Shapley attributes): {len(rules)} rules; {info}", flush=True)
    out_path = out_path or conditions_path
    with open(em.long_path(out_path), "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("log")
    parser.add_argument("constraints")
    parser.add_argument("--out", help="output file (default: <constraints>_mpdeclare.json)")
    parser.add_argument("--matching", default="pipeline")
    parser.add_argument("--shapley", action="store_true",
                        help="add BL+S (unpruned tree on the kept_attributes of a conditions file) instead")
    parser.add_argument("--no-expansion", action="store_true",
                        help="keep attr != v exclusions instead of one rule per categorical value")
    args = parser.parse_args()
    if args.shapley:
        out = args.out or os.path.splitext(args.constraints)[0] + "_mpdeclare_shapley.json"
        written = add_shapley_baseline(args.log, args.constraints, out, matching=args.matching,
                                       expand=not args.no_expansion)
        print(f"Written to {written}")
        return
    out = args.out or os.path.splitext(args.constraints)[0] + "_mpdeclare.json"
    print(f"Written to {add_baseline(args.log, args.constraints, out, matching=args.matching, expand=not args.no_expansion)}")


if __name__ == "__main__":
    main()
