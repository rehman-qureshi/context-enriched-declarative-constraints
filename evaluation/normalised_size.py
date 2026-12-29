"""Size of activation conditions in a normalised form, independent of the notation of the learner.

Decision-tree learners write the same condition differently: ID3 with multiway splits yields one rule per
categorical value (ItemName == 'headset' OR ItemName == 'printer'), whereas CART with binary splits yields
exclusions (ItemType != 'furniture' AND ItemType != 'household'). To compare the size of conditions of
different variants, every condition is rewritten into the same form before its size is counted:

1. Per rule, all predicates on a categorical attribute become one set predicate attr in S, where S is the
   set of values of the attribute's domain (observed in the log) that satisfy them; numeric predicates are
   reduced to the tightest lower and upper bound per attribute.
2. Rules that differ only in the value set of one categorical attribute are merged by uniting the sets,
   repeatedly until no rule can be merged; duplicate rules are removed.
3. A set predicate that contains every value of the domain is removed (it holds for every defined value),
   also after merging.

The size is computed with the formula of evaluation_measures.py on the normalised rules: predicates +
distinct predicates + rules + attributes, where a set predicate counts as one predicate. The rewriting is
only used to count the size; support, coverage, and precision/recall are evaluated on the original rules.

Usage: python evaluation/normalised_size.py <event_log> <conditions.json> [--out sizes.csv]
"""
import argparse
import json
import math
import os
import sys

import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "evaluation"))
import evaluation_measures as em

TREE_FORM = {"activation_conditions_mpdeclare": "mpdeclare_tree_form",
             "activation_conditions_mpdeclare_unpruned": "mpdeclare_unpruned_tree_form",
             "activation_conditions_mpdeclare_shapley": "mpdeclare_shapley_tree_form"}


def text(value):
    """Values compared as text, so that 5, 5.0 and '5' are the same value."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def domains_of(log):
    """Observed values per attribute (as text) of an event log (DataFrame)."""
    return {column: {text(v) for v in log[column].dropna().unique()} for column in log.columns}


def normalise_rule(rule, domains):
    """Return the rule as a dict: categorical attribute -> frozenset of values, numeric attribute -> (low, high)."""
    allowed, bounds = {}, {}
    for field, op, value in rule:
        if op in ("==", "!="):
            domain = domains.get(field, set()) | {text(value)}
            current = allowed.get(field, domain)
            allowed[field] = current & {text(value)} if op == "==" else current - {text(value)}
        else:
            low, high = bounds.get(field, (-math.inf, math.inf))
            if op in (">", ">="):
                low = max(low, value)
            else:
                high = min(high, value)
            bounds[field] = (low, high)
    normalised = {}
    for field, values in allowed.items():
        if values != domains.get(field, set()):  # a set with every value of the domain always holds
            normalised[field] = frozenset(values)
    for field, (low, high) in bounds.items():
        normalised[("bounds", field)] = (low, high)
    return normalised


def merge(rules, domains):
    """Merge rules that differ only in the value set of one categorical attribute, until no merge is possible."""
    rules = list({frozenset(r.items()): r for r in rules}.values())
    changed = True
    while changed:
        changed = False
        fields = {f for r in rules for f in r if not isinstance(f, tuple)}
        for field in sorted(fields, key=str):
            groups, merged = {}, []
            for r in rules:
                if field in r:   # rules with the same remaining predicates can be merged on this field
                    groups.setdefault(frozenset((f, v) for f, v in r.items() if f != field), []).append(r)
                else:
                    merged.append(r)
            for group in groups.values():
                if len(group) > 1:
                    rule = dict(group[0])
                    rule[field] = frozenset().union(*(r[field] for r in group))
                    if rule[field] == domains.get(field):  # all values of the domain: always holds
                        del rule[field]
                    merged.append(rule)
                    changed = True
                else:
                    merged.extend(group)
            rules = list({frozenset(r.items()): r for r in merged}.values())
    return rules


def predicates_of(rule):
    """Predicates of a normalised rule: one per set predicate, one per numeric bound."""
    predicates = []
    for field, value in rule.items():
        if isinstance(field, tuple):
            low, high = value
            if low > -math.inf:
                predicates.append((field[1], ">", low))
            if high < math.inf:
                predicates.append((field[1], "<=", high))
        else:
            predicates.append((field, "in", value))
    return predicates


def normalised_size(conditions, domains):
    """Size of the normalised conditions (nan if there are no rules)."""
    rules = em.parse_rules(conditions)
    if not rules:
        return float("nan")
    normalised = merge([normalise_rule(rule, domains) for rule in rules], domains)
    predicates = [p for rule in normalised for p in predicates_of(rule)]
    if not predicates:  # the condition always holds
        return 0
    return len(predicates) + len(set(predicates)) + len(normalised) + len({p[0] for p in predicates})


def variant_sizes(constraint, domains):
    """Normalised size per variant of a constraint (the tree form is used for the baseline, if stored)."""
    sizes = {}
    for key, conditions in constraint.items():
        if key.startswith("activation_conditions") and conditions:
            conditions = constraint.get(TREE_FORM.get(key), conditions) or conditions
            sizes[key] = normalised_size(conditions, domains)
    return sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("log")
    parser.add_argument("conditions")
    parser.add_argument("--out", help="CSV file (default: print only)")
    args = parser.parse_args()
    log = pd.read_csv(em.long_path(args.log), low_memory=False)
    domains = domains_of(log)
    with open(em.long_path(args.conditions), encoding="utf-8") as file:
        data = json.load(file)
    rows = [{"constraint": c["id"], "variant": variant, "size_normalised": size}
            for c in data["constraints"] for variant, size in variant_sizes(c, domains).items()]
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    if args.out:
        table.to_csv(em.long_path(args.out), index=False)


if __name__ == "__main__":
    main()
