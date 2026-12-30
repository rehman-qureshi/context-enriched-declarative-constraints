"""Baseline BL_leno: activation conditions discovered with the tool of Leno et al. (2020).

The tool (DeclareRulesDataEnhancer, Java/Weka) clusters the fulfilments of a constraint by their
payloads, labels violations with the class "-" and learns activation rules (LHS => class) with JRip,
an ordered decision list. This module
  1. exports the log in the tool's CSV format (case, activity, timestamp, payload),
  2. writes the constraints in the tool's notation, e.g. "alternate precedence(A,B)",
  3. runs the jar (not part of this repository: pass --jar or set LENO_JAR),
  4. parses the rule blocks of every constraint, and
  5. maps the rules to activation conditions in the syntax of evaluation_measures.parse_rule.

Mapping (decision-list semantics). A rule i covers the events that satisfy r_i and no earlier rule.
The activation condition is the region classified as a fulfilment cluster (any class other than "-"):
  OR over fulfilment rules i of (r_i AND NOT r_j for every earlier "-" rule j),
  plus, if the default class is a fulfilment cluster, AND over all "-" rules j of NOT r_j.
The result is converted to DNF and simplified (contradictions and subsumed rules removed).
If no "-" rule precedes a fulfilment rule and the default class is "-", this is the OR of the
fulfilment rules' LHS. If every event is classified as fulfilment, the condition is unconditional:
the variant is stored empty with status "no condition".

Payload. Every event carries the attribute values as the evaluation and the other variants see them
(evaluation_measures.EventLog.attributes): the event's own value, else the value of the first event of
the case; values recorded later in the case are not used. Categorical values still missing become "NA"; numeric attributes with missing values are
dropped (the tool cannot parse them). Commas and semicolons in values are replaced (the tool splits
on them).

Usage: python evaluation/baseline_leno.py <log.csv> <constraints.json> [--out FILE] [--jar FILE]
       [--k 2] [--min-node-size 0.05] [--no-pruning] [--no-activations] [--ar-as-response]
"""
import argparse
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluation_measures as em

KEY = "activation_conditions_leno"
TIMESTAMP = "time:timestamp"
# Configuration that performed best in Leno et al. (2020), Sect. 5.2/5.4: activation and target payloads
# clustered, k = 2 (also the tool's README default).
DEFAULT_SETTINGS = {"considerViolations": True, "k": 2, "minNodeSize": 0.05, "pruning": True,
                    "considerActivations": True}
SUPPORTED = {"Response": "response", "ChainResponse": "chain response", "AlternateResponse": "alternate response",
             "Precedence": "precedence", "ChainPrecedence": "chain precedence",
             "AlternatePrecedence": "alternate precedence", "RespondedExistence": "responded existence"}
MAX_RULES = 500
BOOLEAN = set()  # tool names of Boolean columns, filled by export_log
NEGATE = {"==": "!=", "!=": "==", "<=": ">", ">": "<=", ">=": "<", "<": ">="}
RULE_LINE = re.compile(r"^(?P<lhs>.*?)=>\s*(?P<rhs>.*?)\s*\(sup = (?P<sup>[\d.]+), conf = (?P<conf>[\d.]+)")
LEFT_PREDICATE = re.compile(r"^\((?P<attr>.+?) (?P<op><=|>=|!=|=|<|>) (?P<value>.*)\)$")


# ---------------------------------------------------------------- export
def find_jar(jar=None):
    jar = jar or os.environ.get("LENO_JAR")
    if not jar or not os.path.isfile(jar):
        raise FileNotFoundError("DeclareRulesDataEnhancer.jar not found: pass --jar or set LENO_JAR")
    return os.path.abspath(jar)


def tool_name(name):
    """Attribute name without characters that break the tool's rule parsing, e.g., "Net worth (EUR)"."""
    return re.sub(r"\s+", " ", re.sub(r"[()\[\]=<>!&|,;]", " ", name)).strip()


def clean(value):
    return re.sub(r"[,;]", " ", str(value)).strip()


def export_log(df, irrelevant, path):
    """Write the log in the tool's format; return {tool name: column}, numeric tool names, dropped columns."""
    df = df.copy()
    df[TIMESTAMP] = pd.to_datetime(df[TIMESTAMP], utc=True, format="mixed")
    df = df.sort_values([em.CASE, TIMESTAMP], kind="stable")
    keep = [c for c in df.columns if c not in irrelevant and c not in (em.CASE, em.ACTIVITY, TIMESTAMP)]
    # values of the first event of each case (not the first non-null value, which may be recorded later)
    first = df.drop_duplicates(subset=[em.CASE]).set_index(em.CASE)[keep].reindex(df[em.CASE])
    first.index = df.index
    payload = df[keep].where(df[keep].notna(), first)
    names, numeric, dropped = {}, set(), []
    out = pd.DataFrame({"case": df[em.CASE].map(clean), "activity": df[em.ACTIVITY].map(clean),
                        "timestamp": df[TIMESTAMP].dt.strftime("%Y-%m-%dT%H:%M:%S")})
    # the tool parses its own rules by parentheses and operators, so names must not contain them
    stripped = [tool_name(c.removeprefix("case:")) for c in keep]
    for column, short in zip(keep, stripped):
        name = short if stripped.count(short) == 1 else tool_name(column)
        values = payload[column]
        is_numeric = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)
        if is_numeric:
            if values.isna().any():
                dropped.append(column)
                continue
            numeric.add(name)
            out[name] = values.map(lambda v: repr(float(v)) if float(v) != int(v) else str(int(v)))
        else:
            if pd.api.types.is_bool_dtype(values) or set(values.dropna().unique()) <= {True, False}:
                BOOLEAN.add(name)
            out[name] = values.map(lambda v: "NA" if pd.isna(v) else clean(v)).replace("", "NA")
        names[name] = column
    if path:
        out.to_csv(path, index=False)
    return names, numeric, dropped, out


def write_subset(out, activities, path):
    """Write the events of the given activities and the first event of every case.

    For the non-chain templates, the tool compares only the order of activation and target events, so the
    other events do not change which fulfilments and violations it finds (the payloads were filled from the
    whole case before). Every case is kept, because the tool stores the cases in a HashMap: dropping cases
    would change the order in which it reads them, and JRip and the clustering depend on that order."""
    keep = out["activity"].isin([clean(a) for a in activities]) | ~out["case"].duplicated()
    subset = out[keep]
    subset.to_csv(path, index=False)
    return len(subset)


def single_activation(df, activity):
    """True if no case contains the activity more than once."""
    return int((df[em.ACTIVITY] == activity).groupby(df[em.CASE]).sum().max() or 0) <= 1


def constraint_string(constraint, df=None, ar_as_response=False):
    """The constraint in the tool's notation, or (None, reason).

    The tool counts a violation of alternate response only for an activation that is followed by another
    activation before the target (rulesExtractor.extractViolations); an activation never followed by
    the target is not counted. With ar_as_response, alternate response is passed as response if no case
    contains the activation twice: then both templates have the same fulfilments and violations."""
    if constraint.get("type") == "Unary":
        return None, "unsupported template"
    template = SUPPORTED.get(constraint["template"])
    if template is None:
        return None, "unsupported template"
    source, target = constraint.get("source", []), constraint.get("target", [])
    source = source if isinstance(source, list) else [source]
    target = target if isinstance(target, list) else [target]
    if len(source) != 1 or len(target) != 1:
        return None, "activity set (needs relabelling)"
    if ar_as_response and template == "alternate response" and df is not None and single_activation(df, source[0]):
        template = "response"
    return f"{template}({clean(source[0])},{clean(target[0])})", None


def normalise(text):
    return re.sub(r"\s+", "", text).lower()


# ---------------------------------------------------------------- run and parse
def java_executable():
    """LENO_JAVA, else the first java on PATH (as in the shell). On Windows, a bare "java" in subprocess
    may resolve to another installation (e.g., an old one in System32) than the shell's."""
    java = os.environ.get("LENO_JAVA") or shutil.which("java")
    if not java:
        raise FileNotFoundError("java not found: install Java 11 or newer, or set LENO_JAVA")
    return java


def run_tool(jar, csv_path, txt_path, settings, timeout=3600):
    s = settings
    command = [java_executable(), "-jar", jar, csv_path, txt_path, str(s["considerViolations"]).lower(), str(s["k"]),
               str(s["minNodeSize"]), str(s["pruning"]).lower(), str(s["considerActivations"]).lower()]
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout,
                            cwd=os.path.dirname(csv_path))
    if result.returncode != 0:
        raise RuntimeError(f"Leno tool failed ({result.returncode}): {result.stderr[-2000:]}")
    run_tool.last_stderr = "\n".join(l for l in result.stderr.splitlines() if "WARNING" not in l)
    return result.stdout


def parse_output(text):
    """Return {normalised constraint: {"rules": [(lhs string, class)], "default": class, "raw": [...]}}."""
    blocks, current = {}, None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("WARNING", "Picked up")):
            continue
        match = RULE_LINE.match(stripped) if "=>" in stripped else None
        if match and current is not None:
            lhs, rhs = match["lhs"].strip(), match["rhs"].strip()
            current["raw"].append(stripped)
            if lhs:
                current["rules"].append((lhs, rhs))
            else:
                current["default"] = rhs
        elif stripped.startswith(("Average support", "Average confidence", "Average rule length",
                                  "Rules in total", "Total Execution Time")):
            if stripped.startswith("Rules in total"):
                current = None
        elif stripped.startswith("Execution time"):
            pass
        elif "(" in stripped and stripped.endswith(")") and "=>" not in stripped:
            current = {"rules": [], "default": None, "raw": []}
            blocks[normalise(stripped)] = current
    return blocks


def parse_lhs(lhs, names, numeric):
    """'(a = x) and (b <= 3)' -> frozenset of (column, operator, value)."""
    predicates = set()
    for part in re.split(r"\)\s+and\s+\(", lhs.strip()):
        part = "(" + part.strip().lstrip("(").rstrip(")") + ")"
        match = LEFT_PREDICATE.match(part)
        if not match:
            raise ValueError(f"Cannot parse rule condition: {part}")
        name, op, value = match["attr"].strip(), match["op"], match["value"].strip()
        op = "==" if op == "=" else op
        column = names.get(name, name)
        if name in numeric:
            value = float(value)
        elif value in ("True", "False") and name in BOOLEAN:
            value = value == "True"
        predicates.add((column, op, value))
    return frozenset(predicates)


# ---------------------------------------------------------------- Boolean algebra on DNF
def simplify(conjunction):
    """Return the simplified conjunction, or None if it is contradictory."""
    by_attr = {}
    for p in conjunction:
        by_attr.setdefault(p[0], []).append(p)
    result = set()
    for attr, predicates in by_attr.items():
        if all(isinstance(v, float) and not isinstance(v, bool) for _, _, v in predicates):
            lo, lo_strict, hi, hi_strict = None, False, None, False
            for _, op, v in predicates:
                if op in (">", ">="):
                    strict = op == ">"
                    if lo is None or v > lo or (v == lo and strict):
                        lo, lo_strict = v, strict
                elif op in ("<", "<="):
                    strict = op == "<"
                    if hi is None or v < hi or (v == hi and strict):
                        hi, hi_strict = v, strict
                else:
                    result.add((attr, op, v))  # == / != on numbers (not produced by JRip)
            if lo is not None and hi is not None and (lo > hi or (lo == hi and (lo_strict or hi_strict))):
                return None
            if lo is not None:
                result.add((attr, ">" if lo_strict else ">=", lo))
            if hi is not None:
                result.add((attr, "<" if hi_strict else "<=", hi))
        else:
            equal = {v for _, op, v in predicates if op == "=="}
            unequal = {v for _, op, v in predicates if op == "!="}
            if len(equal) > 1 or equal & unequal:
                return None
            result |= {(attr, "==", v) for v in equal} if equal else {(attr, "!=", v) for v in unequal}
    return frozenset(result)


def reduce_dnf(dnf):
    """Simplify every conjunction and drop the subsumed ones (supersets of another conjunction)."""
    terms = {t for t in (simplify(c) for c in dnf) if t is not None}
    if frozenset() in terms:
        return [frozenset()]
    ordered = sorted(terms, key=len)
    kept = []
    for t in ordered:
        if not any(k <= t for k in kept):
            kept.append(t)
    return kept


def conjoin(left, right):
    """DNF AND DNF."""
    return reduce_dnf([a | b for a, b in itertools.product(left, right)])


def negate(conjunction):
    """NOT (p1 AND p2 ...) as DNF."""
    return [frozenset([(a, NEGATE[op], v)]) for a, op, v in conjunction]


def decision_list_to_dnf(rules, default, positive):
    """Region of a decision list classified as positive; rules: [(conjunction, class)].
    Returns (dnf, truncated)."""
    dnf, blocked, truncated = [], [frozenset()], False   # blocked: NOT of the earlier negative rules
    for conjunction, label in rules:
        if positive(label):
            dnf = reduce_dnf(dnf + conjoin(blocked, [conjunction]))
        else:
            blocked = conjoin(blocked, negate(conjunction))
        if len(blocked) > MAX_RULES:
            blocked, truncated = blocked[:MAX_RULES], True
    if default is not None and positive(default):
        dnf = reduce_dnf(dnf + blocked)
    if len(dnf) > MAX_RULES:
        dnf, truncated = dnf[:MAX_RULES], True
    return dnf, truncated


def format_value(value):
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return str(int(value)) if value == int(value) else repr(value)
    return "'" + str(value).replace("'", "") + "'"


def format_rule(conjunction):
    return " AND ".join(f"{a} {op} {format_value(v)}" for a, op, v in sorted(conjunction, key=str))


def to_conditions(block, names, numeric):
    """Map a parsed block to (rule strings, status, info)."""
    rules = [(parse_lhs(lhs, names, numeric), label) for lhs, label in block["rules"]]
    positive = lambda label: label.strip() != "-"
    dnf, truncated = decision_list_to_dnf(rules, block["default"], positive)
    if dnf == [frozenset()]:
        status = "no condition (all activations classified as fulfilment)"
        dnf = []
    elif not dnf:
        status = "no condition (all activations classified as violation)"
    else:
        status = "ok"
    info = {"status": status, "default_class": block["default"], "rules_tool": len(block["rules"]) + 1,
            "violation_rules": sum(not positive(l) for _, l in block["rules"]),
            "default_is_violation": block["default"] is not None and not positive(block["default"]),
            "truncated": truncated}
    return [format_rule(c) for c in dnf], info


# ---------------------------------------------------------------- driver
def add_baseline(log_path, constraints_path, out_path=None, irrelevant=None, jar=None, settings=None,
                 verbose=True, timeout=3600, ar_as_response=False):
    """Add activation_conditions_leno (+ leno_raw, leno_info) to a constraints/conditions file."""
    settings = {**DEFAULT_SETTINGS, **(settings or {})}
    jar = find_jar(jar)
    with open(em.long_path(constraints_path), encoding="utf-8") as file:
        data = json.load(file)
    irrelevant = set(irrelevant if irrelevant is not None else data.get("irrelevant_columns", []))
    df = pd.read_csv(em.long_path(log_path)) if log_path.lower().endswith(".csv") else em.load_events_logs(log_path)
    with tempfile.TemporaryDirectory() as tmp:
        names, numeric, dropped, exported = export_log(df, irrelevant, None)
        strings = {}
        for constraint in data["constraints"]:
            text, reason = constraint_string(constraint, df, ar_as_response)
            if text is None:
                constraint[KEY] = []
                constraint["leno_info"] = {"status": reason}
            else:
                strings[constraint["id"]] = text
        # one call per constraint, so that a call that does not finish only loses its own constraint
        outputs, seconds, failed, errors = {}, {}, {}, {}
        for cid, text in strings.items():
            constraint = next(c for c in data["constraints"] if c["id"] == cid)
            csv_path = os.path.join(tmp, f"log_{cid}.csv")
            if text.startswith("chain"):
                exported.to_csv(csv_path, index=False)
            else:
                acts = [a for key in ("source", "target") for a in
                        (constraint[key] if isinstance(constraint[key], list) else [constraint[key]])]
                write_subset(exported, acts, csv_path)
            txt_path = os.path.join(tmp, f"constraint_{cid}.txt")
            with open(txt_path, "w", encoding="utf-8") as file:
                file.write(text)
            started = time.time()
            try:
                outputs[cid] = run_tool(jar, csv_path, txt_path, settings, timeout)
                errors[cid] = getattr(run_tool, "last_stderr", "")
            except subprocess.TimeoutExpired:
                failed[cid] = f"timeout (> {timeout} s)"
            except RuntimeError as error:
                failed[cid] = f"tool error: {str(error)[:200]}"
            seconds[cid] = round(time.time() - started, 2)
    for constraint in data["constraints"]:
        cid = constraint["id"]
        if cid not in strings:
            continue
        if cid in failed:
            constraint[KEY], constraint["leno_raw"] = [], []
            constraint["leno_info"] = {"status": failed[cid], "settings": settings, "seconds": seconds[cid],
                                       "constraint": strings[cid]}
            if verbose:
                print(f"{cid}: {failed[cid]}", flush=True)
            continue
        block = parse_output(outputs[cid]).get(normalise(strings[cid]))
        if block is None:
            constraint[KEY], constraint["leno_raw"] = [], []
            constraint["leno_info"] = {"status": "no output (no activations?)", "constraint": strings[cid]}
            continue
        if block["default"] is None:  # the tool printed the constraint but no rules: it failed internally
            constraint[KEY], constraint["leno_raw"] = [], []
            constraint["leno_info"] = {"status": "tool error (no rules printed)", "settings": settings,
                                       "seconds": seconds[cid], "constraint": strings[cid],
                                       "stderr": errors.get(cid, "")[-1000:]}
            if verbose:
                print(f"{cid}: tool error (no rules printed)", flush=True)
            continue
        rules, info = to_conditions(block, names, numeric)
        info.update(settings=settings, seconds=seconds[cid], dropped_columns=dropped, constraint=strings[cid])
        constraint[KEY], constraint["leno_raw"], constraint["leno_info"] = rules, block["raw"], info
        if verbose:
            print(f"{cid}: {len(rules)} rules; {info['status']}", flush=True)
    out_path = out_path or constraints_path
    with open(em.long_path(out_path), "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("log")
    parser.add_argument("constraints")
    parser.add_argument("--out", help="output file (default: <constraints>_leno.json)")
    parser.add_argument("--jar", help="DeclareRulesDataEnhancer.jar (default: $LENO_JAR)")
    parser.add_argument("--k", type=int, default=DEFAULT_SETTINGS["k"])
    parser.add_argument("--min-node-size", type=float, default=DEFAULT_SETTINGS["minNodeSize"])
    parser.add_argument("--no-pruning", action="store_true")
    parser.add_argument("--no-activations", action="store_true", help="cluster on the target payload only")
    parser.add_argument("--ar-as-response", action="store_true",
                        help="pass alternate response as response if no case has the activation twice")
    args = parser.parse_args()
    settings = {"k": args.k, "minNodeSize": args.min_node_size, "pruning": not args.no_pruning,
                "considerActivations": not args.no_activations}
    out = args.out or os.path.splitext(args.constraints)[0] + "_leno.json"
    written = add_baseline(args.log, args.constraints, out, jar=args.jar, settings=settings,
                           ar_as_response=args.ar_as_response)
    print(f"Written to {written}")


if __name__ == "__main__":
    main()
