"""Generate the synthetic customs taxation logs for Experiment 1 (recovery of the context of applicability).

The grid varies three difficulty factors:
- complexity: number of distinct predicates in the planted activation condition of each constraint (2, 4, 6)
- distractors: number of attributes that play no role in any planted condition (0, 3, 6); they are sampled
  independently of the attributes of the planted conditions, so they correlate with the outcome only by chance
- noise: share of traces per constraint whose outcome is flipped at random (0, 5, 10, 20 %)

For each complexity level, one noise-free base log of 1000 traces is generated. The distractor and noise
variants are derived from it, so that the logs of one complexity level differ only in the varied factor.
Noise is nested (the 5 % noisy traces are also noisy at 10 % and 20 %).

Attributes: all attributes are case attributes (one value per trace, written as case:<name> on every
event), except RiskLevel, an event attribute of Conduct Risk Assessment (written as RiskLevel on that
event only). The activation conditions of C2 depend on it, so that the approach has to use the attribute
values of the activating event.

Constraints (both AlternateResponse):
  C1: Receive Goods -> Add Tariff (followed by Receive Payment)
  C2: Conduct Risk Assessment -> Inspect Goods
For each constraint, exactly 500 traces are activated by the planted condition, and every rule of the
planted condition is the only rule that applies in at least 15 traces.

Output (per complexity level k in {2, 4, 6}, folder <out>/c<k>/; default <out> = datasets/synthetic/grid/seed<seed>):
  event_log_c<k>_d<d>_n<nn>.csv        event log (one row per event)
  ground_truth_c<k>.csv                rules fired per case and noise per level (case-level ground truth)
  ground_truth_conditions_c<k>.json    planted predicates (predicate-level ground truth)
and <out>/constraints_taxation_grid.json (constraints and irrelevant columns, same for all logs).

Usage: python evaluation/generate_synthetic_grid.py [--seed 2026] [--out datasets/synthetic/grid/seed2026]
To repeat the experiment for several seeds, use evaluation/run_synthetic_grid_seeds.py.
"""
import argparse
import copy
import csv
import datetime as dt
import json
import os
import random
import string
from collections import Counter

N, HALF, MIN_ALONE = 1000, 500, 15
COMPLEXITY_LEVELS = (2, 4, 6)
DISTRACTOR_LEVELS = (0, 3, 6)
NOISE_LEVELS = (0, 5, 10, 20)

RD, RG, AT, RP, CRA, IG, REL = ("Receive Declaration", "Receive Goods", "Add Tariff",
    "Receive Payment", "Conduct Risk Assessment", "Inspect Goods", "Release Goods")
# Event attributes: {attribute: activity that records it}; all other attributes are case attributes
EVENT_ATTRIBUTES = {"RiskLevel": CRA}
EXCISE = ["alcohol", "tobacco", "perfume", "wine", "cigarettes"]
TEXTILE = ["t-shirt", "jacket", "scarf"]
ELECTRONICS = ["presenter", "printer", "calculator", "headset", "smartphone", "laptop"]
# item: type, unit value range (EUR), qty private, qty business, unit gross kg, typical non-EU origins
CAT = {
 "coffee-table": ("furniture", (40, 400), (1, 1), (5, 40), 12.0, ["China", "Vietnam", "Turkey", "Indonesia"]),
 "chair": ("furniture", (30, 250), (1, 4), (10, 80), 6.0, ["China", "Vietnam", "Turkey"]),
 "desk": ("furniture", (80, 600), (1, 1), (5, 30), 25.0, ["China", "Vietnam", "Turkey"]),
 "bookshelf": ("furniture", (50, 350), (1, 2), (5, 40), 20.0, ["China", "Vietnam", "Indonesia"]),
 "dustbin": ("household", (8, 60), (1, 3), (20, 200), 1.5, ["China", "Turkey"]),
 "kettle": ("household", (15, 90), (1, 2), (20, 150), 1.3, ["China", "Turkey"]),
 "presenter": ("electronics", (15, 90), (1, 2), (10, 100), 0.15, ["China", "Taiwan", "Japan"]),
 "printer": ("electronics", (60, 450), (1, 1), (2, 20), 8.0, ["China", "Japan", "Vietnam"]),
 "calculator": ("electronics", (8, 60), (1, 3), (20, 200), 0.2, ["China", "Japan"]),
 "headset": ("electronics", (15, 300), (1, 2), (10, 100), 0.35, ["China", "United States", "Vietnam"]),
 "smartphone": ("electronics", (120, 1300), (1, 1), (5, 50), 0.4, ["China", "Vietnam", "United States", "India"]),
 "laptop": ("electronics", (300, 2200), (1, 1), (2, 20), 2.5, ["China", "Taiwan", "United States", "Japan"]),
 "t-shirt": ("textile", (4, 35), (1, 6), (50, 500), 0.2, ["Bangladesh", "China", "India", "Turkey"]),
 "jacket": ("textile", (35, 280), (1, 2), (10, 100), 1.0, ["China", "Vietnam", "Turkey"]),
 "scarf": ("textile", (8, 90), (1, 3), (20, 200), 0.15, ["India", "China", "Turkey"]),
 "perfume": ("cosmetics", (30, 180), (1, 3), (10, 100), 0.4, ["Switzerland", "United Kingdom", "United States", "United Arab Emirates"]),
 "cigarettes": ("tobacco", (35, 70), (1, 4), (50, 500), 0.3, ["Turkey", "Switzerland", "United Kingdom", "Ukraine"]),
 "tobacco": ("tobacco", (8, 25), (1, 8), (100, 800), 0.06, ["Turkey", "Switzerland", "United Kingdom"]),
 "alcohol": ("beverages", (15, 120), (1, 6), (60, 600), 1.3, ["United Kingdom", "United States", "Japan"]),
 "wine": ("beverages", (8, 60), (1, 6), (60, 600), 1.3, ["Chile", "United States", "Australia", "South Africa", "Switzerland"]),
}
# Non-EU origins with a trade agreement under which a tariff preference can be claimed
PREFERENCE_ORIGINS = {"United Kingdom", "Turkey", "Switzerland", "Japan", "Vietnam", "Chile", "South Africa", "Ukraine"}
ISO = {"Germany": "DE", "France": "FR", "Netherlands": "NL", "Italy": "IT", "Spain": "ES", "Belgium": "BE",
       "Poland": "PL", "Austria": "AT"}
DEST, DEST_W = list(ISO), [0.27, 0.16, 0.16, 0.11, 0.09, 0.09, 0.07, 0.05]
# NUTS-1 regions of the destination countries (consignee region)
NUTS1 = {"Germany": ["DE1", "DE2", "DE3", "DE4", "DE5", "DE6", "DE7", "DE8", "DE9", "DEA", "DEB", "DEC", "DED", "DEE", "DEF", "DEG"],
         "France": ["FR1", "FRB", "FRC", "FRD", "FRE", "FRF", "FRG", "FRH", "FRI", "FRJ", "FRK", "FRL", "FRM"],
         "Netherlands": ["NL1", "NL2", "NL3", "NL4"], "Italy": ["ITC", "ITF", "ITG", "ITH", "ITI"],
         "Spain": ["ES1", "ES2", "ES3", "ES4", "ES5", "ES6", "ES7"], "Belgium": ["BE1", "BE2", "BE3"],
         "Poland": ["PL2", "PL4", "PL5", "PL6", "PL7", "PL8", "PL9"], "Austria": ["AT1", "AT2", "AT3"]}
EU_ORIGINS = DEST + ["Czechia", "Portugal", "Denmark", "Sweden"]
OVERLAND = {"Turkey", "Switzerland", "United Kingdom", "Ukraine"}
BROKERS, BROKER_W = ["self-declared", "Broker-A", "Broker-B", "Broker-C"], [0.25, 0.30, 0.25, 0.20]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
ROLES = {RD: ("Declaration Clerk", [f"DC-{i:02d}" for i in range(1, 7)]),
         RG: ("Warehouse Operator", [f"WH-{i:02d}" for i in range(1, 9)]),
         AT: ("Tariff Officer", [f"TO-{i:02d}" for i in range(1, 5)]),
         RP: ("Payment System", ["PAY-SYS"]),
         CRA: ("Risk Analyst", [f"RA-{i:02d}" for i in range(1, 4)]),
         IG: ("Customs Inspector", [f"CI-{i:02d}" for i in range(1, 7)]),
         REL: ("Release Officer", [f"RO-{i:02d}" for i in range(1, 5)])}

# Rule attributes per complexity level and distractor attributes per distractor level (in column order)
RULE_ATTRIBUTES = {2: ["ItemValue", "Origin", "RiskLevel"],
                   4: ["ItemName", "ItemType", "ItemValue", "Origin", "RiskLevel"],
                   6: ["ItemName", "ItemType", "ItemValue", "Origin", "RiskLevel",
                       "PreferenceClaimed", "ImporterType", "AEOCertified"]}
DISTRACTORS = {0: [], 3: ["Destination", "CustomsBroker", "QueueTimeMinutes"],
               6: ["Destination", "CustomsBroker", "QueueTimeMinutes", "ConsigneeRegion", "DeclarationWeekday", "BrokerFeeEUR"]}

# Planted activation conditions: {constraint: {rule: [(attribute, operator, value), ...]}}
NON_EU = ("Origin", "==", "Non-EU")
PLANTED = {
    2: {"C1": {"T2": [NON_EU, ("ItemValue", ">", 150)]},
        "C2": {"I1": [("RiskLevel", "in", ["high", "medium"]), NON_EU]}},
    4: {"C1": {"T1": [("ItemName", "in", EXCISE), NON_EU],
               "T2": [("ItemValue", ">", 150), NON_EU],
               "T3": [("ItemType", "==", "electronics"), NON_EU]},
        "C2": {"I1": [("RiskLevel", "in", ["high", "medium"])],
               "I2": [("ItemName", "in", EXCISE), NON_EU],
               "I3": [("ItemType", "==", "textile"), NON_EU]}},
    6: {"C1": {"T1": [("ItemName", "in", EXCISE), NON_EU],
               "T2": [("ItemValue", ">", 150), NON_EU, ("PreferenceClaimed", "==", "no")],
               "T3": [("ItemType", "==", "electronics"), NON_EU, ("ImporterType", "==", "business")]},
        "C2": {"I1a": [("RiskLevel", "==", "high")],
               "I1b": [("RiskLevel", "==", "medium"), ("AEOCertified", "==", "no")],
               "I2": [("ItemName", "in", EXCISE), NON_EU],
               "I3": [("ItemType", "==", "textile"), NON_EU]}},
}


def stream(seed, *purpose):
    """Independent random stream per seed and purpose (string seeds are hashed deterministically)."""
    return random.Random(":".join(str(part) for part in (seed,) + purpose))


def holds(case, predicate):
    attribute, operator, value = predicate
    x = case[attribute]
    if operator == "==":
        return x == value
    if operator == ">":
        return x > value
    return x in value


def rules_fired(case, level, constraint):
    return [r for r, preds in PLANTED[level][constraint].items() if all(holds(case, p) for p in preds)]


def make_case(rng, item=None, origin=None, risk=None, value_range=None, importer=None, preference=None, aeo=None):
    item = item or rng.choice(list(CAT))
    typ, (ulo, uhi), qp, qb, uw, srcs = CAT[item]
    origin = origin or rng.choices(["Non-EU", "EU"], [0.6, 0.4])[0]
    dest = rng.choices(DEST, DEST_W)[0]
    oc = rng.choice(srcs) if origin == "Non-EU" else rng.choice([x for x in EU_ORIGINS if x != dest])
    business = (importer == "business") if importer else rng.random() < 0.3
    for _ in range(200):
        qty = rng.randint(*(qb if business else qp))
        unit = round(rng.uniform(ulo, uhi), 2)
        value = round(qty * unit, 2)
        if value_range is None or value_range[0] <= value <= value_range[1]:
            break
    else:
        qty, unit = 1, round(rng.uniform(*value_range), 2)
        value = unit
    weight = round(qty * uw * rng.uniform(1.05, 1.2), 2)
    if origin == "EU" or oc in OVERLAND:
        mode = "road" if weight > 3 else rng.choice(["road", "postal", "express"])
    else:
        mode = "sea" if weight > 50 else "air" if weight > 5 else rng.choices(["postal", "express", "air"], [0.5, 0.4, 0.1])[0]
    s = rng.gauss(30, 17) + (10 if origin == "Non-EU" else 0) + (15 if item in EXCISE or typ == "textile" else 0) \
        + (6 if value > 1000 else 0) + (4 if mode in ("postal", "express") else 0) - (6 if business else 0)
    s = int(min(99, max(1, round(s))))
    level = "high" if s >= 70 else "medium" if s >= 40 else "low"
    if risk and level != risk:
        level = risk
    # Tariff preference can only be claimed for non-EU goods from a partner country (not for excise goods)
    eligible = origin == "Non-EU" and oc in PREFERENCE_ORIGINS and item not in EXCISE
    pref = preference if preference is not None else ("yes" if eligible and rng.random() < 0.7 else "no")
    if pref == "yes" and not eligible:
        pref = "no"
    aeo_value = aeo if aeo is not None else ("yes" if business and rng.random() < 0.4 else "no")
    if not business:
        aeo_value = "no"
    # Freight is priced by weight and transport mode
    per_kg = {"sea": 0.8, "air": 4.5, "road": 1.2, "postal": 6.0, "express": 9.0}[mode]
    shipping = round(max(3.5, weight * per_kg * rng.uniform(0.8, 1.25) + rng.uniform(2, 8)), 2)
    return {"ItemName": item, "ItemType": typ, "ItemValue": value, "Origin": origin, "RiskLevel": level,
            "PreferenceClaimed": pref, "ImporterType": "business" if business else "private", "AEOCertified": aeo_value,
            "Destination": dest, "CustomsBroker": rng.choices(BROKERS, BROKER_W)[0], "GrossWeightKg": weight,
            "ConsigneeRegion": rng.choice(NUTS1[dest]), "ShippingCost": shipping,
            "_mode": mode, "_business": business, "_origin_country": oc}


def strata(level):
    """Coverage strata: (name, sampling arguments, acceptance test, count)."""
    def alone(constraint, rule):
        return lambda c: rules_fired(c, level, constraint) == [rule]
    out = []
    # Every rule is the only applying rule of its constraint in at least MIN_ALONE traces
    for constraint in ("C1", "C2"):
        for rule in PLANTED[level][constraint]:
            out.append((f"{constraint}_{rule}_alone", {}, alone(constraint, rule), MIN_ALONE))
    if level >= 4:
        # Per item, so that the decision tree can split on the item name (minimum samples per node)
        for it in EXCISE + TEXTILE:
            out.append((f"low_risk_nonEU_{it}", dict(item=it, origin="Non-EU", risk="low"), lambda c: True, MIN_ALONE))
            out.append((f"low_risk_EU_{it}", dict(item=it, origin="EU", risk="low"), lambda c: True, MIN_ALONE))
        for it in EXCISE + ["presenter", "printer", "calculator", "headset"]:
            out.append((f"le150_nonEU_{it}", dict(item=it, origin="Non-EU", value_range=(5, 150)), lambda c: True, MIN_ALONE))
    # Near misses around the value threshold of T2
    out.append(("value_boundary", dict(origin="Non-EU", value_range=(120, 180)),
                lambda c: c["ItemName"] not in EXCISE and c["ItemType"] not in ("electronics", "textile"), 80))
    out.append(("eu_high_value", dict(origin="EU", value_range=(151, 5000)), lambda c: True, 30))
    if level == 2:
        out.append(("eu_medium_high_risk", dict(origin="EU", risk="medium"), lambda c: True, 30))
    if level == 6:
        out.append(("preference_claimed_high_value", dict(origin="Non-EU", value_range=(151, 5000), preference="yes"),
                    lambda c: c["PreferenceClaimed"] == "yes" and not rules_fired(c, 6, "C1"), MIN_ALONE))
        out.append(("private_electronics_nonEU", dict(origin="Non-EU", importer="private", value_range=(5, 150)),
                    lambda c: c["ItemType"] == "electronics" and not rules_fired(c, 6, "C1"), MIN_ALONE))
        out.append(("medium_risk_aeo", dict(risk="medium", importer="business", aeo="yes"),
                    lambda c: c["AEOCertified"] == "yes" and not rules_fired(c, 6, "C2"), MIN_ALONE))
    return out


def generate_base(level, rng):
    accepted, count = [], Counter()

    def try_accept(c):
        t, i = bool(rules_fired(c, level, "C1")), bool(rules_fired(c, level, "C2"))
        if count[("T", t)] < HALF and count[("I", i)] < HALF:
            accepted.append(c)
            count[("T", t)] += 1
            count[("I", i)] += 1
            return True
        return False

    for name, kwargs, test, n in strata(level):
        got = tries = 0
        while got < n:
            tries += 1
            if tries > 200000:
                raise RuntimeError(f"Stratum {name} cannot be filled")
            k = dict(kwargs)
            if name.startswith("value_boundary"):
                k["item"] = rng.choice([i for i in CAT if i not in EXCISE and CAT[i][0] not in ("electronics", "textile")])
            if name == "C1_T3_alone" and level == 6:
                k.update(item=rng.choice(ELECTRONICS), origin="Non-EU", importer="business")
            if name == "C1_T2_alone" and level == 6:
                k.update(origin="Non-EU", value_range=(151, 5000), preference="no")
            if name == "private_electronics_nonEU":
                k["item"] = rng.choice(["presenter", "printer", "calculator", "headset"])
            if name == "preference_claimed_high_value":
                k["item"] = rng.choice([i for i in CAT if i not in EXCISE and CAT[i][0] != "electronics"])
            c = make_case(rng, **k)
            if test(c) and try_accept(c):
                c["_stratum"] = name
                got += 1
    tries = 0
    while len(accepted) < N:
        tries += 1
        if tries > 2000000:
            raise RuntimeError("Natural sample cannot be completed")
        c = make_case(rng)
        if try_accept(c):
            c["_stratum"] = "natural"
    return accepted


def mins(rng, a, b):
    return dt.timedelta(minutes=rng.uniform(a, b))


def work(rng, t):
    while t.weekday() >= 5 or not (8 <= t.hour < 18):
        if t.weekday() < 5 and t.hour < 8:
            t = t.replace(hour=8, minute=0) + mins(rng, 0, 40)
        else:
            t = (t + dt.timedelta(days=1)).replace(hour=8, minute=0) + mins(rng, 0, 40)
    return t


def is_work(t):
    return t.weekday() < 5 and 8 <= t.hour < 18


def add_events(cases, level, rng):
    for c in cases:
        c["_t0"] = work(rng, dt.datetime(2025, 1, 2, 8) + dt.timedelta(minutes=rng.uniform(0, 355 * 1440)))
    cases.sort(key=lambda c: c["_t0"])
    for c in cases:
        c["DeclarationID"] = "25" + ISO[c["Destination"]] + "".join(rng.choices(string.ascii_uppercase + string.digits, k=14))
        ev = {RD: c.pop("_t0")}
        c["DeclarationWeekday"] = WEEKDAYS[ev[RD].weekday()]
        transit = {"sea": (4 * 1440, 12 * 1440), "air": (12 * 60, 3 * 1440), "road": (6 * 60, 2 * 1440),
                   "postal": (2 * 1440, 7 * 1440), "express": (8 * 60, 2 * 1440)}[c["_mode"]]
        ev[RG] = work(rng, ev[RD] + mins(rng, *transit))
        c["C1_rules"] = ",".join(rules_fired(c, level, "C1")) or "none"
        c["C2_rules"] = ",".join(rules_fired(c, level, "C2")) or "none"
        if c["C1_rules"] != "none":
            ev[AT] = work(rng, ev[RG] + mins(rng, 15, 5 * 60))
            ev[RP] = ev[AT] + (mins(rng, 1, 20) if c["_business"] and rng.random() < 0.6 else mins(rng, 5, 4 * 1440))
        ev[CRA] = work(rng, ev[RG] + mins(rng, 5, 3 * 60))
        if c["C2_rules"] != "none":
            physical = c["RiskLevel"] == "high" or "I2" in c["C2_rules"] or "I3" in c["C2_rules"] or rng.random() < 0.3
            ev[IG] = work(rng, ev[CRA] + (mins(rng, 2 * 60, 2 * 1440) if physical else mins(rng, 20, 4 * 60)))
        ev[REL] = work(rng, max(ev.values()) + mins(rng, 10, 3 * 60))
        c["_events"] = [(a, ev[a].replace(microsecond=0), rng.choice(ROLES[a][1])) for a in sorted(ev, key=ev.get)]
        distinct_times(c["_events"])
        for cid in ("C1", "C2"):
            c[f"{cid}_clean"] = "Satisfied" if c[f"{cid}_rules"] != "none" else "Violated"


def distinct_times(events):
    """Shift an event by one second if it has the same timestamp as the event before it."""
    events.sort(key=lambda e: e[1])
    for i in range(1, len(events)):
        if events[i][1] <= events[i - 1][1]:
            a, _, res = events[i]
            events[i] = (a, events[i - 1][1] + dt.timedelta(seconds=1), res)


def insert_between(events, after, before, act, rng):
    times = {a: t for a, t, _ in events}
    t_a, t_b = times[after], times[before]
    for _ in range(50):
        t = t_a + (t_b - t_a) * rng.uniform(0.15, 0.85)
        if act == RP or is_work(t):
            break
    else:
        t2 = work(rng, t)
        if t2 < t_b:
            t = t2
    events.append((act, t.replace(microsecond=0), rng.choice(ROLES[act][1])))
    distinct_times(events)


def add_numeric_distractors(cases, rng):
    """Numeric distractors, sampled independently of all other attributes (own random stream, so that
    all other values of the logs do not depend on them)."""
    for c in cases:
        c["QueueTimeMinutes"] = int(round(rng.gammavariate(2, 20))) + 1   # waiting time before processing
        c["BrokerFeeEUR"] = round(rng.uniform(15, 60), 2)                  # fee charged for the declaration


def noise_order(cases, rng):
    """Random order of the satisfied and violated traces per constraint; level p flips the first N * p / 200 of each
    (p % of all traces)."""
    order = {}
    for cid in ("C1", "C2"):
        sat = [c["DeclarationID"] for c in cases if c[f"{cid}_clean"] == "Satisfied"]
        vio = [c["DeclarationID"] for c in cases if c[f"{cid}_clean"] == "Violated"]
        rng.shuffle(sat)
        rng.shuffle(vio)
        order[cid] = (sat, vio)
    return order


def apply_noise(base, order, percent, rng):
    cases = copy.deepcopy(base)
    by_id = {c["DeclarationID"]: c for c in cases}
    k = N * percent // 100 // 2
    for c in cases:
        c["C1_noise"] = c["C2_noise"] = "none"
    for cid, target in (("C1", AT), ("C2", IG)):
        sat, vio = order[cid]
        for case_id in sat[:k]:                          # missed target: the planted condition holds
            c = by_id[case_id]
            c[f"{cid}_noise"] = "missed_target"
            drop = {AT, RP} if cid == "C1" else {IG}
            c["_events"] = [e for e in c["_events"] if e[0] not in drop]
        for case_id in vio[:k]:                          # extra target: the planted condition does not hold
            c = by_id[case_id]
            c[f"{cid}_noise"] = "extra_target"
            if cid == "C1":
                insert_between(c["_events"], RG, REL, AT, rng)
                insert_between(c["_events"], AT, REL, RP, rng)
            else:
                insert_between(c["_events"], CRA, REL, IG, rng)
    for c in cases:
        for cid, target in (("C1", AT), ("C2", IG)):
            c[f"{cid}_observed"] = "Satisfied" if target in [e[0] for e in c["_events"]] else "Violated"
    return cases


def alternate_response(trace, a, b):
    pending = False
    for x in trace:
        if x == a:
            if pending:
                return False
            pending = True
        elif x == b:
            pending = False
    return not pending


def verify(cases, level, percent):
    k = N * percent // 100 // 2
    assert len(cases) == N and len({c["DeclarationID"] for c in cases}) == N
    for cid in ("C1", "C2"):
        assert sum(c[f"{cid}_clean"] == "Satisfied" for c in cases) == HALF
        assert sum(c[f"{cid}_observed"] == "Satisfied" for c in cases) == HALF
        assert Counter(c[f"{cid}_noise"] for c in cases) == Counter({"none": N - 2 * k, "missed_target": k, "extra_target": k}) - Counter()
        for rule in PLANTED[level][cid]:
            assert sum(c[f"{cid}_rules"] == rule for c in cases) >= MIN_ALONE, (level, cid, rule)
    for c in cases:
        acts = [e[0] for e in c["_events"]]
        ts = [e[1] for e in c["_events"]]
        assert acts[:2] == [RD, RG] and acts[-1] == REL and CRA in acts and len(set(acts)) == len(acts)
        assert ts == sorted(ts) and len(set(ts)) == len(ts)
        assert (AT in acts) == (RP in acts)
        if AT in acts:
            assert acts.index(AT) < acts.index(RP)
        if IG in acts:
            assert acts.index(CRA) < acts.index(IG)
        assert alternate_response(acts, RG, AT) == (c["C1_observed"] == "Satisfied")
        assert alternate_response(acts, CRA, IG) == (c["C2_observed"] == "Satisfied")
        for cid in ("C1", "C2"):
            assert (",".join(rules_fired(c, level, cid)) or "none") == c[f"{cid}_rules"]
            assert (c[f"{cid}_observed"] != c[f"{cid}_clean"]) == (c[f"{cid}_noise"] != "none")


def write_log(cases, attributes, path):
    tz = dt.timezone(dt.timedelta(hours=1))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["concept:name", "time:timestamp", "org:resource", "org:role", "case:concept:name"]
                   + [a if a in EVENT_ATTRIBUTES else "case:" + a for a in attributes])
        for c in sorted(cases, key=lambda c: c["DeclarationID"]):
            for a, t, res in c["_events"]:
                ts = t.replace(tzinfo=tz).astimezone(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S+00:00")
                # An event attribute is recorded only on its event; case attributes on every event
                w.writerow([a, ts, res, ROLES[a][0], c["DeclarationID"]]
                           + [("" if x in EVENT_ATTRIBUTES and EVENT_ATTRIBUTES[x] != a else c[x]) for x in attributes])


def planted_json(level):
    out = {"description": f"Planted activation conditions of the synthetic taxation logs with complexity {level} "
                          "(distinct predicates per constraint). A constraint is activated if at least one rule holds; "
                          "a rule holds if all of its predicates hold.",
           "constraints": {}}
    for cid, rules in PLANTED[level].items():
        out["constraints"][cid] = {"rules": {r: [{"attribute": a if a in EVENT_ATTRIBUTES else "case:" + a, "operator": o, "value": v} for a, o, v in preds]
                                             for r, preds in rules.items()}}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", help="output folder (default: datasets/synthetic/grid/seed<seed>)")
    args = parser.parse_args()
    generate(args.out or os.path.join("datasets", "synthetic", "grid", f"seed{args.seed}"), args.seed)


def generate(out, seed, verbose=True):
    """Generate all logs of the grid for one seed into the folder out."""
    args = argparse.Namespace(out=out, seed=seed)
    os.makedirs(args.out, exist_ok=True)
    constraints = {
        "constraints": [
            {"id": "C1", "template": "AlternateResponse", "type": "Binary", "source": [RG], "target": [AT]},
            {"id": "C2", "template": "AlternateResponse", "type": "Binary", "source": [CRA], "target": [IG]}],
        "irrelevant_columns": ["concept:name", "time:timestamp", "org:resource", "org:role", "case:concept:name"],
        "discrete_numeric_columns": [],
        "decision_tree": {"max_depth": 6, "min_samples": 10}}
    with open(os.path.join(args.out, "constraints_taxation_grid.json"), "w", encoding="utf-8") as f:
        json.dump(constraints, f, indent=2)

    for level in COMPLEXITY_LEVELS:
        rng = stream(args.seed, "base", level)
        folder = os.path.join(args.out, f"c{level}")
        os.makedirs(folder, exist_ok=True)
        base = generate_base(level, rng)
        add_events(base, level, rng)
        add_numeric_distractors(base, stream(args.seed, "distractors", level))
        order = noise_order(base, stream(args.seed, "noise-order", level))
        noisy = {}
        for percent in NOISE_LEVELS:
            noisy[percent] = apply_noise(base, order, percent, stream(args.seed, "noise-events", level, percent))
            verify(noisy[percent], level, percent)
            for d in DISTRACTOR_LEVELS:
                write_log(noisy[percent], RULE_ATTRIBUTES[level] + DISTRACTORS[d],
                          os.path.join(folder, f"event_log_c{level}_d{d}_n{percent:02d}.csv"))
        with open(os.path.join(folder, f"ground_truth_c{level}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            header = ["case:concept:name", "Stratum", "C1_rules_fired", "C1_clean_outcome", "C2_rules_fired", "C2_clean_outcome"]
            header += [f"{cid}_noise{p:02d}" for p in NOISE_LEVELS[1:] for cid in ("C1", "C2")]
            w.writerow(header)
            by_level = {p: {c["DeclarationID"]: c for c in noisy[p]} for p in NOISE_LEVELS}
            for c in sorted(base, key=lambda c: c["DeclarationID"]):
                row = [c["DeclarationID"], c["_stratum"], c["C1_rules"], c["C1_clean"], c["C2_rules"], c["C2_clean"]]
                row += [by_level[p][c["DeclarationID"]][f"{cid}_noise"] for p in NOISE_LEVELS[1:] for cid in ("C1", "C2")]
                w.writerow(row)
        with open(os.path.join(folder, f"ground_truth_conditions_c{level}.json"), "w", encoding="utf-8") as f:
            json.dump(planted_json(level), f, indent=2)
        rules = {cid: Counter(c[f"{cid}_rules"] for c in base) for cid in ("C1", "C2")}
        if verbose:
            print(f"complexity {level}: logs written to {folder}; rules fired C1 {dict(rules['C1'])}; C2 {dict(rules['C2'])}")


if __name__ == "__main__":
    main()
