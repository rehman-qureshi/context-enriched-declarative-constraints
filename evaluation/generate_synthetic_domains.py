"""Generate the synthetic healthcare and finance logs for Experiment 1 (recovery of the context of applicability).

The customs logs (generate_synthetic_grid.py) follow a fixed, mostly sequential order of 7 activities. The two
datasets of this script are generated from process models with other characteristics:

- healthcare (emergency department, sepsis pathway): 16 activities, concurrency (parallel diagnostics that
  interleave with the treatment), optional activities, a loop of vital-sign measurements, and a constraint
  that is activated only in part of the traces (surgery);
- finance (payment approval): 20 activities, a rework loop, parallel checks, rejected payments, and class
  imbalance: the planted condition holds in 20 % of the activated traces instead of 50 %.

Each dataset has one AlternateResponse constraint (activated by its source) and one AlternatePrecedence
constraint (activated by its target). Loops never contain an activation, so that every activated trace has
exactly one activating event. Some attributes of the planted conditions are event attributes of the activating
event (written without the case: prefix and only on that event); all other attributes are case attributes.

The grid, noise, distractors, and outputs are the same as for the customs logs:
- complexity: number of distinct predicates in the planted activation condition of each constraint (2, 4, 6)
- distractors: number of attributes that play no role in any planted condition (0, 3, 6), sampled
  independently of all other attributes (own random stream)
- noise: share of the satisfied and of the violated activated traces of a constraint whose outcome is flipped
  (0, 5, 10, 20 %), nested across levels
Every rule of a planted condition is the only applying rule in at least 15 traces, and every predicate of every
rule is the only failing predicate of that rule in at least 10 traces (near misses). For every numeric predicate,
80 traces lie within 15 % of its threshold while the other predicates of its rule hold. The outcomes of the two
constraints are independent: each combination of their states occurs in the product of their shares.

Output (per complexity level k, folder <out>/c<k>/; default <out> = datasets/synthetic/<domain>/seed<seed>):
  event_log_c<k>_d<d>_n<nn>.csv, ground_truth_c<k>.csv, ground_truth_conditions_c<k>.json
and <out>/constraints_grid.json.

Usage: python evaluation/generate_synthetic_domains.py --domain healthcare [--seed 2026] [--out <folder>]
"""
import argparse
import copy
import csv
import datetime as dt
import json
import math
import os
from collections import Counter

from generate_synthetic_grid import stream, N, MIN_ALONE, COMPLEXITY_LEVELS, DISTRACTOR_LEVELS, NOISE_LEVELS

MIN_NEAR_MISS = 10
# Traces around the threshold of every numeric predicate (other predicates of its rule hold), so that the
# threshold is determined by the data (as the value_boundary stratum of the customs logs)
BOUNDARY_COUNT, BOUNDARY_WIDTH = 80, 0.15
CASE, ACT, TIME, RES, ROLE = "case:concept:name", "concept:name", "time:timestamp", "org:resource", "org:role"


def holds(case, predicate):
    attribute, operator, value = predicate
    x = case.get(attribute)
    if x is None:
        return False
    if operator == "==":
        return x == value
    if operator == ">":
        return x > value
    if operator == "in":
        return x in value
    raise ValueError(operator)


def minutes(rng, a, b):
    return dt.timedelta(minutes=rng.uniform(a, b))


# ---------------------------------------------------------------------------------------------------------------
# Constraint templates
# ---------------------------------------------------------------------------------------------------------------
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


def alternate_precedence(trace, a, b):
    allowed = False
    for x in trace:
        if x == a:
            allowed = True
        elif x == b:
            if not allowed:
                return False
            allowed = False
    return True


CHECKERS = {"AlternateResponse": alternate_response, "AlternatePrecedence": alternate_precedence}


# ---------------------------------------------------------------------------------------------------------------
# Domains
# ---------------------------------------------------------------------------------------------------------------
class Healthcare:
    """Emergency department (sepsis pathway)."""
    name = "healthcare"
    case_prefix = "ED"
    REG, TRI, DRAW, LAB, XRAY, ECG, PHYS, VITAL, ABX, IVF, CONS, SURG, POSTOP, WARD, ICU, HOME = (
        "Register Patient", "Triage", "Draw Blood", "Receive Lab Results", "X-Ray", "ECG", "Physician Assessment",
        "Measure Vital Signs", "Administer Antibiotics", "Administer IV Fluids", "Obtain Consent", "Perform Surgery",
        "Post-operative Monitoring", "Admit to Ward", "Admit to ICU", "Discharge Home")
    ROLES = {REG: ("Registration Clerk", 4), TRI: ("Triage Nurse", 5), DRAW: ("Nurse", 8), LAB: ("Laboratory", 1),
             XRAY: ("Radiographer", 3), ECG: ("Nurse", 8), PHYS: ("ED Physician", 6), VITAL: ("Nurse", 8),
             ABX: ("Nurse", 8), IVF: ("Nurse", 8), CONS: ("Surgeon", 4), SURG: ("Surgeon", 4),
             POSTOP: ("Recovery Nurse", 3), WARD: ("Bed Manager", 2), ICU: ("Intensivist", 2), HOME: ("ED Physician", 6)}
    CONSTRAINTS = [
        {"id": "C1", "template": "AlternateResponse", "source": TRI, "target": ABX},
        {"id": "C2", "template": "AlternatePrecedence", "source": CONS, "target": SURG}]
    # Noise: activities removed for a missed target, and (activity, after, before) inserted for an extra target
    NOISE = {"C1": {"remove": [ABX], "insert": [(ABX, TRI, None)]},
             "C2": {"remove": [CONS], "insert": [(CONS, TRI, SURG)]}}
    EVENT_ATTRIBUTES = {"InfectionSuspected": TRI, "TriageCategory": TRI, "Fever": TRI, "Urgency": SURG}
    # Activated traces and traces in which the planted condition holds, per constraint
    QUOTAS = {"C1": (1000, 500), "C2": (500, 250)}
    MAJOR = ["hip replacement", "laparotomy", "amputation"]
    PROCEDURES = ["appendectomy", "cholecystectomy", "hip replacement", "laparotomy", "amputation", "wound debridement"]
    INF = ("InfectionSuspected", "==", "yes")
    PLANTED = {
        2: {"C1": {"S1": [INF, ("TriageCategory", "in", ["red", "orange"])]},
            "C2": {"P1": [("Urgency", "in", ["elective", "urgent"]), ("DecisionCapacity", "==", "yes")]}},
        4: {"C1": {"S1": [INF, ("TriageCategory", "in", ["red", "orange"])],
                   "S2": [INF, ("Age", ">", 70)],
                   "S3": [("Immunocompromised", "==", "yes"), INF]},
            "C2": {"P1": [("Urgency", "==", "elective")],
                   "P2": [("Urgency", "==", "urgent"), ("DecisionCapacity", "==", "yes")],
                   "P3": [("Urgency", "==", "urgent"), ("GuardianPresent", "==", "yes")]}},
        6: {"C1": {"S1": [INF, ("TriageCategory", "in", ["red", "orange"])],
                   "S2": [INF, ("Age", ">", 70), ("ArrivalMode", "==", "ambulance")],
                   "S3": [("Immunocompromised", "==", "yes"), ("Fever", "==", "yes")]},
            "C2": {"P1": [("Urgency", "==", "elective")],
                   "P2": [("Urgency", "==", "urgent"), ("DecisionCapacity", "==", "yes")],
                   "P3": [("Urgency", "==", "urgent"), ("GuardianPresent", "==", "yes")],
                   "P4": [("Procedure", "in", MAJOR), ("Anesthesia", "==", "general")]}},
    }
    RULE_ATTRIBUTES = {2: ["InfectionSuspected", "TriageCategory", "Urgency", "DecisionCapacity"],
                       4: ["Age", "InfectionSuspected", "TriageCategory", "Immunocompromised", "Urgency",
                           "DecisionCapacity", "GuardianPresent"],
                       6: ["Age", "ArrivalMode", "InfectionSuspected", "TriageCategory", "Fever", "Immunocompromised",
                           "Urgency", "DecisionCapacity", "GuardianPresent", "Procedure", "Anesthesia"]}
    DISTRACTORS = {0: [], 3: ["InsuranceType", "AttendingTeam", "WaitingTimeMinutes"],
                   6: ["InsuranceType", "AttendingTeam", "WaitingTimeMinutes", "PreferredLanguage", "BloodType",
                       "BedOccupancyPct"]}

    def sample_case(self, rng):
        age = int(min(99, max(18, round(rng.gauss(55, 21)))))
        arrival = rng.choices(["ambulance", "walk-in", "referral"],
                              [0.25 + (0.25 if age > 70 else 0), 0.6 - (0.2 if age > 70 else 0), 0.15])[0]
        infection = "yes" if rng.random() < 0.4 else "no"
        fever = "yes" if rng.random() < (0.6 if infection == "yes" else 0.15) else "no"
        urgent_w = 1.0 + (1.0 if infection == "yes" and fever == "yes" else 0) + (0.5 if arrival == "ambulance" else 0)
        triage = rng.choices(["red", "orange", "yellow", "green", "blue"],
                             [0.05 * urgent_w, 0.2 * urgent_w, 0.35, 0.3, 0.1])[0]
        c = {"Age": age, "ArrivalMode": arrival, "InfectionSuspected": infection, "Fever": fever,
             "TriageCategory": triage, "Immunocompromised": "yes" if rng.random() < 0.15 else "no",
             "GuardianPresent": "yes" if rng.random() < 0.3 else "no",
             "Urgency": None, "Procedure": None, "Anesthesia": None}
        surgery = rng.random() < 0.5
        if surgery:
            c["Urgency"] = rng.choices(["elective", "urgent", "emergency"], [0.3, 0.35, 0.35])[0]
            c["Procedure"] = rng.choice(self.PROCEDURES)
            p_general = 0.8 if c["Procedure"] in self.MAJOR else 0.45
            c["Anesthesia"] = "general" if rng.random() < p_general else rng.choice(["regional", "local"])
        p_capacity = 0.85 - (0.3 if age > 80 else 0) - (0.3 if c["Urgency"] == "emergency" else 0)
        c["DecisionCapacity"] = "yes" if rng.random() < p_capacity else "no"
        c["_activated"] = {"C1": True, "C2": surgery}
        return c

    def sample_distractors(self, c, rng):
        c["InsuranceType"] = rng.choices(["public", "private", "none"], [0.75, 0.2, 0.05])[0]
        c["AttendingTeam"] = rng.choice(["Team A", "Team B", "Team C", "Team D", "Team E"])
        c["WaitingTimeMinutes"] = int(round(rng.gammavariate(2, 25))) + 1
        c["PreferredLanguage"] = rng.choices(["German", "English", "Turkish", "Arabic", "Polish"], [0.7, 0.1, 0.08, 0.07, 0.05])[0]
        c["BloodType"] = rng.choices(["A", "B", "AB", "O"], [0.43, 0.11, 0.05, 0.41])[0]
        c["BedOccupancyPct"] = round(rng.uniform(60, 100), 1)

    def build_events(self, c, rng, t0):
        ev = [(self.REG, t0)]
        t_tri = t0 + minutes(rng, 2, 25)
        ev.append((self.TRI, t_tri))
        # Parallel branches after triage: blood test, optional imaging and ECG, assessment, vital-sign loop
        t = t_tri + minutes(rng, 5, 30)
        ev.append((self.DRAW, t))
        ev.append((self.LAB, t + minutes(rng, 30, 120)))
        if rng.random() < 0.5:
            ev.append((self.XRAY, t_tri + minutes(rng, 20, 150)))
        if rng.random() < 0.4:
            ev.append((self.ECG, t_tri + minutes(rng, 10, 90)))
        ev.append((self.PHYS, t_tri + minutes(rng, 10, 120)))
        t = t_tri
        for _ in range(rng.choices([1, 2, 3, 4], [0.3, 0.35, 0.2, 0.15])[0]):
            t = t + minutes(rng, 15, 70)
            ev.append((self.VITAL, t))
        if c["C1_rules"]:
            ev.append((self.ABX, t_tri + minutes(rng, 15, 180)))      # interleaves with the diagnostics
        if rng.random() < 0.4:
            ev.append((self.IVF, t_tri + minutes(rng, 20, 200)))
        t_join = max(t for _, t in ev)
        if c["_activated"]["C2"]:
            t_surg = t_join + minutes(rng, 60, 600)
            if c["C2_rules"]:
                ev.append((self.CONS, t_join + (t_surg - t_join) * rng.uniform(0.1, 0.9)))
            ev.append((self.SURG, t_surg))
            ev.append((self.POSTOP, t_surg + minutes(rng, 60, 240)))
            end = rng.choices([self.WARD, self.ICU], [0.75, 0.25])[0]
        else:
            end = rng.choices([self.WARD, self.ICU, self.HOME], [0.35, 0.1, 0.55])[0]
        ev.append((end, max(t for _, t in ev) + minutes(rng, 20, 240)))
        return ev

    def end_activities(self):
        return {self.WARD, self.ICU, self.HOME}


class Finance:
    """Payment approval."""
    name = "finance"
    case_prefix = "PAY"
    RPR, REGR, VAL, REQC, CORR, MATCH, INIT, BUDG, TAX, FX, APPR2, COMP, SCHED, REL, REJ, REMIT, BANK, POST, RECON, CLOSE = (
        "Receive Payment Request", "Register Request", "Validate Vendor Data", "Request Correction",
        "Correct Vendor Data", "Match Purchase Order", "Initiate Payment", "Check Budget", "Check Tax Code",
        "Convert Currency", "Give Second Approval", "Check Compliance", "Schedule Payment", "Release Payment",
        "Reject Payment", "Send Remittance Advice", "Receive Bank Confirmation", "Post to Ledger",
        "Reconcile Account", "Close Request")
    ROLES = {RPR: ("Accounts Payable", 6), REGR: ("Accounts Payable", 6), VAL: ("Master Data", 3),
             REQC: ("Master Data", 3), CORR: ("Vendor Portal", 1), MATCH: ("Accounts Payable", 6),
             INIT: ("Accounts Payable", 6), BUDG: ("Controlling", 3), TAX: ("Tax Department", 2),
             FX: ("Treasury", 2), APPR2: ("Finance Manager", 4), COMP: ("Compliance Officer", 3),
             SCHED: ("Treasury", 2), REL: ("Treasury", 2), REJ: ("Finance Manager", 4),
             REMIT: ("Payment System", 1), BANK: ("Bank Interface", 1), POST: ("Accounting", 4),
             RECON: ("Accounting", 4), CLOSE: ("Accounts Payable", 6)}
    CONSTRAINTS = [
        {"id": "C1", "template": "AlternateResponse", "source": INIT, "target": APPR2},
        {"id": "C2", "template": "AlternatePrecedence", "source": COMP, "target": REL}]
    NOISE = {"C1": {"remove": [APPR2], "insert": [(APPR2, INIT, None)]},
             "C2": {"remove": [COMP], "insert": [(COMP, INIT, REL)]}}
    EVENT_ATTRIBUTES = {"NewBeneficiary": INIT, "ScreeningHit": REL}
    QUOTAS = {"C1": (1000, 200), "C2": (800, 160)}
    AMOUNT = ("Amount", ">", 10000)
    NEW = ("NewBeneficiary", "==", "yes")
    HIGH, MEDIUM, INDIVIDUAL = ("CountryRisk", "==", "high"), ("CountryRisk", "==", "medium"), ("BeneficiaryType", "==", "individual")
    PLANTED = {
        2: {"C1": {"F1": [AMOUNT, NEW]},
            "C2": {"A1": [HIGH, INDIVIDUAL]}},
        4: {"C1": {"F1": [AMOUNT, NEW],
                   "F2": [("PaymentType", "==", "refund"), NEW],
                   "F3": [AMOUNT, ("InitiatorRole", "==", "clerk")]},
            "C2": {"A1": [HIGH, INDIVIDUAL],
                   "A2": [("ScreeningHit", "==", "yes")],
                   "A3": [MEDIUM, INDIVIDUAL]}},
        6: {"C1": {"F1": [AMOUNT, NEW],
                   "F2": [("PaymentType", "==", "refund"), NEW, ("Channel", "==", "manual")],
                   "F3": [AMOUNT, ("InitiatorRole", "==", "clerk"), ("Currency", "==", "foreign")]},
            "C2": {"A1": [HIGH, INDIVIDUAL],
                   "A2": [("ScreeningHit", "==", "yes")],
                   "A3": [MEDIUM, INDIVIDUAL, ("FirstPaymentToCountry", "==", "yes")],
                   "A4": [HIGH, ("PaymentType", "==", "refund")]}},
    }
    RULE_ATTRIBUTES = {2: ["Amount", "NewBeneficiary", "CountryRisk", "BeneficiaryType"],
                       4: ["Amount", "PaymentType", "InitiatorRole", "NewBeneficiary", "CountryRisk",
                           "BeneficiaryType", "ScreeningHit"],
                       6: ["Amount", "PaymentType", "InitiatorRole", "Channel", "Currency", "NewBeneficiary",
                           "CountryRisk", "BeneficiaryType", "FirstPaymentToCountry", "ScreeningHit"]}
    DISTRACTORS = {0: [], 3: ["CostCenter", "BankName", "ProcessingDelayHours"],
                   6: ["CostCenter", "BankName", "ProcessingDelayHours", "InvoiceFormat", "ApprovalQueue",
                       "PaymentTermDays"]}

    def sample_case(self, rng):
        ptype = rng.choices(["vendor", "refund", "payroll", "intercompany"], [0.6, 0.15, 0.1, 0.15])[0]
        foreign = rng.random() < 0.3
        c = {"Amount": round(rng.lognormvariate(math.log(4000), 1.2), 2), "PaymentType": ptype,
             "NewBeneficiary": "yes" if rng.random() < (0.4 if ptype == "refund" else 0.25) else "no",
             "InitiatorRole": rng.choices(["clerk", "accountant", "manager"], [0.5, 0.35, 0.15])[0],
             "Channel": "manual" if rng.random() < 0.35 else "automated",
             "Currency": "foreign" if foreign else "EUR",
             "CountryRisk": rng.choices(["low", "medium", "high"], [0.4, 0.35, 0.25] if foreign else [0.9, 0.1, 0.0])[0],
             "BeneficiaryType": "individual" if rng.random() < (0.7 if ptype in ("refund", "payroll") else 0.15) else "company",
             "FirstPaymentToCountry": "yes" if foreign and rng.random() < 0.3 else "no",
             "ScreeningHit": None}
        released = rng.random() < 0.8
        if released:
            c["ScreeningHit"] = "yes" if rng.random() < (0.04 + (0.08 if c["CountryRisk"] == "high" else 0)) else "no"
        c["_activated"] = {"C1": True, "C2": released}
        return c

    def sample_distractors(self, c, rng):
        c["CostCenter"] = rng.choice([f"CC-{i}" for i in (1100, 1200, 2100, 2200, 3100, 4100)])
        c["BankName"] = rng.choices(["Bank A", "Bank B", "Bank C", "Bank D"], [0.4, 0.3, 0.2, 0.1])[0]
        c["ProcessingDelayHours"] = round(rng.gammavariate(2, 6), 1)
        c["InvoiceFormat"] = rng.choices(["pdf", "xml", "paper"], [0.55, 0.35, 0.1])[0]
        c["ApprovalQueue"] = rng.choice(["Queue 1", "Queue 2", "Queue 3"])
        c["PaymentTermDays"] = rng.choice([14, 30, 45, 60])

    def build_events(self, c, rng, t0):
        ev = [(self.RPR, t0)]
        t = t0 + minutes(rng, 5, 240)
        ev.append((self.REGR, t))
        t += minutes(rng, 10, 480)
        ev.append((self.VAL, t))
        for _ in range(rng.choices([0, 1, 2], [0.7, 0.2, 0.1])[0]):   # rework loop (no activation inside)
            t += minutes(rng, 10, 120)
            ev.append((self.REQC, t))
            t += minutes(rng, 60, 2 * 1440)
            ev.append((self.CORR, t))
            t += minutes(rng, 10, 240)
            ev.append((self.VAL, t))
        if rng.random() < 0.7:
            t += minutes(rng, 10, 300)
            ev.append((self.MATCH, t))
        t_init = t + minutes(rng, 10, 240)
        ev.append((self.INIT, t_init))
        # Parallel checks after the initiation; second approval and compliance check interleave with them
        ev.append((self.BUDG, t_init + minutes(rng, 10, 300)))
        ev.append((self.TAX, t_init + minutes(rng, 10, 300)))
        if c["Currency"] == "foreign":
            ev.append((self.FX, t_init + minutes(rng, 30, 400)))
        if c["C1_rules"]:
            ev.append((self.APPR2, t_init + minutes(rng, 20, 480)))
        t_checks = max(t for _, t in ev)
        if c["_activated"]["C2"]:
            if c["C2_rules"]:
                ev.append((self.COMP, t_init + minutes(rng, 30, 600)))
            t_sched = max(t for _, t in ev) + minutes(rng, 10, 240)
            ev.append((self.SCHED, t_sched))
            t_rel = t_sched + minutes(rng, 60, 2 * 1440)
            ev.append((self.REL, t_rel))
            ev.append((self.REMIT, t_rel + minutes(rng, 1, 60)))
            ev.append((self.BANK, t_rel + minutes(rng, 30, 1440)))
            t = max(t for _, t in ev) + minutes(rng, 30, 600)
            ev.append((self.POST, t))
            if rng.random() < 0.6:
                t += minutes(rng, 60, 3 * 1440)
                ev.append((self.RECON, t))
        else:
            t = t_checks + minutes(rng, 30, 1440)
            ev.append((self.REJ, t))
        ev.append((self.CLOSE, max(t for _, t in ev) + minutes(rng, 10, 600)))
        return ev

    def end_activities(self):
        return {self.CLOSE}


DOMAINS = {"healthcare": Healthcare, "finance": Finance}


# ---------------------------------------------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------------------------------------------
def rules_fired(domain, case, level, cid):
    if not case["_activated"][cid]:
        return []
    return [r for r, preds in domain.PLANTED[level][cid].items() if all(holds(case, p) for p in preds)]


def state(domain, case, level, cid):
    if not case["_activated"][cid]:
        return "not activated"
    return "holds" if rules_fired(domain, case, level, cid) else "does not hold"


def quotas(domain):
    """Number of traces per combination of the states of the constraints. The combinations are filled in the
    proportions of independent constraints, so that the state of one constraint carries no information about
    the state of the other (filling the quotas of each constraint separately would couple them)."""
    marginal = {}
    for cid, (activated, holding) in domain.QUOTAS.items():
        marginal[cid] = {"not activated": N - activated, "holds": holding, "does not hold": activated - holding}
    (c1, m1), (c2, m2) = marginal.items()
    q = {}
    for s1, n1 in m1.items():
        for s2, n2 in m2.items():
            assert (n1 * n2) % N == 0, "quotas must allow an exact product of the marginals"
            q[(s1, s2)] = n1 * n2 // N
    return q


def strata(domain, level):
    """Coverage strata: (name, acceptance test, count)."""
    out = []
    for cid, rules in domain.PLANTED[level].items():
        for rule, preds in rules.items():
            out.append((f"{cid}_{rule}_alone", lambda c, cid=cid, rule=rule: rules_fired(domain, c, level, cid) == [rule],
                        MIN_ALONE))
        for rule, preds in rules.items():
            for i in range(len(preds)):
                def near_miss(c, cid=cid, preds=preds, i=i):
                    return (c["_activated"][cid] and not rules_fired(domain, c, level, cid)
                            and not holds(c, preds[i]) and all(holds(c, p) for j, p in enumerate(preds) if j != i))
                out.append((f"{cid}_{rule}_near_miss_{i + 1}", near_miss, MIN_NEAR_MISS))
        for rule, preds in rules.items():
            for i, (attribute, operator, threshold) in enumerate(preds):
                if operator != ">":
                    continue
                def boundary(c, cid=cid, preds=preds, i=i, attribute=attribute, threshold=threshold):
                    x = c.get(attribute)
                    return (c["_activated"][cid] and x is not None and abs(x - threshold) <= BOUNDARY_WIDTH * threshold
                            and all(holds(c, p) for j, p in enumerate(preds) if j != i))
                out.append((f"{cid}_{rule}_boundary_{attribute}", boundary, BOUNDARY_COUNT))
    return out


def generate_base(domain, level, rng):
    accepted, count, limit = [], Counter(), quotas(domain)

    def try_accept(c):
        key = tuple(state(domain, c, level, cid) for cid in domain.QUOTAS)
        if count[key] < limit[key]:
            accepted.append(c)
            count[key] += 1
            return True
        return False

    for name, test, n in strata(domain, level):
        got = sum(test(c) for c in accepted)
        tries = 0
        while got < n:
            tries += 1
            if tries > 500000:
                raise RuntimeError(f"Stratum {name} cannot be filled")
            c = domain.sample_case(rng)
            if test(c) and try_accept(c):
                c["_stratum"] = name
                got += 1
    tries = 0
    while len(accepted) < N:
        tries += 1
        if tries > 5000000:
            raise RuntimeError("Natural sample cannot be completed")
        c = domain.sample_case(rng)
        if try_accept(c):
            c["_stratum"] = "natural"
    return accepted


def distinct_times(events):
    """Sort events by time and shift an event by one second if it has the time of the event before it."""
    events.sort(key=lambda e: e[1])
    for i in range(1, len(events)):
        if events[i][1] <= events[i - 1][1]:
            a, _, res = events[i]
            events[i] = (a, events[i - 1][1] + dt.timedelta(seconds=1), res)


def resource(domain, activity, rng):
    role, n = domain.ROLES[activity]
    prefix = "".join(w[0] for w in role.split()).upper()
    return f"{prefix}-{rng.randint(1, n):02d}"


def add_events(domain, cases, level, rng):
    for c in cases:
        c["_t0"] = dt.datetime(2025, 1, 2, 0) + dt.timedelta(minutes=rng.uniform(0, 355 * 1440))
    cases.sort(key=lambda c: c["_t0"])
    for i, c in enumerate(cases, start=1):
        c["CaseID"] = f"{domain.case_prefix}-{i:05d}"
        for cid in domain.QUOTAS:
            c[f"{cid}_rules"] = rules_fired(domain, c, level, cid)
        events = domain.build_events(c, rng, c.pop("_t0"))
        c["_events"] = [(a, t.replace(microsecond=0), resource(domain, a, rng)) for a, t in events]
        distinct_times(c["_events"])
        for cid in domain.QUOTAS:
            st = state(domain, c, level, cid)
            c[f"{cid}_clean"] = {"holds": "Satisfied", "does not hold": "Violated", "not activated": "Not activated"}[st]
            c[f"{cid}_rules"] = ",".join(c[f"{cid}_rules"]) or "none"


def add_distractors(domain, cases, rng):
    for c in sorted(cases, key=lambda c: c["CaseID"]):
        domain.sample_distractors(c, rng)


def noise_order(domain, cases, rng):
    order = {}
    for cid in domain.QUOTAS:
        sat = [c["CaseID"] for c in cases if c[f"{cid}_clean"] == "Satisfied"]
        vio = [c["CaseID"] for c in cases if c[f"{cid}_clean"] == "Violated"]
        rng.shuffle(sat)
        rng.shuffle(vio)
        order[cid] = (sat, vio)
    return order


def insert_between(domain, events, activity, after, before, rng):
    times = [t for a, t, _ in events]
    t_after = min(t for a, t, _ in events if a == after)
    t_before = (min(t for a, t, _ in events if a == before) if before
                else min(t for a, t, _ in events if a in domain.end_activities()))
    t = t_after + (t_before - t_after) * rng.uniform(0.1, 0.9)
    events.append((activity, t.replace(microsecond=0), resource(domain, activity, rng)))
    distinct_times(events)
    assert len(times) + 1 == len(events)


def flips(n, percent):
    return round(n * percent / 100)


def apply_noise(domain, base, order, percent, rng):
    cases = copy.deepcopy(base)
    by_id = {c["CaseID"]: c for c in cases}
    for c in cases:
        for cid in domain.QUOTAS:
            c[f"{cid}_noise"] = "none"
    for con in domain.CONSTRAINTS:
        cid = con["id"]
        sat, vio = order[cid]
        spec = domain.NOISE[cid]
        for case_id in sat[:flips(len(sat), percent)]:      # missed target: the planted condition holds
            c = by_id[case_id]
            c[f"{cid}_noise"] = "missed_target"
            c["_events"] = [e for e in c["_events"] if e[0] not in spec["remove"]]
        for case_id in vio[:flips(len(vio), percent)]:      # extra target: the planted condition does not hold
            c = by_id[case_id]
            c[f"{cid}_noise"] = "extra_target"
            for activity, after, before in spec["insert"]:
                insert_between(domain, c["_events"], activity, after, before, rng)
    for c in cases:
        trace = [e[0] for e in c["_events"]]
        for con in domain.CONSTRAINTS:
            cid = con["id"]
            activating = con["source"] if con["template"] == "AlternateResponse" else con["target"]
            if activating not in trace:
                c[f"{cid}_observed"] = "Not activated"
            else:
                ok = CHECKERS[con["template"]](trace, con["source"], con["target"])
                c[f"{cid}_observed"] = "Satisfied" if ok else "Violated"
    return cases


def verify(domain, cases, level, percent):
    assert len(cases) == N and len({c["CaseID"] for c in cases}) == N
    for con in domain.CONSTRAINTS:
        cid = con["id"]
        activated, holding = domain.QUOTAS[cid]
        clean = Counter(c[f"{cid}_clean"] for c in cases)
        assert clean == Counter({"Satisfied": holding, "Violated": activated - holding, "Not activated": N - activated}) - Counter(), (cid, clean)
        noise = Counter(c[f"{cid}_noise"] for c in cases)
        assert noise["missed_target"] == flips(holding, percent) and noise["extra_target"] == flips(activated - holding, percent)
        for rule in domain.PLANTED[level][cid]:
            assert sum(c[f"{cid}_rules"] == rule for c in cases) >= MIN_ALONE, (level, cid, rule)
    for c in cases:
        acts = [e[0] for e in c["_events"]]
        ts = [e[1] for e in c["_events"]]
        assert ts == sorted(ts) and len(set(ts)) == len(ts)
        assert acts[-1] in domain.end_activities()
        for con in domain.CONSTRAINTS:
            cid = con["id"]
            activating = con["source"] if con["template"] == "AlternateResponse" else con["target"]
            assert acts.count(activating) == (1 if c["_activated"][cid] else 0)
            assert acts.count(con["source"]) <= 1 and acts.count(con["target"]) <= 1
            assert (",".join(rules_fired(domain, c, level, cid)) or "none") == c[f"{cid}_rules"]
            # The observed outcome follows the planted condition, except in the noisy traces
            assert (c[f"{cid}_observed"] != c[f"{cid}_clean"]) == (c[f"{cid}_noise"] != "none")


def write_log(domain, cases, attributes, path):
    tz = dt.timezone(dt.timedelta(hours=1))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([ACT, TIME, RES, ROLE, CASE] + [a if a in domain.EVENT_ATTRIBUTES else "case:" + a for a in attributes])
        for c in sorted(cases, key=lambda c: c["CaseID"]):
            for a, t, res in c["_events"]:
                ts = t.replace(tzinfo=tz).astimezone(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S+00:00")
                # An event attribute is recorded only on its event; case attributes on every event
                values = []
                for x in attributes:
                    v = c.get(x)
                    if x in domain.EVENT_ATTRIBUTES and domain.EVENT_ATTRIBUTES[x] != a:
                        v = None
                    values.append("" if v is None else v)
                w.writerow([a, ts, res, domain.ROLES[a][0], c["CaseID"]] + values)


def planted_json(domain, level):
    out = {"description": f"Planted activation conditions of the synthetic {domain.name} logs with complexity {level} "
                          "(distinct predicates per constraint). A constraint is activated if at least one rule holds; "
                          "a rule holds if all of its predicates hold.",
           "constraints": {}}
    for cid, rules in domain.PLANTED[level].items():
        out["constraints"][cid] = {"rules": {
            r: [{"attribute": a if a in domain.EVENT_ATTRIBUTES else "case:" + a, "operator": o, "value": v}
                for a, o, v in preds] for r, preds in rules.items()}}
    return out


def characteristics(domain, cases):
    traces = [tuple(e[0] for e in c["_events"]) for c in cases]
    out = {"traces": len(traces), "events": sum(map(len, traces)), "activities": len({a for t in traces for a in t}),
           "variants": len(set(traces)), "mean_trace_length": round(sum(map(len, traces)) / len(traces), 2)}
    for con in domain.CONSTRAINTS:
        cid = con["id"]
        activated, holding = domain.QUOTAS[cid]
        out[f"{cid}_activated_share"] = activated / N
        out[f"{cid}_holds_share_of_activated"] = holding / activated
    return out


def generate(domain_name, out, seed, verbose=True):
    """Generate all logs of the grid of one domain for one seed into the folder out."""
    domain = DOMAINS[domain_name]()
    os.makedirs(out, exist_ok=True)
    constraints = {
        "constraints": [{"id": con["id"], "template": con["template"], "type": "Binary",
                         "source": [con["source"]], "target": [con["target"]]} for con in domain.CONSTRAINTS],
        "irrelevant_columns": [ACT, TIME, RES, ROLE, CASE],
        "discrete_numeric_columns": [],
        "decision_tree": {"max_depth": 6, "min_samples": 10}}
    with open(os.path.join(out, "constraints_grid.json"), "w", encoding="utf-8") as f:
        json.dump(constraints, f, indent=2)
    stats = {}
    for level in COMPLEXITY_LEVELS:
        rng = stream(seed, domain.name, "base", level)
        folder = os.path.join(out, f"c{level}")
        os.makedirs(folder, exist_ok=True)
        base = generate_base(domain, level, rng)
        add_events(domain, base, level, rng)
        add_distractors(domain, base, stream(seed, domain.name, "distractors", level))
        order = noise_order(domain, base, stream(seed, domain.name, "noise-order", level))
        noisy = {}
        for percent in NOISE_LEVELS:
            noisy[percent] = apply_noise(domain, base, order, percent, stream(seed, domain.name, "noise-events", level, percent))
            verify(domain, noisy[percent], level, percent)
            for d in DISTRACTOR_LEVELS:
                write_log(domain, noisy[percent], domain.RULE_ATTRIBUTES[level] + domain.DISTRACTORS[d],
                          os.path.join(folder, f"event_log_c{level}_d{d}_n{percent:02d}.csv"))
        cids = list(domain.QUOTAS)
        with open(os.path.join(folder, f"ground_truth_c{level}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            header = [CASE, "Stratum"] + [f"{cid}_{x}" for cid in cids for x in ("rules_fired", "clean_outcome")]
            header += [f"{cid}_noise{p:02d}" for p in NOISE_LEVELS[1:] for cid in cids]
            w.writerow(header)
            by_level = {p: {c["CaseID"]: c for c in noisy[p]} for p in NOISE_LEVELS}
            for c in sorted(base, key=lambda c: c["CaseID"]):
                row = [c["CaseID"], c["_stratum"]] + [c[f"{cid}_{x}"] for cid in cids for x in ("rules", "clean")]
                row += [by_level[p][c["CaseID"]][f"{cid}_noise"] for p in NOISE_LEVELS[1:] for cid in cids]
                w.writerow(row)
        with open(os.path.join(folder, f"ground_truth_conditions_c{level}.json"), "w", encoding="utf-8") as f:
            json.dump(planted_json(domain, level), f, indent=2)
        stats[level] = characteristics(domain, noisy[0])
        if verbose:
            rules = {cid: dict(Counter(c[f"{cid}_rules"] for c in base)) for cid in cids}
            print(f"{domain.name} complexity {level}: logs written to {folder}; {stats[level]}; rules fired {rules}")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--domain", choices=sorted(DOMAINS), required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", help="output folder (default: datasets/synthetic/<domain>/seed<seed>)")
    args = parser.parse_args()
    generate(args.domain, args.out or os.path.join("datasets", "synthetic", args.domain, f"seed{args.seed}"), args.seed)


if __name__ == "__main__":
    main()
