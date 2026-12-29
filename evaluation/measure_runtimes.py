"""Measure the run time of the approach (Steps 1-4, all constraints of a log) for the paper.

Usage (from the repository root):
    python evaluation/measure_runtimes.py [--repeats 3]

Times one synthetic log per dataset (the hardest configuration: 6 predicates, 6 distractors,
20% noise, seed 2026), BPIC19, and BPIC17-offer. Loading the log is timed separately from the
analysis. Each analysis runs in a temporary folder, so the repository's output/ is not touched.
The time includes writing the decision trees as PDF files.
"""
import argparse, contextlib, glob, io, os, platform, statistics, sys, tempfile, time, warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")
from load_data import load_data_function            # noqa: E402
from check_conformance import check_conformance_function  # noqa: E402

def constraints_for(seed_dir):
    hits = sorted(glob.glob(os.path.join(seed_dir, "constraints*grid.json")))
    if not hits:
        raise SystemExit(f"no constraints file in {seed_dir}")
    return hits[0]

LOGS = []
for name, seed_dir in [("customs", "datasets/synthetic/grid/seed2026"),
                       ("healthcare", "datasets/synthetic/healthcare/seed2026"),
                       ("finance", "datasets/synthetic/finance/seed2026")]:
    sd = os.path.join(ROOT, seed_dir)
    LOGS.append((f"{name} (c6_d6_n20)", os.path.join(sd, "c6", "event_log_c6_d6_n20.csv"), constraints_for(sd)))
LOGS += [("BPIC19", os.path.join(ROOT, "datasets/BPIC19/event_log_BPIC19.csv"), os.path.join(ROOT, "datasets/BPIC19/constraints_BPIC19.json")),
         ("BPIC17-offer", os.path.join(ROOT, "datasets/BPIC17/event_log_BPIC17_offer.csv"), os.path.join(ROOT, "datasets/BPIC17/constraints_BPIC17_offer.json"))]

def hardware():
    info = {"OS": platform.platform(), "Processor": platform.processor() or platform.machine(),
            "Logical CPUs": os.cpu_count(), "Python": platform.python_version()}
    try:
        import psutil
        info["RAM (GB)"] = round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        info["RAM (GB)"] = "install psutil to report"
    return info

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--repeats", type=int, default=3); a = ap.parse_args()
    for k, v in hardware().items():
        print(f"{k}: {v}")
    print()
    print(f"{'Log':<26}{'traces':>8}{'events':>10}{'load (s)':>10}{'analysis median (s)':>21}{'runs (s)':>24}")
    for label, log_path, cons_path in LOGS:
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            logs, constraints, irrelevant, discrete, selection, tree = load_data_function(log_path, cons_path)
        load = time.perf_counter() - t0
        name = os.path.splitext(os.path.basename(log_path))[0]
        runs = []
        for _ in range(a.repeats):
            cwd = os.getcwd()
            with tempfile.TemporaryDirectory() as tmp:
                os.chdir(tmp)
                try:
                    t0 = time.perf_counter()
                    with contextlib.redirect_stdout(io.StringIO()):
                        check_conformance_function(logs, constraints, "2", irrelevant, discrete, selection, name, tree)
                    runs.append(time.perf_counter() - t0)
                finally:
                    os.chdir(cwd)
        n_traces = logs["case:concept:name"].nunique()
        print(f"{label:<26}{n_traces:>8}{len(logs):>10}{load:>10.1f}{statistics.median(runs):>21.1f}{', '.join(f'{r:.1f}' for r in runs):>24}")

if __name__ == "__main__":
    main()
