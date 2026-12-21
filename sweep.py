#!/usr/bin/env python3
"""Noise sweeps: classification accuracy against device noise, over many seeds.

Runs the C++ simulator (bnn_sim) once per (noise level, seed), reads the analog MTJ
accuracy from its output, and writes for every swept parameter:

  sweep_results/<param>_raw.csv         one row per run: value, seed, correct, total, accuracy
  sweep_results/<param>_summary.csv     one row per value: mean, std, 95% confidence interval,
                                        drop from the noise-free accuracy
  sweep_results/<param>_thresholds.csv  largest value whose mean drop stays below 1, 2 and 5
                                        percentage points (the robustness targets of the
                                        Milestone 1 report, Section 4)
  sweep_results/<param>.png             accuracy-versus-noise curve with the 95% interval

Two parameters can be swept, one at a time, with the other held at zero:
  sigma  lognormal resistance variation, the standard deviation of ln R (0.2 ~ 20%)
  p      bit-flip probability (bit-error rate), per device or per weight (--flip-mode)

Examples, from the repository root after building the simulator:

  # Quick check on the 100 reference images committed to the repository
  python3 sweep.py --seeds 5

  # Full run on all 10,000 MNIST test images (after export_full_test.py)
  python3 sweep.py --test-dir full_test

  # One parameter, custom values
  python3 sweep.py --param p --values 0 0.001 0.01 0.1 --flip-mode weight

The default grids cover the ranges of the report (resistance variation 0-20%, bit-error
rate 0-10%) and continue past them, to show where accuracy breaks down; 30 seeds per point
with 95% confidence intervals, as in the report. Only the Python standard
library is needed for the CSV files; the plot also needs matplotlib.
"""

import argparse
import concurrent.futures
import csv
import math
import os
import re
import statistics
import subprocess
import sys

DEFAULT_VALUES = {
    "sigma": [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50],
    "p": [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20],
}
AXIS_LABELS = {
    "sigma": "Resistance variation sigma (std of ln R)",
    "p": "Bit-error rate p",
}
DROP_LIMITS_PP = (1.0, 2.0, 5.0)

# Two-sided 95% Student t critical values for df = 1..30; 1.96 above that.
_T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]

ACCURACY_RE = re.compile(r"Classification accuracy:\s+(\d+)\s*/\s*(\d+)")


def t95(df):
    if df < 1:
        return float("nan")
    return _T95[df - 1] if df <= len(_T95) else 1.96


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sweep device noise and measure BNN accuracy with bnn_sim.")
    parser.add_argument("--binary", default=os.path.join("simulator_core", "build", "bnn_sim"),
                        help="path to the bnn_sim executable (default: %(default)s)")
    parser.add_argument("--layer1", default="layer1_weights_bin.csv",
                        help="layer 1 weights (default: %(default)s)")
    parser.add_argument("--layer2", default="layer2_weights_bin.csv",
                        help="layer 2 weights (default: %(default)s)")
    parser.add_argument("--test-dir", default=".",
                        help="folder with the test vectors: '.' for the 100 committed "
                             "images, 'full_test' for all 10,000 (default: %(default)s)")
    parser.add_argument("--param", choices=["sigma", "p", "both"], default="both",
                        help="parameter to sweep (default: %(default)s)")
    parser.add_argument("--values", type=float, nargs="+",
                        help="noise levels to run; only with a single --param")
    parser.add_argument("--seeds", type=int, default=30,
                        help="seeds per noise level (default: %(default)s)")
    parser.add_argument("--first-seed", type=int, default=1,
                        help="first seed; seeds are consecutive (default: %(default)s)")
    parser.add_argument("--flip-mode", choices=["cell", "weight"], default="cell",
                        help="bit-flip mode for the p sweep (default: %(default)s)")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1,
                        help="simulator runs in parallel (default: number of CPUs)")
    parser.add_argument("--out", default="sweep_results",
                        help="output folder (default: %(default)s)")
    parser.add_argument("--no-plot", action="store_true", help="skip the PNG plots")
    args = parser.parse_args()

    if args.values is not None and args.param == "both":
        parser.error("--values needs a single --param (sigma or p)")
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    if args.first_seed < 0:
        parser.error("--first-seed must be non-negative")
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    for value in args.values or []:
        if not math.isfinite(value) or value < 0:
            parser.error("--values must be finite and non-negative")
        if args.param == "p" and value > 1:
            parser.error("p values must be in [0, 1]")
    return args


def run_once(args, param, value, seed):
    """Runs bnn_sim once and returns (correct, total) of the analog MTJ model."""
    cmd = [args.binary, args.layer1, args.layer2, args.test_dir,
           "--" + param, repr(value), "--seed", str(seed)]
    if param == "p":
        cmd += ["--flip-mode", args.flip_mode]
    result = subprocess.run(cmd, capture_output=True, text=True)
    out = result.stdout
    # The first accuracy line is the ideal integer model; the analog MTJ model's
    # line comes after the "Analog MTJ inference" header.
    header = out.find("Analog MTJ inference")
    match = ACCURACY_RE.search(out, header) if header >= 0 else None
    if result.returncode != 0 or match is None:
        raise RuntimeError(
            "bnn_sim failed for {}={} seed={} (exit code {}):\n{}{}".format(
                param, value, seed, result.returncode, out[-2000:], result.stderr[-2000:]))
    return int(match.group(1)), int(match.group(2))


def summarize(rows):
    """rows: list of (value, seed, correct, total). Returns one dict per value."""
    by_value = {}
    for value, _seed, correct, total in rows:
        by_value.setdefault(value, []).append(100.0 * correct / total)
    summary = []
    for value in sorted(by_value):
        accs = by_value[value]
        n = len(accs)
        mean = statistics.fmean(accs)
        std = statistics.stdev(accs) if n > 1 else 0.0
        half = t95(n - 1) * std / math.sqrt(n) if n > 1 else 0.0
        summary.append({"value": value, "n_seeds": n, "mean_accuracy": mean,
                        "std": std, "ci95_low": mean - half, "ci95_high": mean + half})
    baseline = summary[0]["mean_accuracy"] if summary and summary[0]["value"] == 0 else None
    for entry in summary:
        entry["drop_pp"] = (baseline - entry["mean_accuracy"]) if baseline is not None else None
    return summary


def thresholds(summary):
    """Largest value whose mean drop stays below each limit (None if no value does)."""
    result = []
    for limit in DROP_LIMITS_PP:
        best = None
        for entry in summary:
            if entry["drop_pp"] is None:
                continue
            if entry["drop_pp"] < limit:
                best = entry["value"]
            else:
                break  # the curve is read from low noise upward; stop at the first failure
        result.append({"drop_limit_pp": limit, "largest_value": best})
    return result


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot(path, param, summary, args, total_images):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not installed: skipped " + path)
        return
    xs = [e["value"] for e in summary]
    ys = [e["mean_accuracy"] for e in summary]
    lo = [e["ci95_low"] for e in summary]
    hi = [e["ci95_high"] for e in summary]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.fill_between(xs, lo, hi, alpha=0.25, label="95% confidence interval")
    ax.plot(xs, ys, marker="o", label="mean accuracy")
    if summary[0]["value"] == 0:
        base = summary[0]["mean_accuracy"]
        for limit, style in zip(DROP_LIMITS_PP, (":", "--", "-.")):
            ax.axhline(base - limit, color="gray", linestyle=style, linewidth=1,
                       label="{:g} point drop".format(limit))
    xlabel = AXIS_LABELS[param]
    if param == "p":
        xlabel += " ({} flips)".format(args.flip_mode)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("BNN 784-256-10 on MTJ crossbar: {} images, {} seeds per point".format(
        total_images, args.seeds))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("  wrote " + path)


def sweep(args, param, values):
    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    # A zero noise level is deterministic: run it once and count it for every seed.
    jobs = [(v, s) for v in values for s in (seeds[:1] if v == 0 else seeds)]
    print("Sweeping {} over {} values, {} seeds each ({} runs, {} in parallel)".format(
        param, len(values), args.seeds, len(jobs), args.jobs))

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(run_once, args, param, v, s): (v, s) for v, s in jobs}
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            value, seed = futures[future]
            correct, total = future.result()
            if value == 0:
                rows += [(value, s, correct, total) for s in seeds]
            else:
                rows.append((value, seed, correct, total))
            if done % 25 == 0 or done == len(jobs):
                print("  {}/{} runs done".format(done, len(jobs)))
    rows.sort()
    total_images = rows[0][3]

    base = os.path.join(args.out, param)
    write_csv(base + "_raw.csv", ["value", "seed", "correct", "total", "accuracy"],
              [{"value": v, "seed": s, "correct": c, "total": t,
                "accuracy": round(100.0 * c / t, 4)} for v, s, c, t in rows])
    summary = summarize(rows)
    write_csv(base + "_summary.csv",
              ["value", "n_seeds", "mean_accuracy", "std", "ci95_low", "ci95_high", "drop_pp"],
              [{k: (round(x, 4) if isinstance(x, float) else x) for k, x in e.items()}
               for e in summary])
    limits = thresholds(summary)
    write_csv(base + "_thresholds.csv", ["drop_limit_pp", "largest_value"], limits)
    print("  wrote {0}_raw.csv, {0}_summary.csv, {0}_thresholds.csv".format(base))

    print("\n  {:>8}  {:>9}  {:>17}  {:>8}".format(param, "mean (%)", "95% CI", "drop (pp)"))
    for e in summary:
        drop = "" if e["drop_pp"] is None else "{:.2f}".format(e["drop_pp"])
        print("  {:>8g}  {:>9.2f}  {:>7.2f} - {:<7.2f}  {:>8}".format(
            e["value"], e["mean_accuracy"], e["ci95_low"], e["ci95_high"], drop))
    for t in limits:
        value = "none of the tested values" if t["largest_value"] is None else "{:g}".format(
            t["largest_value"])
        print("  Largest {} with a mean drop below {:g} points: {}".format(
            param, t["drop_limit_pp"], value))
    if total_images < 1000:
        print("  Note: only {} test images; use --test-dir full_test for the real result.".format(
            total_images))

    if not args.no_plot:
        plot(base + ".png", param, summary, args, total_images)
    print()


def main():
    args = parse_args()
    if not os.path.isfile(args.binary):
        sys.exit("bnn_sim not found at '{}'. Build it first:\n"
                 "  cmake -S simulator_core -B simulator_core/build\n"
                 "  cmake --build simulator_core/build".format(args.binary))
    os.makedirs(args.out, exist_ok=True)
    params = ["sigma", "p"] if args.param == "both" else [args.param]
    for param in params:
        values = sorted(set(args.values if args.values is not None else DEFAULT_VALUES[param]))
        try:
            sweep(args, param, values)
        except RuntimeError as e:
            sys.exit(str(e))


if __name__ == "__main__":
    main()
