"""Evaluate a calibration log (docs/calibration-log.md) into docs/results/.

    python scripts/evaluate.py [CSV] [--out DIR]

CSV defaults to backend/calibration/calibration_log.csv, DIR to docs/results/.

Writes:
  results.md             every number below, each with the count of rows
                         it came from
  distance_histogram.png genuine vs impostor face-distance distributions
  far_frr.png            FAR and FRR against the acceptance threshold

Computed:
  * face distances from frame rows (result column empty) with a
    face_distance, split by the trial column: "genuine" vs "impostor" /
    "impostor:<name>". A frame is ACCEPTED at threshold t when
    distance <= t, the rule escalation.py applies (GOOD at MATCH_DISTANCE,
    not BAD up to MISMATCH_DISTANCE).
      FAR(t) = impostor frames accepted / impostor frames
      FRR(t) = genuine frames rejected  / genuine frames
    on t = 0.40, 0.42, ..., 0.70, at the current MATCH_DISTANCE /
    MISMATCH_DISTANCE, and the equal error rate over every observed
    distance;
  * challenge pass rate per prompt, split by source (join / in-call) and
    trial, from result rows (debug_passed / debug_failed are counted
    separately and excluded from rates);
  * scoring_ms median, p95 (nearest rank) and max per source.

Only what is in the CSV is reported. A metric with no rows behind it is
written as "no data": nothing is estimated, interpolated or filled in.
"""
import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
REPO = BACKEND.parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import escalation  # noqa: E402  (thresholds: the one place they live)

DEFAULT_CSV = BACKEND / "calibration" / "calibration_log.csv"
DEFAULT_OUT = REPO / "docs" / "results"

# 0.40, 0.42, ..., 0.70 (integer steps: no float drift in the grid).
THRESHOLDS = tuple(round(0.40 + 0.02 * i, 2) for i in range(16))
CURRENT = (
    ("MATCH_DISTANCE", escalation.MATCH_DISTANCE),
    ("MISMATCH_DISTANCE", escalation.MISMATCH_DISTANCE),
)

FRAME_SOURCES = ("join", "monitor", "challenge")
RESULT_SOURCE_LABELS = {"join": "join", "challenge_result": "in-call"}
DEBUG_RESULTS = ("debug_passed", "debug_failed")
NO_DATA = "no data"
UNLABELLED = "(unlabelled)"

# Reference categorical slots 1 and 2 (validated: CVD dE 26.6 on white).
COLOR_GENUINE = "#257de0"
COLOR_IMPOSTOR = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"


# ── Loading ──────────────────────────────────────────────────────────────────

def load_rows(path):
    """Every row as a dict of stripped strings. Columns missing from an older
    file (e.g. no trial column) read as ""."""
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return [{k: (v or "").strip() for k, v in row.items() if k is not None}
                for row in reader]


def _float(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def is_result_row(row):
    return bool(row.get("result"))


def trial_class(trial):
    """"genuine", "impostor", or None (other labels and unlabelled rows are
    not used for FAR/FRR)."""
    trial = (trial or "").strip().lower()
    if trial == "genuine":
        return "genuine"
    if trial == "impostor" or trial.startswith("impostor:"):
        return "impostor"
    return None


def distance_sets(rows):
    """(genuine distances, impostor distances, frame rows with a distance
    but no genuine/impostor label)."""
    genuine, impostor, unlabelled = [], [], 0
    for row in rows:
        if is_result_row(row):
            continue
        distance = _float(row.get("face_distance"))
        if distance is None:
            continue
        cls = trial_class(row.get("trial"))
        if cls == "genuine":
            genuine.append(distance)
        elif cls == "impostor":
            impostor.append(distance)
        else:
            unlabelled += 1
    return genuine, impostor, unlabelled


# ── Face distance metrics ────────────────────────────────────────────────────

def far_frr(genuine, impostor, threshold):
    """(FAR, FRR) at `threshold`; either is None when its set is empty."""
    far = (sum(1 for d in impostor if d <= threshold) / len(impostor)) if impostor else None
    frr = (sum(1 for d in genuine if d > threshold) / len(genuine)) if genuine else None
    return far, frr


def equal_error_rate(genuine, impostor):
    """The threshold where FAR and FRR are closest, over every observed
    distance and the grid: {"threshold", "far", "frr", "eer"} with
    eer = (far + frr) / 2, or None without both sets. Ties go to the lowest
    threshold."""
    if not genuine or not impostor:
        return None
    best = None
    for t in sorted(set(genuine) | set(impostor) | set(THRESHOLDS)):
        far, frr = far_frr(genuine, impostor, t)
        gap = abs(far - frr)
        if best is None or gap < best[0] - 1e-12:
            best = (gap, t, far, frr)
    _, t, far, frr = best
    return {"threshold": t, "far": far, "frr": frr, "eer": (far + frr) / 2}


# ── Challenges ───────────────────────────────────────────────────────────────

def challenge_table(rows):
    """[{prompt, source, trial, n, passed, rate, details, debug}] for result
    rows, grouped by (prompt, source label, trial). `n` excludes debug
    results, which are counted in `debug`."""
    groups = defaultdict(lambda: {"details": Counter(), "debug": 0})
    for row in rows:
        if not is_result_row(row):
            continue
        source = RESULT_SOURCE_LABELS.get(row.get("source"))
        if source is None:
            continue
        key = (row.get("prompt") or "(none)", source, row.get("trial") or UNLABELLED)
        if row["result"] in DEBUG_RESULTS:
            groups[key]["debug"] += 1
        else:
            groups[key]["details"][row["result"]] += 1
    table = []
    for (prompt, source, trial), group in sorted(groups.items()):
        n = sum(group["details"].values())
        passed = group["details"].get("passed", 0)
        table.append({
            "prompt": prompt, "source": source, "trial": trial,
            "n": n, "passed": passed, "rate": (passed / n) if n else None,
            "details": dict(group["details"]), "debug": group["debug"],
        })
    return table


# ── Scoring time ─────────────────────────────────────────────────────────────

def percentile_nearest_rank(values, q):
    """The nearest-rank percentile (q in 0..100): the ceil(q/100 * n)-th
    smallest value. An observed value, never interpolated."""
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100.0 * len(ordered)))
    return ordered[rank - 1]


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    return ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def scoring_stats(rows):
    """{source: {n, median, p95, max}} over frame rows with a scoring_ms."""
    by_source = defaultdict(list)
    for row in rows:
        if is_result_row(row):
            continue
        ms = _float(row.get("scoring_ms"))
        if ms is not None and row.get("source"):
            by_source[row["source"]].append(ms)
    return {
        source: {
            "n": len(values),
            "median": median(values),
            "p95": percentile_nearest_rank(values, 95),
            "max": max(values),
        }
        for source, values in sorted(by_source.items())
    }


# ── Charts ───────────────────────────────────────────────────────────────────

def _pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })
    return plt


GUIDE_LABELS = {"MATCH_DISTANCE": "match", "MISMATCH_DISTANCE": "mismatch"}


def _threshold_guides(ax):
    # Staggered heights so two close thresholds never print over each other.
    for k, (name, value) in enumerate(CURRENT):
        ax.axvline(value, color=INK_2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.annotate(f"{GUIDE_LABELS.get(name, name)} {value:.2f}", xy=(value, 0.99 - 0.07 * k),
                    xycoords=("data", "axes fraction"), xytext=(4, 0),
                    textcoords="offset points", va="top", fontsize=8, color=INK_2)


def _legend_above(ax):
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2,
              borderaxespad=0.2)


def plot_histogram(genuine, impostor, path):
    """Overlaid genuine / impostor distance histograms on shared bins.
    Returns True if written."""
    plt = _pyplot()
    if plt is None or not (genuine or impostor):
        return False
    values = genuine + impostor
    low = math.floor(min(values) / 0.02) * 0.02
    high = math.ceil(max(values) / 0.02) * 0.02 + 0.02
    bins = [round(low + 0.02 * i, 4) for i in range(int(round((high - low) / 0.02)) + 1)]

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for data, color, label in ((genuine, COLOR_GENUINE, "genuine"),
                               (impostor, COLOR_IMPOSTOR, "impostor")):
        if not data:
            continue
        ax.hist(data, bins=bins, color=color, alpha=0.22, edgecolor="none")
        ax.hist(data, bins=bins, histtype="step", color=color, linewidth=2,
                label=f"{label} (n={len(data)} frames)")
    _threshold_guides(ax)
    ax.set_xlabel("dlib face distance to the enrolled encoding")
    ax.set_ylabel("frames")
    ax.set_title("Face distance: genuine vs impostor", loc="left", fontsize=12, pad=24)
    _legend_above(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def plot_far_frr(genuine, impostor, eer, path):
    """FAR and FRR across THRESHOLDS. Returns True if written."""
    plt = _pyplot()
    if plt is None or not genuine or not impostor:
        return False
    fars, frrs = zip(*(far_frr(genuine, impostor, t) for t in THRESHOLDS))
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for series, color, label in ((fars, COLOR_IMPOSTOR, "FAR"), (frrs, COLOR_GENUINE, "FRR")):
        ax.plot(THRESHOLDS, series, color=color, linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1.2, label=label, zorder=3)
        ax.annotate(label, xy=(THRESHOLDS[-1], series[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    if eer is not None and THRESHOLDS[0] <= eer["threshold"] <= THRESHOLDS[-1]:
        ax.plot([eer["threshold"]], [eer["eer"]], marker="D", markersize=7, color=INK,
                linestyle="none", zorder=4)
        ax.annotate(f"EER {eer['eer']:.3f} at {eer['threshold']:.4f}",
                    xy=(eer["threshold"], eer["eer"]), xytext=(8, 8),
                    textcoords="offset points", fontsize=8, color=INK,
                    bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none"})
    _threshold_guides(ax)
    ax.set_xlim(THRESHOLDS[0] - 0.01, THRESHOLDS[-1] + 0.03)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("acceptance threshold (accept when distance <= threshold)")
    ax.set_ylabel("rate")
    ax.set_title(f"FAR / FRR (impostor n={len(impostor)}, genuine n={len(genuine)} frames)",
                 loc="left", fontsize=12, pad=24)
    _legend_above(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


# ── Report ───────────────────────────────────────────────────────────────────

def _pct(value):
    return NO_DATA if value is None else f"{value * 100:.1f}%"


def _ms(value):
    return f"{value:.1f}"


def summarise(rows):
    genuine, impostor, unlabelled = distance_sets(rows)
    return {
        "rows": len(rows),
        "frame_rows": sum(1 for r in rows if not is_result_row(r)),
        "result_rows": sum(1 for r in rows if is_result_row(r)),
        "genuine": genuine,
        "impostor": impostor,
        "unlabelled_distances": unlabelled,
        "grid": [(t, *far_frr(genuine, impostor, t)) for t in THRESHOLDS],
        "current": [(name, t, *far_frr(genuine, impostor, t)) for name, t in CURRENT],
        "eer": equal_error_rate(genuine, impostor),
        "challenges": challenge_table(rows),
        "scoring": scoring_stats(rows),
    }


def render_markdown(summary, csv_name, charts, generated_at):
    g, i = summary["genuine"], summary["impostor"]
    lines = [
        "# Evaluation results",
        "",
        f"Generated {generated_at} by `backend/scripts/evaluate.py` from `{csv_name}`.",
        "Every figure comes from that file; a metric without rows behind it says "
        f"\"{NO_DATA}\". Frames from one session are not independent samples, so treat "
        "rates as descriptive of this data set.",
        "",
        "## Data",
        "",
        "| What | Rows |",
        "|---|---|",
        f"| All rows | {summary['rows']} |",
        f"| Frame rows | {summary['frame_rows']} |",
        f"| Result rows (one per resolved challenge) | {summary['result_rows']} |",
        f"| Genuine frames with a face distance (`trial` = `genuine`) | {len(g)} |",
        f"| Impostor frames with a face distance (`trial` = `impostor` / `impostor:*`) | {len(i)} |",
        f"| Frames with a face distance but another or no `trial` (not used for FAR/FRR) | {summary['unlabelled_distances']} |",
        "",
        "## Face distance",
        "",
        "A frame is accepted at threshold t when its distance is <= t. "
        "FAR = impostor frames accepted / impostor frames; FRR = genuine frames rejected / genuine frames.",
        "",
    ]
    if charts.get("histogram"):
        lines += ["![Face distance histogram](distance_histogram.png)", ""]
    for label, data in (("Genuine", g), ("Impostor", i)):
        if data:
            lines.append(
                f"- {label}: n = {len(data)} frames, min {min(data):.4f}, median {median(data):.4f}, "
                f"max {max(data):.4f}"
            )
        else:
            lines.append(f"- {label}: {NO_DATA} (0 frames)")
    lines += ["", "### Current thresholds", "",
              "| Threshold | Value | FAR | FRR |", "|---|---|---|---|"]
    for name, t, far, frr in summary["current"]:
        far_cell = f"{_pct(far)} ({sum(1 for d in i if d <= t)} of {len(i)})" if i else NO_DATA
        frr_cell = f"{_pct(frr)} ({sum(1 for d in g if d > t)} of {len(g)})" if g else NO_DATA
        lines.append(f"| `{name}` | {t:.2f} | {far_cell} | {frr_cell} |")

    lines += ["", "### Equal error rate", ""]
    eer = summary["eer"]
    if eer is None:
        lines.append(f"{NO_DATA}: needs both genuine and impostor frames "
                     f"(have {len(g)} genuine, {len(i)} impostor).")
    else:
        lines.append(
            f"EER {_pct(eer['eer'])} at threshold {eer['threshold']:.4f} "
            f"(FAR {_pct(eer['far'])}, FRR {_pct(eer['frr'])}), from {len(g)} genuine and "
            f"{len(i)} impostor frames. Searched over every observed distance and the grid "
            "below; ties take the lowest threshold."
        )

    lines += ["", "### FAR / FRR by threshold", ""]
    if charts.get("far_frr"):
        lines += ["![FAR and FRR by threshold](far_frr.png)", ""]
    lines += [f"From {len(i)} impostor and {len(g)} genuine frames.", "",
              "| Threshold | FAR | Impostor accepted | FRR | Genuine rejected |",
              "|---|---|---|---|---|"]
    for t, far, frr in summary["grid"]:
        acc = f"{sum(1 for d in i if d <= t)} / {len(i)}" if i else NO_DATA
        rej = f"{sum(1 for d in g if d > t)} / {len(g)}" if g else NO_DATA
        lines.append(f"| {t:.2f} | {_pct(far)} | {acc} | {_pct(frr)} | {rej} |")

    lines += ["", "## Challenge pass rate", "",
              "One result row per resolved challenge. `source` is `join` for the join check and "
              "`in-call` for challenges on `/call/monitor`. Debug-gate results are excluded from "
              "the rate and counted separately.", ""]
    if not summary["challenges"]:
        lines.append(f"{NO_DATA}: no result rows.")
    else:
        lines += ["| Prompt | Source | Trial | Passed | Rows | Pass rate | Results | Debug rows |",
                  "|---|---|---|---|---|---|---|---|"]
        for row in summary["challenges"]:
            details = ", ".join(f"{k} {v}" for k, v in sorted(row["details"].items())) or "-"
            lines.append(
                f"| `{row['prompt']}` | {row['source']} | {row['trial']} | {row['passed']} | "
                f"{row['n']} | {_pct(row['rate'])} | {details} | {row['debug']} |"
            )

    lines += ["", "## Scoring time", "",
              "`scoring_ms` is wall time inside `score_frame()`. p95 is the nearest-rank value "
              "(an observed row, not interpolated).", ""]
    if not summary["scoring"]:
        lines.append(f"{NO_DATA}: no frame rows with `scoring_ms`.")
    else:
        lines += ["| Source | Rows | Median ms | p95 ms | Max ms |", "|---|---|---|---|---|"]
        for source, s in summary["scoring"].items():
            lines.append(f"| `{source}` | {s['n']} | {_ms(s['median'])} | {_ms(s['p95'])} | {_ms(s['max'])} |")

    if not charts.get("histogram") or not charts.get("far_frr"):
        missing = [name for name, key in (("distance_histogram.png", "histogram"),
                                           ("far_frr.png", "far_frr")) if not charts.get(key)]
        lines += ["", "## Charts not written", "",
                  f"{', '.join(missing)}: not enough labelled distances (the FAR/FRR curve needs "
                  "both genuine and impostor frames), or matplotlib is not installed."]
    return "\n".join(lines) + "\n"


def evaluate(csv_path, out_dir, generated_at=None):
    """Run the whole evaluation. Returns the summary dict."""
    csv_path, out_dir = Path(csv_path), Path(out_dir)
    rows = load_rows(csv_path)
    summary = summarise(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("distance_histogram.png", "far_frr.png"):
        # Never leave a chart from an earlier data set next to new numbers.
        (out_dir / stale).unlink(missing_ok=True)
    charts = {
        "histogram": plot_histogram(summary["genuine"], summary["impostor"],
                                    out_dir / "distance_histogram.png"),
        "far_frr": plot_far_frr(summary["genuine"], summary["impostor"], summary["eer"],
                                out_dir / "far_frr.png"),
    }
    generated_at = generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    (out_dir / "results.md").write_text(
        render_markdown(summary, csv_path.name, charts, generated_at), encoding="utf-8",
    )
    summary["charts"] = charts
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("csv", nargs="?", default=str(DEFAULT_CSV), help="calibration CSV")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="output directory")
    args = parser.parse_args(argv)
    if not Path(args.csv).exists():
        parser.error(f"no such file: {args.csv} (set CALIBRATION_LOG=1 and run some sessions)")
    summary = evaluate(args.csv, args.out)
    print(f"{summary['rows']} rows -> {Path(args.out) / 'results.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
