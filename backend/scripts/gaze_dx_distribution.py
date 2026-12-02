"""Summarize gaze dx/dy pass/fail distribution from a backend server log.

Reads either line format the backend writes:

  GAZE_ATTEMPT session=.. index=.. attempt=1/2 result=FAIL detail=.. gaze_passed=False
      gaze_reason=no_x_movement dx=0.0412 dy=0.0100 x_required=True y_required=False ...
      (always on, from api/main.py _log_gaze_attempt)
  GAZE[1] baseline=(..) target=(..) dx=0.0412 dy=0.0100 GAZE_MOVEMENT_MIN_X=0.06 ...
      x_required=True y_required=False reason=no_x_movement
      (only with DEBUG_METRICS on, from _log_gaze_debug_metrics)

If a log has both formats for the same attempts, pass --format to pick one so
nothing is counted twice. Only the axis a target requires is graded against
GAZE_MOVEMENT_MIN_X/Y, so only required-axis values are summarized. The pass
or fail here is the GAZE decision alone, not the face check.

Usage:
  python scripts/gaze_dx_distribution.py server.log [--format attempt|debug]
"""
import argparse
import os
import re
import sys
from collections import Counter
from pathlib import Path

# attempt= in logs before per-sequence retries, sequence= after.
ATTEMPT = re.compile(r"GAZE_ATTEMPT .*?session=(\S+) index=(\d+) (?:attempt|sequence)=(\S+)")
DEBUG = re.compile(r"GAZE\[(\d+)\] baseline=\(")
FIELD = re.compile(r"\b(dx|dy|x_required|y_required|gaze_passed|reason|gaze_reason)=(\S+)")



def _cv_engine_minimum(name):
    """Read the configured threshold, with the source default as a fallback."""
    configured = os.getenv(name)
    if configured is not None:
        return float(configured)
    source = (Path(__file__).resolve().parents[1] / "cv_engine.py").read_text(encoding="utf-8")
    match = re.search(
        rf"^{name}\s*=\s*_positive_float_env\(['\"]{name}['\"],\s*([0-9.]+)",
        source,
        re.M,
    )
    if match is None:
        raise ValueError(f"Could not find default value for {name} in cv_engine.py")
    return float(match.group(1))


MIN_X = _cv_engine_minimum("GAZE_MOVEMENT_MIN_X")
MIN_Y = _cv_engine_minimum("GAZE_MOVEMENT_MIN_Y")


def _float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse(lines, fmt=None):
    rows = []
    attempts = Counter()
    for line in lines:
        attempt = ATTEMPT.search(line)
        debug = DEBUG.search(line)
        if attempt and fmt in (None, "attempt"):
            fields = dict(FIELD.findall(line))
            if fields.get("gaze_passed") not in ("True", "False"):
                continue  # refused before any gaze evaluation
            passed = fields["gaze_passed"] == "True"
            attempts[(attempt.group(1), attempt.group(2))] += 1
        elif debug and fmt in (None, "debug"):
            fields = dict(FIELD.findall(line))
            passed = fields.get("reason") == "pass"
        else:
            continue
        rows.append({
            "passed": passed,
            "dx": _float(fields.get("dx")),
            "dy": _float(fields.get("dy")),
            "x_required": fields.get("x_required") == "True",
            "y_required": fields.get("y_required") == "True",
        })
    return rows, attempts


def _quantiles(values):
    values = sorted(values)
    if not values:
        return "n=0"

    def q(fraction):
        return values[min(len(values) - 1, int(round(fraction * (len(values) - 1))))]

    return (
        f"n={len(values)} min={values[0]:.4f} p10={q(.1):.4f} p25={q(.25):.4f} "
        f"median={q(.5):.4f} p75={q(.75):.4f} p90={q(.9):.4f} max={values[-1]:.4f}"
    )


def report(rows, attempts, out=sys.stdout):
    print(f"gaze evaluations: {len(rows)} "
          f"(pass {sum(r['passed'] for r in rows)}, fail {sum(not r['passed'] for r in rows)})",
          file=out)
    for axis, required, minimum in (("dx", "x_required", MIN_X), ("dy", "y_required", MIN_Y)):
        graded = [r for r in rows if r[required] and r[axis] is not None]
        passes = [r[axis] for r in graded if r["passed"]]
        fails = [r[axis] for r in graded if not r["passed"]]
        print(f"\n{axis} on targets that require it (min {minimum}):", file=out)
        print(f"  PASS {_quantiles(passes)}", file=out)
        print(f"  FAIL {_quantiles(fails)}", file=out)
        # A FAIL can come from the OTHER axis; only count fails whose value
        # on this axis is itself below the minimum.
        below = [value for value in fails if value < minimum]
        for candidate in (minimum * 0.9, minimum * 0.8, minimum * 0.7):
            rescued = sum(1 for value in below if value >= candidate)
            print(f"  fails with {candidate:.3f} <= {axis} < {minimum}: {rescued}", file=out)
    if attempts:
        per_index = Counter(attempts.values())
        print("\nattempts per (session, index): "
              + ", ".join(f"{k} attempt(s): {v}" for k, v in sorted(per_index.items())),
              file=out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("log")
    parser.add_argument("--format", choices=("attempt", "debug"))
    args = parser.parse_args(argv)
    rows, attempts = parse(read_log_lines(args.log), args.format)
    report(rows, attempts)


def read_log_lines(path):
    """Log lines, whatever encoding the capture used: Windows PowerShell 5.1's
    Tee-Object writes UTF-16 LE with a BOM, PowerShell 7 and shells UTF-8."""
    raw = Path(path).read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16", errors="replace")
    else:
        text = raw.decode("utf-8-sig", errors="replace")
    return text.splitlines()


if __name__ == "__main__":
    main()
