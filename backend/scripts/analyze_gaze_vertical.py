"""Is the corner-based vertical gaze measure reliable enough for GAZE_VERTICAL_MODE=on?

Reads the GAZE_ATTEMPT lines the backend writes (api/main.py
_log_gaze_attempt) and uses the ones that carry the target and dy_signed:
any mode logs them, and GAZE_VERTICAL_MODE=shadow also shows straight
up/down targets. Attempts logged before those fields existed are counted
and skipped.

dy_signed is the median vertical gaze over the judged frames minus the
fixation baseline, in eye widths, positive = image-down. dy_peak_up and
dy_peak_down are the largest move each way, which is what "on" judges
against GAZE_MOVEMENT_MIN_Y.

Targets are grouped by their vertical part: up (y=-1), down (y=+1) and
horizontal-only (y=0). By default only attempts whose horizontal part
passed (or had none) are used: when the eyes never went sideways, the user
probably wasn't following the dot and their vertical reading says nothing.
--all-judged uses every evaluated attempt.

Reported:
  1. % of up/down attempts whose dy_signed has the correct sign
  2. dy_signed distribution for up, down and horizontal-only targets
  3. the smallest dy_signed threshold separating up/down from horizontal-only
     (or, when none does, the threshold with the fewest errors)
  4. what "on" would do at GAZE_MOVEMENT_MIN_Y: the share of genuine up/down
     attempts that pass, and the share of horizontal-only attempts that
     would pass a vertical target from noise alone
  5. reaction latency (reaction_ms) and reaction_too_fast rejections
  6. a verdict on whether "on" is justified

--calibration-only uses only the attempts of development calibration runs
(/dev/gaze-calibration: 8 each straight up, down, left, right per run,
logged with calibration=true); otherwise every attempt is used.

Usage:
  python scripts/analyze_gaze_vertical.py [logs/server.log] [--all-judged]
      [--calibration-only]
      [--min-samples 20] [--min-correct-sign 0.95] [--min-genuine-pass 0.90]
      [--max-noise-pass 0.05]
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gaze_dx_distribution import _cv_engine_minimum, read_log_lines  # noqa: E402

DEFAULT_LOG = Path(__file__).resolve().parents[1] / "logs" / "server.log"
ATTEMPT = re.compile(r"GAZE_ATTEMPT .*?session=(\S+) index=(\d+) attempt=(\S+)")
FIELD = re.compile(
    r"\b(target|gaze_reason|dy_signed|dy_peak_up|dy_peak_down|vertical_mode"
    r"|frames|target_frame_count|reaction_ms|calibration)=(\S+)"
)
TARGET = re.compile(r"\((-?[0-9.]+),(-?[0-9.]+)\)")
# The horizontal part did not pass: the user may not have been following.
NOT_FOLLOWED = {"no_x_movement", "reaction_too_fast"}
GROUPS = ("up", "down", "horizontal-only")


def _float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse(lines):
    """(rows, legacy count). One row per evaluated attempt with dy_signed."""
    rows, legacy = [], 0
    for line in lines:
        attempt = ATTEMPT.search(line)
        if not attempt:
            continue
        fields = dict(FIELD.findall(line))
        if "dy_signed" not in fields or "target" not in fields:
            legacy += 1
            continue
        target = TARGET.fullmatch(fields["target"])
        dy = _float(fields["dy_signed"])
        if target is None or dy is None:
            continue                     # refused, unreadable or not evaluated
        tx, ty = float(target.group(1)), float(target.group(2))
        rows.append({
            "session": attempt.group(1),
            "target": (tx, ty),
            "group": "up" if ty < -0.5 else "down" if ty > 0.5 else "horizontal-only",
            "straight": abs(tx) <= 0.5,
            "reason": fields.get("gaze_reason", "N/A"),
            "dy": dy,
            "peak_up": _float(fields.get("dy_peak_up")),
            "peak_down": _float(fields.get("dy_peak_down")),
            "mode": fields.get("vertical_mode", "N/A"),
            "frames": _float(fields.get("frames")),
            "target_frames": _float(fields.get("target_frame_count")),
            "reaction_ms": _float(fields.get("reaction_ms")),
            "calibration": fields.get("calibration") == "true",
        })
    return rows, legacy


def _quantiles(values):
    values = sorted(values)
    if not values:
        return "n=0"

    def q(fraction):
        return values[min(len(values) - 1, int(round(fraction * (len(values) - 1))))]

    return (
        f"n={len(values)} min={values[0]:+.4f} p10={q(.1):+.4f} p25={q(.25):+.4f} "
        f"median={q(.5):+.4f} p75={q(.75):+.4f} p90={q(.9):+.4f} max={values[-1]:+.4f}"
    )


def _share(part, whole):
    return part / whole if whole else None


def _pct(value):
    return "n/a" if value is None else f"{100 * value:.1f}%"


def separating_threshold(positives, negatives):
    """Classify 'value >= T' as positive. Returns (T, errors, perfect):
    the smallest T with no errors when the groups separate (just above
    max(negatives)), else the smallest T with the fewest errors."""
    if not positives or not negatives:
        return None, None, False
    if min(positives) > max(negatives):
        return max(negatives), 0, True
    candidates = sorted(set(positives) | set(negatives))
    best = None
    for threshold in candidates:
        errors = (
            sum(1 for v in positives if v < threshold)
            + sum(1 for v in negatives if v >= threshold)
        )
        if best is None or errors < best[1]:
            best = (threshold, errors)
    return best[0], best[1], False


def smallest_quiet_peak(noise_peaks, max_noise):
    """Smallest peak threshold T at which at most max_noise of the
    horizontal-only attempts reach T from noise alone."""
    if not noise_peaks:
        return None
    for threshold in sorted(set(noise_peaks)):
        above = sum(1 for v in noise_peaks if v > threshold)
        if above / len(noise_peaks) <= max_noise:
            return threshold
    return None


def analyze(rows, min_y, args):
    groups = {name: [r for r in rows if r["group"] == name] for name in GROUPS}
    up, down, flat = groups["up"], groups["down"], groups["horizontal-only"]
    result = {"groups": groups}
    result["correct_up"] = _share(sum(r["dy"] < 0 for r in up), len(up))
    result["correct_down"] = _share(sum(r["dy"] > 0 for r in down), len(down))
    flat_dy = [r["dy"] for r in flat]
    result["sep_down"] = separating_threshold([r["dy"] for r in down], flat_dy)
    result["sep_up"] = separating_threshold([-r["dy"] for r in up], [-v for v in flat_dy])
    result["sep_both"] = separating_threshold(
        [-r["dy"] for r in up] + [r["dy"] for r in down], [abs(v) for v in flat_dy],
    )

    def rate(selected, key, threshold):
        values = [r[key] for r in selected if r[key] is not None]
        return _share(sum(v >= threshold for v in values), len(values))

    result["on_up_pass"] = rate(up, "peak_up", min_y)
    result["on_down_pass"] = rate(down, "peak_down", min_y)
    result["on_up_wrong_way"] = rate(up, "peak_down", min_y)
    result["on_down_wrong_way"] = rate(down, "peak_up", min_y)
    result["noise_up"] = rate(flat, "peak_up", min_y)
    result["noise_down"] = rate(flat, "peak_down", min_y)
    noise = [r[k] for r in flat for k in ("peak_up", "peak_down") if r[k] is not None]
    quiet = smallest_quiet_peak(noise, args.max_noise_pass)
    result["quiet_threshold"] = quiet
    if quiet is not None:
        result["quiet_up_pass"] = rate(up, "peak_up", quiet + 1e-9)
        result["quiet_down_pass"] = rate(down, "peak_down", quiet + 1e-9)
    return result


def verdict(result, args):
    groups = result["groups"]
    reasons = []
    short = [f"{name} n={len(groups[name])}" for name in GROUPS
             if len(groups[name]) < args.min_samples]
    if short:
        return "NOT ENOUGH DATA", [
            f"need >= {args.min_samples} attempts per group, have " + ", ".join(short)
            + " (run with GAZE_VERTICAL_MODE=shadow in development to collect them)"
        ]
    for name, key in (("up", "correct_up"), ("down", "correct_down")):
        if result[key] < args.min_correct_sign:
            reasons.append(
                f"{name}: dy has the correct sign in {_pct(result[key])} "
                f"(< {_pct(args.min_correct_sign)})"
            )
    for name, key in (("up", "on_up_pass"), ("down", "on_down_pass")):
        if result[key] is None or result[key] < args.min_genuine_pass:
            reasons.append(
                f"{name}: only {_pct(result[key])} of genuine attempts would pass "
                f"at GAZE_MOVEMENT_MIN_Y (< {_pct(args.min_genuine_pass)})"
            )
    for name, key in (("up", "noise_up"), ("down", "noise_down")):
        if result[key] is None or result[key] > args.max_noise_pass:
            reasons.append(
                f"{name}: {_pct(result[key])} of horizontal-only attempts reach "
                f"GAZE_MOVEMENT_MIN_Y {name} from noise (> {_pct(args.max_noise_pass)})"
            )
    return ("NOT JUSTIFIED" if reasons else "JUSTIFIED"), reasons


def _print_separation(label, sep, sign_note, out):
    threshold, errors, perfect = sep
    if threshold is None:
        print(f"  {label}: n/a (a group is empty)", file=out)
    elif perfect:
        print(f"  {label}: separates cleanly for any threshold above {threshold:.4f} "
              f"{sign_note}", file=out)
    else:
        print(f"  {label}: no clean separation; best threshold {threshold:.4f} "
              f"{sign_note} misclassifies {errors}", file=out)


def report(rows, legacy, min_y, args, out=sys.stdout):
    print(f"attempts with the vertical fields: {len(rows)} "
          f"(skipped {legacy} logged before dy_signed existed)", file=out)
    if getattr(args, "calibration_only", False):
        rows = [r for r in rows if r["calibration"]]
        runs = len({r["session"] for r in rows})
        print(f"calibration runs only: {len(rows)} attempts from {runs} run(s)", file=out)
    if not args.all_judged:
        dropped = [r for r in rows if r["reason"] in NOT_FOLLOWED]
        rows = [r for r in rows if r["reason"] not in NOT_FOLLOWED]
        print(f"using {len(rows)} whose horizontal part passed or had none "
              f"(dropped {len(dropped)} no_x_movement / reaction_too_fast; "
              f"--all-judged keeps them)", file=out)
    modes = sorted({r["mode"] for r in rows})
    print(f"vertical modes in the data: {', '.join(modes) or 'none'}", file=out)
    frames = [r["frames"] for r in rows if r["frames"] is not None]
    judged = [r["target_frames"] for r in rows if r["target_frames"] is not None]
    if frames:
        print(f"frames per attempt: sent {_quantiles(frames)}", file=out)
        print(f"                    judged after the target {_quantiles(judged)}", file=out)

    result = analyze(rows, min_y, args)
    groups = result["groups"]

    print("\n1. dy_signed has the correct sign (up: < 0, down: > 0)", file=out)
    for name, key, check in (("up", "correct_up", lambda v: v < 0),
                             ("down", "correct_down", lambda v: v > 0)):
        straight = [r for r in groups[name] if r["straight"]]
        corner = [r for r in groups[name] if not r["straight"]]
        print(f"  {name:<5} {_pct(result[key]):>6} of {len(groups[name])}"
              f"  (straight {_pct(_share(sum(check(r['dy']) for r in straight), len(straight)))}"
              f" of {len(straight)}, corner "
              f"{_pct(_share(sum(check(r['dy']) for r in corner), len(corner)))} of {len(corner)})",
              file=out)

    print("\n2. dy_signed distribution (eye widths, + = down)", file=out)
    for name in GROUPS:
        print(f"  {name:<16} {_quantiles([r['dy'] for r in groups[name]])}", file=out)
    for name in ("up", "down"):
        for label, straight in (("straight", True), ("corner", False)):
            values = [r["dy"] for r in groups[name] if r["straight"] is straight]
            print(f"    {name} {label:<9} {_quantiles(values)}", file=out)

    print("\n3. smallest dy_signed threshold separating vertical from horizontal-only",
          file=out)
    _print_separation("down vs horizontal-only", result["sep_down"], "(down if dy >= T)", out)
    _print_separation("up vs horizontal-only", result["sep_up"], "(up if dy <= -T)", out)
    _print_separation("|dy| toward target vs |dy| horizontal-only", result["sep_both"],
                      "(vertical if |dy| >= T)", out)

    print(f"\n4. 'on' at GAZE_MOVEMENT_MIN_Y={min_y} (peak move toward the target)", file=out)
    print(f"  genuine pass: up {_pct(result['on_up_pass'])}, down {_pct(result['on_down_pass'])}",
          file=out)
    print(f"  same eyes would pass the opposite target: up {_pct(result['on_up_wrong_way'])}, "
          f"down {_pct(result['on_down_wrong_way'])}", file=out)
    print(f"  horizontal-only attempts reaching it from noise: up {_pct(result['noise_up'])}, "
          f"down {_pct(result['noise_down'])}", file=out)
    if result["quiet_threshold"] is not None:
        print(f"  smallest peak threshold with <= {_pct(args.max_noise_pass)} noise passes: "
              f"{result['quiet_threshold']:.4f} -> genuine pass up "
              f"{_pct(result['quiet_up_pass'])}, down {_pct(result['quiet_down_pass'])}",
              file=out)

    reactions = [r["reaction_ms"] for r in rows if r["reaction_ms"] is not None]
    too_fast = sum(1 for r in rows if r["reason"] == "reaction_too_fast")
    print("\n5. reaction latency (ms after the target appeared)", file=out)
    print(f"  {_quantiles(reactions).replace('+', '')}", file=out)
    print(f"  rejected as reaction_too_fast: {too_fast}"
          + ("" if args.all_judged else " (shown with --all-judged)"), file=out)

    label, reasons = verdict(result, args)
    print(f"\nVERDICT: GAZE_VERTICAL_MODE=on is {label}", file=out)
    for reason in reasons:
        print(f"  - {reason}", file=out)
    return label


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("log", nargs="?", default=str(DEFAULT_LOG))
    parser.add_argument("--all-judged", action="store_true")
    parser.add_argument("--calibration-only", action="store_true",
                        help="only attempts logged with calibration=true")
    parser.add_argument("--min-samples", type=int, default=20)
    parser.add_argument("--min-correct-sign", type=float, default=0.95)
    parser.add_argument("--min-genuine-pass", type=float, default=0.90)
    parser.add_argument("--max-noise-pass", type=float, default=0.05)
    args = parser.parse_args(argv)
    rows, legacy = parse(read_log_lines(args.log))
    report(rows, legacy, _cv_engine_minimum("GAZE_MOVEMENT_MIN_Y"), args)


if __name__ == "__main__":
    main()
