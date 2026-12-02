"""Report FAR/FRR of the face-match threshold. Read-only; changes nothing.

Genuine distances (same person: live face vs their own stored template):
  * verification_results.csv: face_match_value = 1 - distance / threshold,
    clamped to [0, 1], so distance = (1 - value) * threshold. A value of 0
    only says "distance >= threshold": such rows are CENSORED. Consecutive
    identical values per (room, member) are one sample (the value changes
    only when the in-call face re-check runs). Rows whose trial_label starts
    with "impostor" are impostor samples instead.
  * server logs: JOIN_VERIFY join_distance (mean join encoding vs template)
    and GAZE_IDENTITY max_enrolled_distance (worst gaze-step sample vs
    template). These lines carry no trial label: every one is counted as
    genuine, so any impostor test you ran shows up as a genuine reject.
  Samples against a template that predates the MediaPipe-box encoder
  (template_encoder=predates_mediapipe_box) are counted but left out of
  the metrics: they measure the encoder change, not the threshold.

Impostor distances: every pair of different users' stored templates in
MongoDB (users.face_encoding). Template-vs-template, not live-vs-template,
and two accounts of the same human count as "different users": check the
closest pairs printed to the console.

Usage (from backend/):
  python scripts/calibrate_face_threshold.py [--csv PATH ...] [--log PATH ...]
      [--out ../docs/metrics] [--no-db] [--list-legacy]

--list-legacy prints the users whose template predates the MediaPipe-box
encoder (re-enrollment candidates) to the console only.

Outputs (no names or phone numbers): <out>/face_threshold_calibration.md,
.json and .png.
"""
import argparse
import csv
import itertools
import json
import math
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
DEFAULT_CSV = BACKEND / "logs" / "verification_results.csv"
DEFAULT_LOG = BACKEND / "logs" / "server.log"
DEFAULT_OUT = BACKEND.parent / "docs" / "metrics"

# Mirrors api/main.py (pinned by tests/test_calibrate_face_threshold.py);
# not imported, so the report runs without loading the API and MediaPipe.
MEDIAPIPE_BOX_ENCODER_SINCE = datetime(2026, 11, 29, 9, 25, 30, tzinfo=timezone.utc)
CURRENT_THRESHOLD = 0.60
REPORT_THRESHOLDS = [round(0.40 + 0.05 * step, 2) for step in range(7)]  # 0.40..0.70
EER_GRID = [step / 1000 for step in range(0, 1501)]

_LOG_DISTANCE = re.compile(
    r"\b(JOIN_VERIFY|GAZE_IDENTITY)\b.*?"
    r"\b(?:join_distance|max_enrolled_distance)=([0-9.]+)\b"
)
_LOG_ENCODER = re.compile(r"\btemplate_encoder=(\S+)")
# The template's verification time identifies which stored template a log
# line was compared against (no member id is logged).
_LOG_TEMPLATE = re.compile(r"\btemplate_verified_at=(\S+)")


def _float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def sample(distance, source, censored=False, legacy=False, template=None):
    """One distance. censored: only known to be >= distance. template: an
    opaque key for the stored template it was measured against, if known."""
    return {
        "distance": distance, "source": source, "censored": censored,
        "legacy": legacy, "template": template,
    }


# ── Inputs ───────────────────────────────────────────────────────────────────

def read_csv_samples(paths, threshold=CURRENT_THRESHOLD):
    """(genuine, impostor, notes) from verification CSVs."""
    genuine, impostor, notes = [], [], []
    for path in paths:
        path = Path(path)
        if not path.is_file():
            notes.append(f"{path.name}: not found")
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if "face_match_value" not in (reader.fieldnames or []):
                notes.append(
                    f"{path.name}: no face_match_value column (older layout); skipped"
                )
                continue
            last = {}
            for row in reader:
                value = _float(row.get("face_match_value"))
                if value is None:
                    continue
                key = (row.get("room_id"), row.get("member_id"))
                if last.get(key) == value:
                    continue
                last[key] = value
                label = (row.get("trial_label") or "").strip().lower()
                target = impostor if label.startswith("impostor") else genuine
                member = row.get("member_id")
                target.append(sample(
                    (1.0 - value) * threshold, f"csv:{path.name}",
                    censored=value <= 0.0,
                    template=f"member:{member}" if member else None,
                ))
    return genuine, impostor, notes


def read_log_samples(paths):
    """(genuine samples, notes) from server logs."""
    genuine, notes = [], []
    for path in paths:
        path = Path(path)
        if not path.is_file():
            notes.append(f"{path.name}: not found")
            continue
        found = 0
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                match = _LOG_DISTANCE.search(line)
                if not match:
                    continue
                encoder = _LOG_ENCODER.search(line)
                template = _LOG_TEMPLATE.search(line)
                genuine.append(sample(
                    float(match.group(2)),
                    f"log:{match.group(1)}",
                    legacy=bool(encoder) and encoder.group(1) == "predates_mediapipe_box",
                    template=(
                        template.group(1)
                        if template and template.group(1) != "-" else None
                    ),
                ))
                found += 1
        notes.append(f"{path.name}: {found} identity distance lines")
    return genuine, notes


def template_status(user):
    """"current" (marker or verified after the encoder change), "legacy"
    (verified before it), or "unknown" (no marker, no verification date)."""
    marker = user.get("face_encoding_provenance")
    if isinstance(marker, dict) and marker.get("box_source"):
        return "current" if marker["box_source"] == "mediapipe_face_mesh" else "legacy"
    identity = user.get("identity_verification")
    verified_at = identity.get("verified_at") if isinstance(identity, dict) else None
    if not isinstance(verified_at, datetime):
        return "unknown"
    if verified_at.tzinfo is None:
        verified_at = verified_at.replace(tzinfo=timezone.utc)
    return "legacy" if verified_at < MEDIAPIPE_BOX_ENCODER_SINCE else "current"


def load_templates():
    """Users with a 128-D face template, read-only from MongoDB."""
    from dotenv import load_dotenv
    from pymongo import MongoClient

    load_dotenv(BACKEND / ".env")
    uri = os.getenv("MONGO_URI")
    if not uri:
        raise SystemExit("MONGO_URI is not set (backend/.env); use --no-db to skip")
    client = MongoClient(uri, serverSelectionTimeoutMS=5000)
    try:
        users = list(client["deepshield"]["users"].find(
            {"face_encoding": {"$exists": True}},
            {"_id": 0, "member_id": 1, "name": 1, "phone": 1, "face_encoding": 1,
             "face_encoding_provenance": 1, "identity_verification": 1},
        ))
    finally:
        client.close()
    templates = []
    for user in users:
        encoding = user.get("face_encoding")
        if (
            isinstance(encoding, list) and len(encoding) == 128
            and all(_float(v) is not None for v in encoding)
        ):
            templates.append({**user, "status": template_status(user)})
    return templates


def l2(first, second):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(first, second)))


def impostor_pairs(templates):
    """Distance of every pair of different users' templates."""
    pairs = []
    for first, second in itertools.combinations(templates, 2):
        pairs.append({
            **sample(
                l2(first["face_encoding"], second["face_encoding"]), "db:template_pair",
                legacy="legacy" in (first["status"], second["status"]),
            ),
            "members": (first.get("member_id"), second.get("member_id")),
        })
    return pairs


# ── Metrics ──────────────────────────────────────────────────────────────────

def rates(genuine, impostor, threshold):
    """FAR/FRR at one threshold; a match is distance < threshold.

    A censored genuine sample (distance >= its value) is a reject whenever
    threshold <= its value; above that it is unknown, so FRR is given as a
    range [frr, frr_max] (unknowns accepted / rejected)."""
    rejects = unknown = 0
    for item in genuine:
        if item["distance"] >= threshold:
            rejects += 1
        elif item["censored"]:
            unknown += 1
    accepts = sum(1 for item in impostor if item["distance"] < threshold)
    n_genuine, n_impostor = len(genuine), len(impostor)
    return {
        "threshold": threshold,
        "frr": rejects / n_genuine if n_genuine else None,
        "frr_max": (rejects + unknown) / n_genuine if n_genuine else None,
        "far": accepts / n_impostor if n_impostor else None,
        "false_rejects": rejects,
        "censored_unknown": unknown,
        "false_accepts": accepts,
    }


def equal_error_rate(genuine, impostor):
    """(threshold, EER) where FAR and FRR (censored counted as rejects, the
    conservative side) are closest; None without both kinds of sample."""
    if not genuine or not impostor:
        return None
    best = None
    for threshold in EER_GRID:
        point = rates(genuine, impostor, threshold)
        frr = point["frr_max"]
        gap = abs(point["far"] - frr)
        if best is None or gap < best[0]:
            best = (gap, threshold, (point["far"] + frr) / 2)
    return {"threshold": best[1], "eer": best[2]}


def zero_false_accept(genuine, impostor):
    """The highest threshold with no false accept (the closest impostor
    distance, since a match is distance < threshold) and the FRR there."""
    if not impostor:
        return None
    threshold = min(item["distance"] for item in impostor)
    point = rates(genuine, impostor, threshold)
    return {
        "threshold": round(threshold, 4),
        "frr": point["frr"],
        "frr_max": point["frr_max"],
        "false_rejects": point["false_rejects"],
    }


def distinct_templates(genuine):
    """(stored templates the genuine samples were measured against, samples
    with no template key). CSV rows count by member id."""
    keys = {item["template"] for item in genuine if item.get("template")}
    unknown = sum(1 for item in genuine if not item.get("template"))
    return len(keys), unknown


def upper_bound_95(errors, n):
    """One-sided 95% upper bound on an error rate (rule of three at 0)."""
    if not n:
        return None
    if errors == 0:
        return 3.0 / n
    # Wilson score upper bound, z = 1.645.
    z, p = 1.645, errors / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (centre + margin) / (1 + z * z / n))


def sample_size_verdict(n_genuine, n_users):
    """Plain-language verdict on whether the numbers can be trusted."""
    problems = []
    if n_genuine < 100:
        problems.append(f"only {n_genuine} genuine samples (want 100+ from many people)")
    if n_users < 20:
        problems.append(
            f"only {n_users} enrolled users, i.e. {n_users} independent faces "
            "behind the impostor pairs (want 20+)"
        )
    if not problems:
        return "usable as a first estimate", []
    return "too small to trust", problems


# ── Outputs ──────────────────────────────────────────────────────────────────

def plot(genuine, impostor, eer, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = [step / 50 for step in range(0, 61)]  # 0.00..1.20
    if genuine:
        ax.hist([s["distance"] for s in genuine if not s["censored"]], bins=bins,
                alpha=0.6, label=f"genuine (n={len(genuine)})", color="#2a7")
    if impostor:
        ax.hist([s["distance"] for s in impostor], bins=bins, alpha=0.6,
                label=f"impostor pairs (n={len(impostor)})", color="#c44")
    ax.axvline(CURRENT_THRESHOLD, color="black", linestyle="--",
               label=f"current threshold {CURRENT_THRESHOLD:.2f}")
    if eer:
        ax.axvline(eer["threshold"], color="#36c", linestyle=":",
                   label=f"EER point {eer['threshold']:.3f}")
    ax.set_xlabel("L2 distance between 128-D dlib encodings")
    ax.set_ylabel("count")
    ax.set_title("Face-match distances (censored genuine samples not drawn)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _pct(value):
    return "n/a" if value is None else f"{value * 100:.1f}%"


def write_report(report, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "face_threshold_calibration.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8",
    )
    lines = [
        "# Face-match threshold calibration",
        "",
        f"Generated {report['generated_at']} by `backend/scripts/calibrate_face_threshold.py`.",
        "Report only: the threshold was not changed.",
        "",
        f"**Verdict: {report['verdict']}.**",
        *[f"- {problem}" for problem in report["verdict_problems"]],
        "",
        "## Samples",
        "",
        f"- Genuine used: {report['counts']['genuine']} "
        f"({report['counts']['genuine_censored']} censored at >= 0.60), "
        f"by source: {report['counts']['genuine_by_source'] or 'none'}",
        f"- Genuine samples come from {report['counts']['genuine_templates']} distinct "
        f"enrolled template(s) ({report['counts']['genuine_template_unknown']} samples "
        "with no template key)",
        f"- Genuine left out (legacy template): {report['counts']['genuine_legacy']}",
        f"- Impostor used: {report['counts']['impostor']} "
        f"({report['counts']['impostor_live']} live impostor trials, "
        f"{report['counts']['impostor_pairs']} template pairs from "
        f"{report['counts']['users_current']} users with a current template)",
        f"- Impostor pairs left out (a legacy or unknown template): "
        f"{report['counts']['impostor_pairs_excluded']}",
        f"- Templates in the database: {report['counts']['templates_by_status']}",
        *[f"- Note: {note}" for note in report["notes"]],
        "",
        "## FAR / FRR",
        "",
        "Match rule: distance < threshold. FRR range = censored samples accepted / rejected. "
        "FAR 95% upper is a one-sided bound (rule of three at zero errors).",
        "",
        "| threshold | FRR | FRR max | false rejects | FAR | FAR 95% upper | false accepts |",
        "|---|---|---|---|---|---|---|",
    ]
    for point in report["rates"]:
        lines.append(
            f"| {point['threshold']:.2f} | {_pct(point['frr'])} | {_pct(point['frr_max'])} "
            f"| {point['false_rejects']} | {_pct(point['far'])} "
            f"| {_pct(point['far_upper_95'])} | {point['false_accepts']} |"
        )
    eer = report["eer"]
    zero_fa = report["zero_false_accept"]
    lines += [
        "",
        "## Zero false accepts",
        "",
        (f"Highest threshold with no false accept: {zero_fa['threshold']:.4f} "
         f"(the closest impostor pair). FRR there: {_pct(zero_fa['frr'])} "
         f"({zero_fa['false_rejects']} of {report['counts']['genuine']} genuine rejected)."
         if zero_fa else "Not computable: no impostor samples."),
        "",
        "## Equal error rate",
        "",
        (f"EER ≈ {_pct(eer['eer'])} at threshold {eer['threshold']:.3f}."
         if eer else "Not computable: needs both genuine and impostor samples."),
        "",
        "## Caveats",
        "",
        "- Impostor distances are template-vs-template; live-vs-template impostor distances "
        "may differ.",
        "- Two accounts of the same person count as an impostor pair; check the closest "
        "pairs the script prints.",
        "- Log samples carry no trial label: an impostor attempt in the logs counts as a "
        "genuine reject.",
        "- Samples from the same person are correlated; the effective sample size is closer "
        "to the number of people than the number of rows.",
        "",
        "![distance distributions](face_threshold_calibration.png)",
        "",
    ]
    (out_dir / "face_threshold_calibration.md").write_text("\n".join(lines), encoding="utf-8")


def mask_phone(phone):
    return f"******{str(phone or '')[-4:]}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--csv", action="append", default=None)
    parser.add_argument("--log", action="append", default=None)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--no-db", action="store_true")
    parser.add_argument("--list-legacy", action="store_true")
    args = parser.parse_args(argv)

    csv_genuine, csv_impostor, notes = read_csv_samples(args.csv or [DEFAULT_CSV])
    log_genuine, log_notes = read_log_samples(args.log or [DEFAULT_LOG])
    notes += log_notes
    all_genuine = csv_genuine + log_genuine
    genuine = [s for s in all_genuine if not s["legacy"]]

    templates = [] if args.no_db else load_templates()
    current = [t for t in templates if t["status"] == "current"]
    pairs = impostor_pairs(current)
    all_pairs = impostor_pairs(templates)
    impostor = csv_impostor + pairs

    if args.list_legacy:
        print("Templates that predate the MediaPipe-box encoder (re-enroll):")
        for user in templates:
            if user["status"] != "current":
                identity = user.get("identity_verification") or {}
                print(f"  {user['status']:8} member_id={user.get('member_id')} "
                      f"name={user.get('name')!r} phone={mask_phone(user.get('phone'))} "
                      f"verified_at={identity.get('verified_at')}")

    if pairs:
        print("Closest impostor pairs (same person on two accounts?):")
        for pair in sorted(pairs, key=lambda p: p["distance"])[:5]:
            print(f"  {pair['distance']:.4f}  {pair['members'][0]} vs {pair['members'][1]}")

    points = []
    for threshold in REPORT_THRESHOLDS:
        point = rates(genuine, impostor, threshold)
        point["far_upper_95"] = upper_bound_95(point["false_accepts"], len(impostor))
        points.append(point)
    eer = equal_error_rate(genuine, impostor)
    zero_fa = zero_false_accept(genuine, impostor)
    templates_used, templates_unknown = distinct_templates(genuine)
    verdict, problems = sample_size_verdict(len(genuine), len(current))
    if genuine and templates_used < 10:
        problems.append(
            f"the genuine samples come from only {templates_used} enrolled "
            "template(s), i.e. that many people (want 10+)"
        )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "current_threshold": CURRENT_THRESHOLD,
        "verdict": verdict,
        "verdict_problems": problems,
        "counts": {
            "genuine": len(genuine),
            "genuine_censored": sum(1 for s in genuine if s["censored"]),
            "genuine_by_source": dict(Counter(s["source"] for s in genuine)),
            "genuine_templates": templates_used,
            "genuine_template_unknown": templates_unknown,
            "genuine_legacy": len(all_genuine) - len(genuine),
            "impostor": len(impostor),
            "impostor_live": len(csv_impostor),
            "impostor_pairs": len(pairs),
            "impostor_pairs_excluded": len(all_pairs) - len(pairs),
            "users_current": len(current),
            "templates_by_status": dict(Counter(t["status"] for t in templates)),
        },
        "notes": notes,
        "rates": points,
        "eer": eer,
        "zero_false_accept": zero_fa,
    }
    out_dir = Path(args.out)
    write_report(report, out_dir)
    plot(genuine, impostor, eer, out_dir / "face_threshold_calibration.png")
    print(json.dumps({k: report[k] for k in (
        "verdict", "verdict_problems", "counts", "eer", "zero_false_accept", "rates")},
                     indent=2, default=str))
    print(f"Wrote {out_dir / 'face_threshold_calibration.md'} (+ .json, .png)")


if __name__ == "__main__":
    sys.exit(main())
