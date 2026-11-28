"""One-off: re-evaluate PROVISIONAL behavioral baselines from stored sessions.

Each stored profile keeps its per-session feature summaries
(behavioral_profile.enrollment_sessions), which is everything
evaluate_behavioral_baseline() reads. So a profile that stayed provisional
under the old "every feature consistent" rule can be re-evaluated under the
current rule without re-enrolling. Established profiles are left alone.

Dry run by default; --apply writes. Each write is a compare-and-swap on the
exact stored profile (like the enrollment commit), so a concurrent
enrollment is never overwritten.

Usage (needs the same MONGO_URI / APP_ENV as the API):
    cd backend
    python scripts/reevaluate_behavioral_baselines.py          # report only
    python scripts/reevaluate_behavioral_baselines.py --apply  # write
"""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from validators.behavioralProfile import (  # noqa: E402
    BEHAVIORAL_PROFILE_VERSION,
    evaluate_behavioral_baseline,
)


def reevaluate_provisional_profiles(collection, apply=False, now=None):
    """Return one report entry per provisional profile found."""
    now = now or datetime.now(timezone.utc)
    report = []
    # Filter in Python: dotted-path queries are not supported by the
    # development in-memory store.
    for user in collection.find({}):
        profile = user.get("behavioral_profile")
        if (
            not isinstance(profile, dict)
            or profile.get("version") != BEHAVIORAL_PROFILE_VERSION
            or profile.get("status") != "provisional"
        ):
            continue
        entry = {
            "member_id": user.get("member_id"),
            "sessions": len(profile.get("enrollment_sessions") or []),
            "previous_status": "provisional",
        }
        try:
            baseline = evaluate_behavioral_baseline(profile, now=now)
        except ValueError as exc:
            entry.update(new_status="error", reasons=[str(exc)], written=False)
            report.append(entry)
            continue

        entry.update(
            new_status=baseline["status"],
            eligible_sessions=baseline["eligible_session_count"],
            reasons=baseline["establishment_reasons"],
            written=False,
        )
        if apply and baseline["status"] == "established":
            updated = {
                **profile,
                "status": "established",
                "baseline": baseline,
                "updated_at": now,
                "baseline_reevaluated_at": now,
            }
            result = collection.update_one(
                {"phone": user.get("phone"), "behavioral_profile": profile},
                {"$set": {"behavioral_profile": updated}},
            )
            entry["written"] = result.modified_count == 1
            if not entry["written"]:
                entry["reasons"] = [
                    "profile_changed_concurrently_not_written",
                    *entry["reasons"],
                ]
        report.append(entry)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--apply",
        action="store_true",
        help="write newly established baselines (default: report only)",
    )
    args = parser.parse_args(argv)

    from database.mongo import users_collection

    report = reevaluate_provisional_profiles(users_collection, apply=args.apply)
    if not report:
        print("No provisional behavioral profiles found.")
        return 0
    for entry in report:
        action = (
            "WRITTEN" if entry["written"]
            else "would establish" if entry["new_status"] == "established"
            else "stays " + entry["new_status"]
        )
        print(
            f"member_id={entry['member_id']} sessions={entry['sessions']} "
            f"eligible={entry.get('eligible_sessions', '?')} -> {action}"
        )
        for reason in entry["reasons"]:
            print(f"    {reason}")
    if not args.apply:
        print("\nDry run only. Re-run with --apply to write.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
