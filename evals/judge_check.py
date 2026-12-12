"""Pick 20 judge verdicts to check by hand, and show everything needed to check them.

    python3 evals/judge_check.py                     print the 20 (seeded, so the same 20 each time)
    python3 evals/judge_check.py --fresh             the same, but skip answers already checked before
    python3 evals/judge_check.py --record FILE       score a checked file and save it in evals/results/
    ... --answers NAME                               use that answers file instead of the newest

The sample takes every "not grounded" verdict first (up to 10), then fills with
"grounded" ones, because a judge that says "grounded" to everything would look
perfect on a random sample. The person checking reads the question, the answer and
the cited passages, decides alone whether every claim is supported, and records
that in a file like:

    {"checked_by": "...", "criterion": "...", "verdicts": {"q001": {"substance_ok": true, "slips": [], "note": "..."}, ...}}

substance_ok: everything the answer says about what the documents say (terms, numbers,
rights, conditions, conclusions) follows from the cited text. slips: names or dates that
the answer adds and the cited text, its document title and the question do not show.
"Strict" = substance_ok and no slips. Both comparisons with the judge are saved.

--record then compares those with the judge's verdicts and saves the comparison.
"""

import json
import random
import sys
from pathlib import Path

RESULTS = Path(__file__).parent / "results"


def newest_answers(name: str | None = None) -> dict:
    path = RESULTS / name if name else sorted(RESULTS.glob("*-answers.json"))[-1]
    return {"file": path.name, **json.loads(path.read_text())}


def already_checked(answers_file: str | None = None) -> set[str]:
    """Question ids that an earlier check covered (any answers file)."""
    ids: set[str] = set()
    for path in RESULTS.glob("*-judge-check.json"):
        ids |= set(json.loads(path.read_text())["verdicts"])
    return ids


def sample(rows: list[dict], n: int = 20, seed: int = 0, skip: set[str] = frozenset()) -> list[dict]:
    judged = [r for r in rows if r.get("judged") and r["id"] not in skip]
    bad = [r for r in judged if not r["grounded"]]
    good = [r for r in judged if r["grounded"]]
    rng = random.Random(seed)
    rng.shuffle(bad)
    rng.shuffle(good)
    picked = bad[: n // 2]
    picked += good[: n - len(picked)]
    return sorted(picked, key=lambda r: r["id"])


def show(row: dict) -> None:
    print("=" * 100)
    print(f"{row['id']}  ({row['group']}, role {row['role']})   JUDGE SAYS: {'GROUNDED' if row['grounded'] else 'NOT GROUNDED'}")
    print(f"Q: {row['question']}\nA: {row['answer']}")
    for c in row["cited"]:
        print(f"  [c:{c['id']}] {c['doc']} > {c['section']}: {c['text'][:900]}")
    if not row["grounded"]:
        print(f"  judge's unsupported claims: {row['unsupported_claims']}")
    print(f"  judge's note: {row['judge_explanation']}")


def record(path: str, answers_name: str | None) -> int:
    from datetime import datetime

    checked = json.loads(Path(path).read_text())
    answers = newest_answers(answers_name)
    by_id = {r["id"]: r for r in answers["rows"]}
    verdicts = {}
    for i, v in checked["verdicts"].items():
        strict = v["substance_ok"] and not v["slips"]
        verdicts[i] = {
            "judge_grounded": by_id[i]["grounded"],
            "checker_substance_ok": v["substance_ok"],
            "checker_slips": v["slips"],
            "checker_strict_grounded": strict,
            "note": v["note"],
        }
    def agree(key):
        return [i for i, v in verdicts.items() if v["judge_grounded"] == v[key]]
    strict_same, loose_same = agree("checker_strict_grounded"), agree("checker_substance_ok")
    stricter = [i for i, v in verdicts.items() if not v["judge_grounded"] and v["checker_strict_grounded"]]
    lenient = [i for i, v in verdicts.items() if v["judge_grounded"] and not v["checker_strict_grounded"]]
    now = datetime.now().astimezone()
    out = RESULTS / f"{now:%Y-%m-%d-%H%M%S}-judge-check.json"
    out.write_text(json.dumps({
        "run_at": now.isoformat(timespec="seconds"),
        "checked_by": checked["checked_by"],
        "criterion": checked["criterion"],
        "answers_file": answers["file"],
        "judge": answers["judge"],
        "judge_version": answers.get("judge_version", 1),
        "judge_prompt": answers.get("judge_prompt", "version 1: passages shown without document titles"),
        "checked": len(verdicts),
        "agree_strict": len(strict_same),
        "agree_substance_only": len(loose_same),
        "judge_stricter_than_checker": stricter,
        "judge_more_lenient_than_checker": lenient,
        "verdicts": verdicts,
    }, indent=1) + "\n")
    print(f"agree (strict) {len(strict_same)}/{len(verdicts)}; (substance only) {len(loose_same)}/{len(verdicts)}")
    print(f"judge stricter than me: {stricter}; judge more lenient than me: {lenient}")
    print(f"saved evals/results/{out.name}")
    return 0


if __name__ == "__main__":
    name = sys.argv[sys.argv.index("--answers") + 1] if "--answers" in sys.argv else None
    if sys.argv[1:2] == ["--record"]:
        sys.exit(record(sys.argv[2], name))
    skip = already_checked() if "--fresh" in sys.argv else set()
    for row in sample(newest_answers(name)["rows"], skip=skip):
        show(row)
