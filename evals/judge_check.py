"""Pick 20 judge verdicts to check by hand, and show everything needed to check them.

    python3 evals/judge_check.py                    print the 20 (seeded, so the same 20 each time)
    python3 evals/judge_check.py --agreement FILE   score a checked file (see below)

The sample takes every "not grounded" verdict first (up to 10), then fills with
"grounded" ones, because a judge that says "grounded" to everything would look
perfect on a random sample. The person checking reads the question, the answer and
the cited passages, decides alone whether every claim is supported, and records
that in a file like:

    {"checked_by": "...", "verdicts": {"q001": {"grounded": true, "note": "..."}, ...}}

--agreement then compares those with the judge's verdicts.
"""

import json
import random
import sys
from pathlib import Path

RESULTS = Path(__file__).parent / "results"


def newest_answers() -> dict:
    path = sorted(RESULTS.glob("*-answers.json"))[-1]
    return {"file": path.name, **json.loads(path.read_text())}


def sample(rows: list[dict], n: int = 20, seed: int = 0) -> list[dict]:
    judged = [r for r in rows if r.get("judged")]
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


def agreement(path: str) -> int:
    checked = json.loads(Path(path).read_text())
    answers = newest_answers()
    by_id = {r["id"]: r for r in answers["rows"]}
    same = [i for i, v in checked["verdicts"].items() if v["grounded"] == by_id[i]["grounded"]]
    diff = [i for i in checked["verdicts"] if i not in same]
    print(f"agree on {len(same)} of {len(checked['verdicts'])}; disagree: {diff}")
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--agreement"]:
        sys.exit(agreement(sys.argv[2]))
    for row in sample(newest_answers()["rows"]):
        show(row)
