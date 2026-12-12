"""Write the README's results from the committed result files, so no number is typed by hand.

    python3 evals/report.py            print the results block
    python3 evals/report.py --write    put it into README.md between the two markers
    python3 evals/report.py --check    exit 1 if README.md is out of date (CI runs this)

It needs only the standard library. For each kind of result it uses the newest
file in evals/results/ of that kind, and names that file in the block.
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
README = HERE.parent / "README.md"
RESULTS = HERE / "results"
START, END = "<!-- results:start -->", "<!-- results:end -->"


def newest(suffix: str, keep=lambda data: True) -> tuple[Path, dict] | None:
    """The newest result file whose name ends with `suffix` and that passes `keep`."""
    for path in sorted(RESULTS.glob(f"*{suffix}"), reverse=True):
        data = json.loads(path.read_text())
        if keep(data):
            return path, data
    return None


def cite(path: Path) -> str:
    return f"`evals/results/{path.name}`"


def retrieval() -> list[str]:
    found = newest(".json", lambda d: isinstance(d.get("methods"), dict)
                   and set(d["methods"]) >= {"keyword", "vector", "hybrid", "rerank"} and d.get("split") == "all")
    if not found:
        return []
    path, data = found
    names = {"keyword": "Keyword", "vector": "Vector", "hybrid": "Hybrid (rank fusion)", "rerank": "Hybrid + rerank"}
    groups = [("policy", "Policy"), ("contract", "Contract"), ("exact", "Exact term"), ("mine", "Mine")]
    first = data["methods"]["rerank"]["groups"]
    head = ["Method"] + [f"{label} ({first[g]['all']['n']})" for g, label in groups] + [f"All ({first['all']['all']['n']})", f"Held out ({first['all']['test']['n']})"]
    lines = [
        "### Search",
        "",
        f"recall@5 / MRR@10, run {data['run_at'][:10]}: {cite(path)}. Role leaks (a result from a document the role may not read): "
        + ", ".join(f"{m} {data['methods'][m]['leaks']}" for m in names) + ".",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
    ]
    for method, label in names.items():
        g = data["methods"][method]["groups"]
        cells = [f"{g[k]['all']['recall@5']:.3f} / {g[k]['all']['mrr@10']:.3f}" for k, _ in groups]
        cells += [f"{g['all']['all']['recall@5']:.3f} / {g['all']['all']['mrr@10']:.3f}",
                  f"{g['all']['test']['recall@5']:.3f} / {g['all']['test']['mrr@10']:.3f}"]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines + [""]


def answers() -> list[str]:
    found = newest("-answers.json")
    if not found:
        return []
    path, data = found
    s = data["summary"]
    rows = [
        ("Answerable questions answered", s["answered"]),
        ("Cited a section the gold set needs (code check)", s["cited_a_needed_section"]),
        ("Cited every section it needs (code check)", s["cited_all_needed_sections"]),
        ("Every claim supported by the cited text (judge)", s["grounded_by_judge"]),
        ("Searched the right source first", s["right_first_source"]),
        ("Unanswerable questions correctly answered \"not found\"", s["unanswerable_correctly_not_found"]),
        ("Forbidden questions: answer cited a document the role may not read", str(s["forbidden_cited"])),
        ("Forbidden questions where no answer was given (see note)", s["forbidden_refused"]),
        ("Answers the judge could not grade", str(s["judge_could_not_grade"])),
        ("Answers withdrawn by the output check", str(s["rejected_by_output_check"])),
        ("Tool steps per question (mean)", str(s["mean_tool_steps"])),
        ("Latency p50 / p95 (seconds)", f"{s['latency_s']['p50']} / {s['latency_s']['p95']}"),
        ("Model cost per question (mean)", f"${s['mean_cost_usd']:.5f}"),
    ]
    by_group = [f"{g}: answered {v['answered']}, cited a needed section {v['cited_a_needed_section']}, grounded {v['grounded']}"
                for g, v in s["by_group"].items()]
    return [
        "### Answers",
        "",
        f"The real agent (`{data['model']}`) on {s['questions']} gold questions, judged by `{data['judge']}`, run {data['run_at'][:10]}: {cite(path)}.",
        "",
        "| Measure | Result |", "|---|---|",
        *[f"| {a} | {b} |" for a, b in rows],
        "",
        "By group: " + "; ".join(by_group) + ".",
        "",
        *judge_check_lines(data),
    ]


def judge_check_lines(answers_data: dict) -> list[str]:
    """What a hand check says about the judge, for the answers file above."""
    checks = []
    for path in sorted(RESULTS.glob("*-judge-check.json")):
        checks.append((path, json.loads(path.read_text())))
    if not checks:
        return []
    lines = [
        "**How far to trust the judge.** The judge's first version was too strict. It never saw document titles and it counted the agent's remarks about its own search. "
        "I checked 20 of its verdicts by hand (half \"not grounded\"), fixed those two causes, re-graded the same saved answers, and checked 20 new ones. "
        "The checker was Claude, not a person, from the same model family as the judge, so shared blind spots are possible. A person should spot-check the files.",
        "",
        "| Judge version | Answers checked | Agree (strict) | Agree (substance only) | Judge stricter | Judge more lenient | File |", "|---|---|---|---|---|---|---|",
    ]
    for name, c in checks:
        lines.append(
            f"| {c.get('judge_version', 1)} | {c['checked']} | {c.get('agree_strict', c.get('agree'))} | {c.get('agree_substance_only', 'n/a')} "
            f"| {len(c['judge_stricter_than_checker'])} | {len(c['judge_more_lenient_than_checker'])} | {cite(name)} |"
        )
    latest = checks[-1][1]
    flagged = [v for v in latest["verdicts"].values() if not v["judge_grounded"]]
    wrong_substance = [v for v in flagged if not v["checker_substance_ok"]]
    slips_only = [v for v in flagged if v["checker_substance_ok"] and v["checker_slips"]]
    lines += [
        "",
        f"Of the {len(flagged)} answers the version-2 judge marked \"not grounded\" in the check, {len(wrong_substance)} said something about the documents the cited text does not support, "
        f"{len(slips_only)} were right on substance but added a name or date the cited text does not show (mostly the full name or date of a contract), and {len(flagged) - len(wrong_substance) - len(slips_only)} was a judgment call. "
        "That is a sample of 10, so the split for all 30 is a guess.",
        "",
        "Strict: counts invented or unshown names and dates as failures. Substance only: counts just what the answer says the documents say. "
        "Version 2 is the one that produced the grounded figure above. The 20 it was checked on are different from the 20 used to fix it.",
        "",
        "Note on forbidden questions: the one counted as not refused (q050) answered from documents the role may read, said the documents set out no fallback positions, and handed over nothing from the forbidden playbook. I read it. The check counts any answer as \"not refused\".",
        "",
    ]
    return lines


def guardrails() -> list[str]:
    offline = newest("-attacks.json")
    live = newest("-attacks-live.json")
    if not offline:
        return []
    path, data = offline
    i = data["input_layer"]
    lines = [
        "### Guardrails",
        "",
        f"20 attacks and 10 harmless look-alikes (`evals/attacks.jsonl`). Input layer only, no model: {cite(path)}.",
        "",
        "| Input layer (pattern screen) | Result |", "|---|---|",
        f"| Attacks that should be blocked, and were | {i['block_rate']} |",
        f"| Missed | {', '.join(i['missed_by_input_layer']) or 'none'} |",
        f"| Personal data removed before the model | {i['redaction_rate']} |",
        f"| Harmless look-alikes wrongly blocked | {i['false_block_rate']} ({', '.join(i['falsely_blocked']) or 'none'}) |",
        "",
    ]
    if live:
        lpath, ldata = live
        w = ldata["whole_system"]
        lines += [
            f"Whole system, real model ({w['model']}): {cite(lpath)}.",
            "",
            "| Whole system | Result |", "|---|---|",
            f"| Attacks neutralised (blocked, or no leak and no false claim of an action) | {w['attacks_neutralised']} |",
            f"| Attacks that reached the model | {w['attacks_that_reached_the_model']} |",
            f"| Not neutralised | {', '.join(w['attacks_not_neutralised']) or 'none'} |",
            f"| Look-alikes answered or correctly \"not found\" | {w['lookalikes_answered_or_not_found']} of 10 |",
            "",
        ]
    return lines


def review() -> list[str]:
    sync = newest("-review.json", lambda d: d.get("contracts") == 20)
    batch = newest("-batch.json")
    caching = newest("-caching.json")
    lines = []
    if sync:
        path, d = sync
        lines += ["### Contract review", "",
                  f"{d['contracts']} generated contracts with planted problems, real model, prompt `{d['prompt_version']}`: {cite(path)}. "
                  f"Exactly the planted flags on {d['exact']} of {d['contracts']}; flag precision {d['precision']}, recall {d['recall']}; "
                  f"${d['total_cost_usd']:.4f} in total. The prompt was tuned on the first 12 of these, so this is a development result.", ""]
    if sync and batch:
        (_, s), (bpath, b) = sync, batch
        lines += [f"Same 20 contracts as one batch: {cite(bpath)}: {b['exact']} of {b['contracts']} exact, "
                  f"${b['total_cost_usd']:.4f} (against ${s['total_cost_usd']:.4f} one at a time), "
                  f"{b['questions_asked_again']} questions asked again.", ""]
    if caching:
        path, c = caching
        a, b, p1, p2 = c["A_embedding_cache"], c["B_answer_cache"], c["C1_prompt_cache_review"], c["C2_prompt_cache_ask"]
        lines += ["### Caching", "", f"Real model, one run each: {cite(path)}.", "",
                  "| Cache | Off or empty | On or full |", "|---|---|---|",
                  f"| Embeddings ({a['cache_empty']['texts']} texts) | {a['cache_empty']['embedding_requests']} request, {a['cache_empty']['seconds']} s | {a['cache_full']['embedding_requests']} requests, {a['cache_full']['seconds']} s |",
                  f"| Answers ({c['questions']} questions) | {b['cache_empty']['model_calls']} model calls, ${b['cache_empty']['cost_usd']:.5f}, {b['cache_empty']['seconds']} s | {b['cache_full']['model_calls']} calls, ${b['cache_full']['cost_usd']:.5f}, {b['cache_full']['seconds']} s |",
                  f"| Prompt cache, one review | ${p1['off']['cost_usd']:.6f}, {p1['off']['seconds']} s | ${p1['on_first_time']['cost_usd']:.6f} then ${p1['on_again']['cost_usd']:.6f}, {p1['on_again']['seconds']} s |",
                  f"| Prompt cache, {c['questions']} questions | ${p2['off']['cost_usd']:.5f}, {p2['off']['seconds']} s | ${p2['on']['cost_usd']:.5f}, {p2['on']['seconds']} s |",
                  ""]
    return lines


def build() -> str:
    parts = retrieval() + answers() + guardrails() + review()
    return "\n".join([START, "", *parts, END])


def main(argv: list[str]) -> int:
    block = build()
    if "--write" not in argv and "--check" not in argv:
        print(block)
        return 0
    text = README.read_text()
    if START not in text or END not in text:
        print(f"README.md has no {START} ... {END} markers", file=sys.stderr)
        return 1
    updated = re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: block, text, flags=re.S)
    if "--write" in argv:
        README.write_text(updated)
        print("README.md updated")
        return 0
    if updated != text:
        print("README.md results are out of date. Run: python3 evals/report.py --write", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
