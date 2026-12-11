"""Pure scoring functions. No database, no network.

A "ranked" list is [(document, section), ...], best first.
"relevant" is a list of things the answer needs. Each is one {doc, section},
or a list of them when any one will do.
"""


def _matches(result: tuple[str, str | None], need) -> bool:
    options = need if isinstance(need, list) else [need]
    return any(result == (option["doc"], option["section"]) for option in options)


def recall_at(ranked, relevant, k: int = 5) -> float:
    """Fraction of needed sections that appear in the top k."""
    found = sum(any(_matches(result, need) for result in ranked[:k]) for need in relevant)
    return found / len(relevant)


def reciprocal_rank(ranked, relevant, k: int = 10) -> float:
    """1 / position of the first useful result, or 0 if none is in the top k."""
    for position, result in enumerate(ranked[:k], start=1):
        if any(_matches(result, need) for need in relevant):
            return 1 / position
    return 0.0


def choose_threshold(answerable: list[float], unanswerable: list[float]) -> dict:
    """Pick the top-score cut-off that best separates the two groups.

    "Answer" means score >= threshold. Maximizes the average of the two success
    rates; ties go to the lower threshold, which refuses less.
    """
    scores = sorted(set(answerable + unanswerable))
    midpoints = [(a + b) / 2 for a, b in zip(scores, scores[1:])]
    best = None
    for threshold in [scores[0], *midpoints]:
        kept = sum(score >= threshold for score in answerable) / len(answerable)
        caught = sum(score < threshold for score in unanswerable) / len(unanswerable)
        if best is None or kept + caught > best["answerable_kept"] + best["unanswerable_caught"]:
            best = {
                "threshold": threshold,
                "answerable_kept": kept,
                "unanswerable_caught": caught,
            }
    return best
