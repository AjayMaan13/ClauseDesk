"""Pure scoring functions. No database, no network.

A "ranked" list is [(document, section, content), ...], best first.
"relevant" is a list of things the answer needs. Each is one need, or a list of
them when any one will do. A need names a document and either
  {doc, section}  a policy section, or
  {doc, spans}    text the chunk itself must contain (any one of the spans),
                  so contract answers do not depend on section names or ids.
"""


def flatten(text: str) -> str:
    """Ignore layout and case when looking for a span inside a chunk."""
    return " ".join(text.split()).casefold()


def matches(result, option: dict) -> bool:
    if result[0] != option["doc"]:
        return False
    if "spans" in option:
        content = flatten(result[2])
        return any(flatten(span) in content for span in option["spans"])
    return result[1] == option["section"]


def _matches(result, need) -> bool:
    options = need if isinstance(need, list) else [need]
    return any(matches(result, option) for option in options)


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


def threshold_rates(answerable: list[float], unanswerable: list[float], threshold: float) -> dict:
    """"Answer" means score >= threshold."""
    return {
        "answerable_kept": sum(score >= threshold for score in answerable) / len(answerable),
        "unanswerable_caught": sum(score < threshold for score in unanswerable) / len(unanswerable),
    }


def choose_threshold(answerable: list[float], unanswerable: list[float]) -> dict:
    """Pick the top-score cut-off that best separates the two groups.

    Maximizes the average of the two success rates; ties go to the lower
    threshold, which refuses less.
    """
    scores = sorted(set(answerable + unanswerable))
    midpoints = [(a + b) / 2 for a, b in zip(scores, scores[1:])]
    best = None
    for threshold in [scores[0], *midpoints]:
        rates = threshold_rates(answerable, unanswerable, threshold)
        if best is None or sum(rates.values()) > best["answerable_kept"] + best["unanswerable_caught"]:
            best = {"threshold": threshold, **rates}
    return best
