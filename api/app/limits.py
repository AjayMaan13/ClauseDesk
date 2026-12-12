"""Two limits that keep a public demo from being abused.

1. Wrong passwords. A client address may get the password wrong 5 times in 15
   minutes; then login answers "429 try later" until the oldest mistake ages out.
   There is also a brake on ALL addresses together (30 in 15 minutes), because
   behind a proxy the address can be hard to trust.
   The counts live in memory, so they reset when the server restarts and are
   per server process. With more than one replica, move them to the database.

2. Money. All model calls together may cost at most DAILY_BUDGET_USD in any
   rolling 24 hours (0 turns the limit off). Every ask and review writes its cost
   to the usage_log table; before starting a new one we add up the last day.
   This protects the OpenRouter credit if somebody finds the demo password.
   It is a backstop: also set a spend limit on the OpenRouter key itself.
"""

import time
from collections import defaultdict, deque

from app.config import settings

WINDOW_SECONDS = 15 * 60
MAX_FAILURES_PER_CLIENT = 5
MAX_FAILURES_OVERALL = 30


class LoginLimiter:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._failures: dict[str, deque] = defaultdict(deque)

    def _recent(self, key: str) -> deque:
        failures = self._failures[key]
        while failures and self._clock() - failures[0] > WINDOW_SECONDS:
            failures.popleft()
        return failures

    def blocked(self, client: str) -> bool:
        return (
            len(self._recent(client)) >= MAX_FAILURES_PER_CLIENT
            or len(self._recent("*")) >= MAX_FAILURES_OVERALL
        )

    def record_failure(self, client: str) -> None:
        now = self._clock()
        self._failures[client].append(now)
        self._failures["*"].append(now)

    def reset(self) -> None:
        self._failures.clear()


login_limiter = LoginLimiter()


def record_spend(conn, user: str, kind: str, cost_usd: float) -> None:
    if cost_usd > 0:
        conn.execute(
            "INSERT INTO usage_log (user_id, kind, cost_usd) VALUES (%s, %s, %s)",
            (user, kind, cost_usd),
        )


def spent_last_day(conn) -> float:
    (total,) = conn.execute(
        "SELECT coalesce(sum(cost_usd), 0) FROM usage_log WHERE at > now() - interval '24 hours'"
    ).fetchone()
    return float(total)


def over_budget(conn) -> bool:
    limit = settings.daily_budget_usd
    return limit > 0 and spent_last_day(conn) >= limit
