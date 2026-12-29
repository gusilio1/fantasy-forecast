"""
Fantasy matchup calendar shared by every pipeline step.

Matchups are Monday-to-Sunday weeks, except the ones listed in LONG_MATCHUPS (ESPN merges the
All-Star break into one longer matchup). run_pipeline.py works out the current matchup and passes
it on to every step as WEEK_START (first day) and MATCHUP_DAYS (its length).

Day labels: "Mon" ... "Sun" for the first week, then "Mon2" ... "Sun2" for a second week, so
every day of a matchup has its own label. The site shows them as plain weekday names with dates.
"""
import os
from datetime import date, timedelta

# (first day, number of days) of every matchup longer than one week. 2026-27: week 18 runs
# 15-28 February (it contains the All-Star break). Update this each season from ESPN's schedule.
LONG_MATCHUPS = [
    ("2027-02-15", 14),
]

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _long():
    return [(date.fromisoformat(s), int(n)) for s, n in LONG_MATCHUPS]


def matchup_containing(d: date) -> tuple[date, int]:
    """(first day, number of days) of the matchup that contains day d."""
    for start, n in _long():
        if start <= d < start + timedelta(days=n):
            return start, n
    return d - timedelta(days=d.weekday()), 7


def next_matchup(start: date, n: int) -> tuple[date, int]:
    return matchup_containing(start + timedelta(days=n))


def previous_matchup(start: date) -> tuple[date, int]:
    return matchup_containing(start - timedelta(days=1))


def day_labels(n: int) -> list[str]:
    """['Mon', ..., 'Sun'] for 7 days; ['Mon', ..., 'Sun', 'Mon2', ..., 'Sun2'] for 14."""
    return [WEEKDAYS[i % 7] + ("" if i < 7 else str(i // 7 + 1)) for i in range(n)]


def current_matchup() -> tuple[date, int]:
    """The matchup to forecast: WEEK_START / MATCHUP_DAYS if set (run_pipeline.py sets both)."""
    ws = os.environ.get("WEEK_START", "").strip()
    if ws:
        start = date.fromisoformat(ws[:10])
    else:
        from datetime import datetime
        from zoneinfo import ZoneInfo
        start = matchup_containing(datetime.now(ZoneInfo("America/New_York")).date())[0]
    n = os.environ.get("MATCHUP_DAYS", "").strip()
    if n:
        return start, int(n)
    return matchup_containing(start)
