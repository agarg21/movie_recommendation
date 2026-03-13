"""
Parse Netflix and Amazon Prime viewing history CSVs into a uniform list of movie titles.

Netflix CSV format:
    Title,Date
    "Movie Title","1/15/25"
    "Show: Season 1: Episode Name","1/14/25"

Prime Video CSV format (from amazon.com/gp/video/settings/watch-history):
    Title,Date Watched,Service
    "Movie Title","January 15, 2025","Prime Video"
"""

import csv
import io
import re
from dataclasses import dataclass
from datetime import datetime


@dataclass
class WatchedMovie:
    title: str
    watched_date: datetime


def _is_tv_episode(title: str) -> bool:
    """Return True if the title looks like a TV episode rather than a movie."""
    # Two or more ': ' in a title almost always means Show: Season/Series: Episode
    if title.count(": ") >= 2:
        return True

    # Explicit TV structural keywords anywhere in the title
    tv_keywords = [
        r"\bSeason \d+",
        r"\bSeries \d+",
        r"\bEpisode \d+",
        r"\bS\d+E\d+",
        r"\bChapter (One|Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten|\d+)",
        r"\bPart (1|2|3|4|5|6|7|8|9|I|II|III|IV|V)\b",
        r"Limited Series",
        r"Mini[- ]?Series",
        r": Volume \d+",
        r": Vol\. \d+",
    ]
    return any(re.search(p, title, re.IGNORECASE) for p in tv_keywords)


def parse_netflix_csv(content: str) -> list[WatchedMovie]:
    """
    Parse Netflix viewing history CSV.
    Filters out TV episodes, keeps only movies.
    """
    movies = []
    seen = set()

    reader = csv.DictReader(io.StringIO(content))
    for row in reader:
        title = row.get("Title", "").strip()
        date_str = row.get("Date", "").strip()

        if not title or not date_str:
            continue
        if _is_tv_episode(title):
            continue

        # Parse date — Netflix uses M/D/YY
        date = None
        for fmt in ("%m/%d/%y", "%d/%m/%y", "%Y-%m-%d"):
            try:
                date = datetime.strptime(date_str, fmt)
                break
            except ValueError:
                continue
        if date is None:
            continue

        if title not in seen:
            seen.add(title)
            movies.append(WatchedMovie(title=title, watched_date=date))

    return sorted(movies, key=lambda m: m.watched_date, reverse=True)


def parse_prime_csv(content: str) -> list[WatchedMovie]:
    """
    Parse Amazon Prime Video viewing history CSV.
    Handles Prime's date format: "January 15, 2025"
    """
    movies = []
    seen = set()

    reader = csv.DictReader(io.StringIO(content))
    for row in reader:
        # Prime may use different column names depending on export region
        title = (
            row.get("Title") or row.get("title") or ""
        ).strip()
        date_str = (
            row.get("Date Watched") or row.get("WatchedDate") or row.get("date") or ""
        ).strip()

        if not title or not date_str:
            continue
        if _is_tv_episode(title):
            continue

        date = None
        for fmt in ("%B %d, %Y", "%m/%d/%Y", "%Y-%m-%d", "%d/%m/%Y"):
            try:
                date = datetime.strptime(date_str, fmt)
                break
            except ValueError:
                continue
        if date is None:
            continue

        if title not in seen:
            seen.add(title)
            movies.append(WatchedMovie(title=title, watched_date=date))

    return sorted(movies, key=lambda m: m.watched_date, reverse=True)


def parse_viewing_history(content: str, source: str = "netflix") -> list[WatchedMovie]:
    """
    Unified entry point. source: 'netflix' or 'prime'
    """
    if source == "prime":
        return parse_prime_csv(content)
    return parse_netflix_csv(content)


def filter_by_years(movies: list[WatchedMovie], min_year: int = 2000) -> list[WatchedMovie]:
    """Keep only movies watched on or after min_year."""
    return [m for m in movies if m.watched_date.year >= min_year]
