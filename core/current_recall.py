"""Read-only date preference for explicit queries with verified source snapshots."""

import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Mapping, Optional

import numpy as np


@dataclass(frozen=True)
class CurrentRecallEvidence:
    """A source snapshot verified by the caller, not an assertion Cashew infers."""

    content: str
    referent_time: str
    source_file: Optional[str]
    fact_group: str = field(kw_only=True)


MAX_EVIDENCE = 32
_COSINE_BAND = 0.01
_CURRENT_QUESTION = re.compile(r"what is (?:the |my |our )?(?:current|latest) ([a-z][a-z -]{0,95})\??", re.I)
_NON_CURRENT_TERMS = {
    "after", "ago", "and", "as", "at", "before", "compare", "during", "earlier", "ever", "for", "former", "formerly",
    "historical", "history", "in", "last", "not", "on", "or", "past", "prior", "previous",
    "since", "then", "until", "versus", "when", "while", "yesterday",
}
_GENERIC_TERMS = {"count", "number", "of", "the", "total"}


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def _normalize_topic(words: list[str]) -> set[str]:
    return {word.removesuffix("s") if len(word) > 3 else word for word in words}


def current_topic(query: str) -> set[str]:
    match = _CURRENT_QUESTION.fullmatch(query.strip())
    if match is None:
        return set()
    words = _words(match[1])
    if _NON_CURRENT_TERMS.intersection(words):
        return set()
    return _normalize_topic(words) - _GENERIC_TERMS


def _event_day(value: str, now: datetime) -> Optional[date]:
    if not isinstance(value, str) or len(value) > 40 or "T" not in value:
        return None
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
        if parsed.tzinfo is not None and parsed <= now:
            return parsed.astimezone(timezone.utc).date()
    except (ValueError, OverflowError):
        pass
    return None


def _valid_fact_group(value: str) -> bool:
    if not isinstance(value, str) or not 1 <= len(value) <= 128 or not value.strip():
        return False
    try:
        return len(value.encode("utf-8")) <= 128
    except UnicodeEncodeError:
        return False


def prefer_current(
    topic: set[str], trusted: Mapping[str, CurrentRecallEvidence], nodes: dict,
    leader_id: str, leader_content: str, leader_score: float,
    query_vec: np.ndarray, query_norm: float,
) -> Optional[tuple[str, float]]:
    leader = trusted[leader_id]
    if not isinstance(leader, CurrentRecallEvidence) or not _valid_fact_group(leader.fact_group):
        return None
    now = datetime.now(timezone.utc)
    eligible = {}
    for nid, node in nodes.items():
        evidence = trusted[nid]
        if (
            not isinstance(evidence, CurrentRecallEvidence) or evidence.fact_group != leader.fact_group
            or not isinstance(evidence.content, str)
            or (evidence.content, evidence.referent_time, evidence.source_file) != node["source_snapshot"]
            or node["node_type"] not in {"fact", "core_memory"}
            or evidence.source_file == "sleep_protocol"
            or not topic <= _normalize_topic(_words(evidence.content))
        ):
            continue
        day = _event_day(evidence.referent_time, now)
        vector = node["vector"]
        if day is None or not isinstance(vector, bytes) or len(vector) != query_vec.nbytes:
            continue
        arr = np.frombuffer(vector, dtype=np.float32)
        norm = np.linalg.norm(arr)
        if not np.isfinite(norm) or norm == 0:
            continue
        score = float(np.dot(query_vec, arr) / (query_norm * norm))
        if np.isfinite(score):
            eligible[nid] = (day, score)

    if leader_id not in eligible or leader_content != nodes[leader_id]["content"]:
        return None
    leader_day, actual_score = eligible[leader_id]
    if not np.isfinite(leader_score) or abs(leader_score - actual_score) > 1e-6:
        return None
    options = [
        nid for nid, (day, score) in eligible.items()
        if day > leader_day and abs(score - actual_score) <= _COSINE_BAND
    ]
    if not options:
        return None
    winner = min(options, key=lambda nid: (-eligible[nid][0].toordinal(), -eligible[nid][1], nid))
    return winner, eligible[winner][1]
