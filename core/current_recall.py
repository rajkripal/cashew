"""Read-only date preference for explicit queries with verified source snapshots."""

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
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
_CURRENT_QUESTION = re.compile(
    r"what is (?:the |my |our )?(?:current|latest) ([^\W\d_]+(?:[ -][^\W\d_]+)*)\??", re.I
)
_NON_CURRENT_TERMS = {
    "after", "ago", "and", "as", "at", "before", "between", "by", "circa", "compare", "during",
    "earlier", "ever", "for", "former", "formerly", "from", "historical", "history", "in",
    "last", "month", "months", "next", "not", "now", "on", "or", "past", "prior", "previous",
    "quarter", "quarters", "since", "this",
    "then", "through", "to", "today", "tomorrow", "until", "versus", "vs", "week",
    "weeks", "when", "while", "within", "year", "years", "yesterday",
    "jan", "january", "feb", "february", "mar", "march", "apr", "april", "may", "jun", "june",
    "jul", "july", "aug", "august", "sep", "sept", "september", "oct", "october", "nov",
    "november", "dec", "december", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday",
}
_EVENT_TIME = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T(?:[01][0-9]|2[0-3]):[0-5][0-9]"
    r"(?::[0-5][0-9](?:\.[0-9]{1,6})?)?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)


def _event_time(value: str, now: datetime) -> Optional[datetime]:
    # fromisoformat accepts overflowing offset minutes. Check syntax first.
    if (
        not isinstance(value, str) or len(value) > 40 or value.endswith("-00:00")
        or _EVENT_TIME.fullmatch(value) is None
    ):
        return None
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
        if parsed <= now:
            return parsed.astimezone(timezone.utc)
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


def current_topic(query: str) -> Optional[str]:
    question = query.strip()
    match = _CURRENT_QUESTION.fullmatch(question) if len(question) <= 160 else None
    if match is None or not _valid_fact_group(match[1]):
        return None
    if _NON_CURRENT_TERMS.intersection(re.split("[ -]", match[1].casefold())):
        return None
    return match[1]


def matches_topic(evidence: Optional[CurrentRecallEvidence], topic: str) -> bool:
    return isinstance(evidence, CurrentRecallEvidence) and evidence.fact_group == topic


def prefer_current(
    topic: str, trusted: Mapping[str, CurrentRecallEvidence], nodes: dict,
    leader_id: str, leader_content: str, leader_score: float,
    query_vec: np.ndarray, query_norm: float,
) -> Optional[tuple[str, float]]:
    now = datetime.now(timezone.utc)
    eligible = {}
    claims_at_time = {}
    for nid, node in nodes.items():
        evidence = trusted[nid]
        if (
            not matches_topic(evidence, topic)
            or not isinstance(evidence.content, str)
            or (evidence.content, evidence.referent_time, evidence.source_file) != node["source_snapshot"]
            or node["node_type"] not in {"fact", "core_memory"}
            or evidence.source_file == "sleep_protocol"
        ):
            continue
        event_time = _event_time(evidence.referent_time, now)
        if event_time is None:
            continue
        claims_at_time.setdefault(event_time, set()).add(evidence.content)
        vector = node["vector"]
        if not isinstance(vector, bytes) or len(vector) != query_vec.nbytes:
            continue
        arr = np.frombuffer(vector, dtype=np.float32)
        norm = np.linalg.norm(arr)
        if not np.isfinite(norm) or norm == 0:
            continue
        score = float(np.dot(query_vec, arr) / (query_norm * norm))
        if np.isfinite(score):
            eligible[nid] = (event_time, score)

    if leader_id not in eligible or leader_content != nodes[leader_id]["content"]:
        return None
    leader_time, actual_score = eligible[leader_id]
    if not np.isfinite(leader_score) or abs(leader_score - actual_score) > 1e-6:
        return None
    options = [nid for nid, (_, score) in eligible.items() if abs(score - actual_score) <= _COSINE_BAND]
    latest_time = max(eligible[nid][0] for nid in options)
    if len(claims_at_time[latest_time]) != 1:
        return None
    if not any(eligible[nid][0].date() < latest_time.date() for nid in options):
        return None
    if latest_time == leader_time:
        return leader_id, actual_score
    if latest_time.date() == leader_time.date():
        return None
    winner = min(
        (nid for nid in options if eligible[nid][0] == latest_time), key=lambda nid: (-eligible[nid][1], nid),
    )
    return winner, eligible[winner][1]
