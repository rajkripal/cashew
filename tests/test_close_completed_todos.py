"""Sleep closes commitment nodes cited by ID in a Completed: node."""

import os
import sqlite3
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.db import ensure_schema
from core.decay_audit import ensure_decay_audit_schema
from core.sleep import (
    _close_completed_todos,
    _evaluate_permanence,
    _generate_dream,
    _promote_core_memories,
    _run_dedup,
    close_completed_todos,
)

TODO_A = "aaaaaaaaaaa1"
TODO_B = "bbbbbbbbbbb2"
FACT = "ccccccccccc3"
OLD_TODO = "ddddddddddd4"
PINNED = "eeeeeeeeeee5"
DONE_1 = "f00000000001"
DONE_2 = "f00000000002"


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / "graph.db")
    ensure_schema(path)
    conn = sqlite3.connect(path)
    ensure_decay_audit_schema(conn)
    conn.commit()
    conn.close()
    return path


def _add(path, nid, content, node_type="commitment", decayed=0, permanent=0):
    conn = sqlite3.connect(path)
    conn.execute(
        "INSERT INTO thought_nodes (id, content, node_type, timestamp, decayed, permanent) "
        "VALUES (?, ?, ?, '2026-01-01T00:00:00+00:00', ?, ?)",
        (nid, content, node_type, decayed, permanent),
    )
    conn.commit()
    conn.close()


def _decayed(path):
    conn = sqlite3.connect(path)
    rows = conn.execute("SELECT id FROM thought_nodes WHERE decayed = 1").fetchall()
    conn.close()
    return {r[0] for r in rows}


def _audit(path):
    conn = sqlite3.connect(path)
    rows = conn.execute(
        "SELECT node_id, decay_reason FROM decay_audit ORDER BY id"
    ).fetchall()
    conn.close()
    return rows


def test_decays_cited_commitment(db):
    _add(db, TODO_A, "TODO: renew passport")
    _add(db, DONE_1, f"Completed: renewed ({TODO_A})", "fact")
    assert close_completed_todos(db) == [(DONE_1, TODO_A)]
    assert _decayed(db) == {TODO_A}
    assert _audit(db) == [(TODO_A, "completed_todo")]


def test_ignores_cited_non_commitment(db):
    _add(db, FACT, "Passport office is on 5th street", "fact")
    _add(db, DONE_1, f"Completed: closed {FACT}", "fact")
    assert close_completed_todos(db) == []
    assert _decayed(db) == set()


def test_ignores_already_decayed(db):
    _add(db, OLD_TODO, "TODO: old thing", decayed=1)
    _add(db, DONE_1, f"Completed: {OLD_TODO}", "fact")
    assert close_completed_todos(db) == []
    assert _audit(db) == []


def test_never_decays_explicit_pin(db):
    _add(db, PINNED, "TODO: pinned commitment", permanent=2)
    _add(db, DONE_1, f"Completed: {PINNED}", "fact")
    assert close_completed_todos(db) == []
    assert _decayed(db) == set()


def test_ranked_commitment_keeps_identity_and_can_close(db):
    _add(db, TODO_A, "TODO: a")
    _add(db, FACT, "Another useful thought", "fact")
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE thought_nodes SET access_count=20 WHERE id=?", (TODO_A,))
        conn.commit()
        _evaluate_permanence(conn)
        _promote_core_memories(conn, {TODO_A: {"fitness": 10}, FACT: {"fitness": 1}})
        before = conn.execute(
            "SELECT id, node_type, permanent FROM thought_nodes ORDER BY id"
        ).fetchall()
        _promote_core_memories(conn, {TODO_A: {"fitness": 1}, FACT: {"fitness": 10}})
        after = conn.execute(
            "SELECT id, node_type, permanent FROM thought_nodes ORDER BY id"
        ).fetchall()

    assert before == after == [(TODO_A, "commitment", 1), (FACT, "core_memory", 1)]
    _add(db, DONE_1, f"Completed: fixed {TODO_A}", "fact")
    assert close_completed_todos(db, dry_run=True) == [(DONE_1, TODO_A)]
    assert close_completed_todos(db) == [(DONE_1, TODO_A)]
    assert close_completed_todos(db) == []
    assert _audit(db) == [(TODO_A, "completed_todo")]
    with sqlite3.connect(db) as conn:
        assert conn.execute(
            "SELECT node_type, permanent, decayed FROM thought_nodes WHERE id=?", (TODO_A,)
        ).fetchone() == ("commitment", 0, 1)


def test_never_decays_completed_node(db):
    _add(db, DONE_1, "Completed: first pass", "commitment")
    _add(db, DONE_2, f"Completed: closed {DONE_1}", "commitment")
    assert close_completed_todos(db) == []
    assert _decayed(db) == set()


def test_multiple_ids_in_one_note(db):
    _add(db, TODO_A, "TODO: a")
    _add(db, TODO_B, "TODO: b")
    _add(db, FACT, "a fact", "fact")
    _add(db, DONE_1, f"Completed: {TODO_A}, {TODO_B} and {FACT}", "fact")
    assert close_completed_todos(db) == [(DONE_1, TODO_A), (DONE_1, TODO_B)]
    assert _decayed(db) == {TODO_A, TODO_B}


def test_unknown_ids_and_non_ids_ignored(db):
    _add(db, TODO_A, "TODO: a")
    _add(db, DONE_1, "Completed: 999999999999", "fact")
    _add(db, DONE_2, "Completed: aaaaaaaaaaa1b, aaaaaaaaaaa", "fact")
    assert close_completed_todos(db) == []
    assert _decayed(db) == set()


def test_requires_completed_prefix(db):
    _add(db, TODO_A, "TODO: a")
    _add(db, DONE_1, f"Not completed yet: {TODO_A}", "fact")
    assert close_completed_todos(db) == []


def test_decayed_completion_note_is_ignored(db):
    _add(db, TODO_A, "TODO: a")
    _add(db, DONE_1, f"Completed: {TODO_A}", "fact", decayed=1)
    assert close_completed_todos(db) == []


def test_idempotent(db):
    _add(db, TODO_A, "TODO: a")
    _add(db, DONE_1, f"Completed: {TODO_A}", "fact")
    _add(db, DONE_2, f"Completed: also {TODO_A}", "fact")
    first = close_completed_todos(db)
    assert len(first) == 1 and first[0][1] == TODO_A
    assert close_completed_todos(db) == []
    assert len(_audit(db)) == 1


def test_dry_run_writes_nothing(db):
    _add(db, TODO_A, "TODO: a")
    _add(db, DONE_1, f"Completed: {TODO_A}", "fact")
    conn = sqlite3.connect(db)
    before = conn.total_changes
    pairs = _close_completed_todos(conn, dry_run=True)
    assert conn.total_changes == before
    conn.close()
    assert pairs == [(DONE_1, TODO_A)]
    assert _decayed(db) == set()
    assert _audit(db) == []


def test_id_in_later_sentence_not_closed(db):
    _add(db, TODO_A, "TODO: a")
    _add(db, TODO_B, "TODO: b")
    _add(db, DONE_1, f"Completed: closed {TODO_A}. Still tracked: {TODO_B}.", "fact")
    assert close_completed_todos(db) == [(DONE_1, TODO_A)]


def test_id_after_dash_separator_not_closed(db):
    _add(db, TODO_A, "TODO: a")
    _add(db, TODO_B, "TODO: b")
    _add(db, OLD_TODO, "TODO: d")
    _add(db, DONE_1, f"Completed: closed {TODO_A} \u2014 see {TODO_B}", "fact")
    _add(db, DONE_2, f"Completed: closed something - see {OLD_TODO}", "fact")
    assert close_completed_todos(db) == [(DONE_1, TODO_A)]


@pytest.mark.parametrize("hedge", [
    "attempted commitment", "Partially closed", "not closed:", "still open:",
    "still pending:", "blocked on", "NOT DONE:",
])
def test_hedged_leading_clause_closes_nothing(db, hedge):
    _add(db, TODO_A, "TODO: a")
    _add(db, DONE_1, f"Completed: {hedge} {TODO_A} (desc)", "fact")
    assert close_completed_todos(db) == []


@pytest.mark.parametrize("claim", [
    "may have fixed {id}, needs verification",
    "Might have fixed {id}",
    "possibly resolved {id}",
    "fixed {id}, verification pending",
    "fixed {id}?",
    "did not fix {id}",
    "{id} isn't resolved",
    "unable to complete {id}",
    "Failed to complete {id}.",
    "I doubt we resolved {id}.",
    "Discussed whether to close {id}.",
    "fixed a separate widget, but could not reproduce {id}",
    "renewed membership; see {id} for separate work.",
    "{id} was never resolved",
    "fixed {id} (really?)",
    "fixed {id} - needs verification",
    "confirmed failure of {id}.",
    "verified unsuccessful repair of {id}.",
    "confirmed that errors remain for {id}.",
    "fixed {id}. Still needs verification.",
    "fixed {id}. Still tracked: {id}.",
    "fixed {id} - see {id}",
    "fixed {id} - see bbbbbbbbbbb2, but needs verification",
    "fixed {id}\nStill tracked: bbbbbbbbbbb2",
])
def test_unconfirmed_completion_leaves_commitment_open(db, claim):
    _add(db, TODO_A, "TODO: fix the widget")
    _add(db, DONE_1, f"Completed: {claim.format(id=TODO_A)}", "fact")
    preview = close_completed_todos(db, dry_run=True)
    assert close_completed_todos(db) == []
    assert preview == []
    assert _decayed(db) == set()
    assert _audit(db) == []

    _add(db, DONE_2, f"Completed: fixed ({TODO_A})", "fact")
    assert close_completed_todos(db) == [(DONE_2, TODO_A)]
    assert _decayed(db) == {TODO_A}
    assert _audit(db) == [(TODO_A, "completed_todo")]
    assert close_completed_todos(db) == []


@pytest.mark.parametrize("claim", [
    "{id}",
    "fixed {id}",
    "We fixed {id}",
    "renewed ({id}).",
    "updated ({id})",
    "closed commitment {id}",
])
def test_affirmative_completion_closes_commitment(db, claim):
    _add(db, TODO_A, "TODO: a")
    _add(db, DONE_1, f"Completed: {claim.format(id=TODO_A)}", "fact")
    assert close_completed_todos(db) == [(DONE_1, TODO_A)]
    assert _decayed(db) == {TODO_A}
    assert _audit(db) == [(TODO_A, "completed_todo")]


def test_mixed_outcome_is_not_a_completion_citation(db):
    _add(db, TODO_A, "TODO: fix the first widget")
    _add(db, TODO_B, "TODO: fix the second widget")
    _add(db, DONE_1, f"Completed: fixed {TODO_A}, failed to complete {TODO_B}", "fact")
    assert close_completed_todos(db) == []
    assert _decayed(db) == set()


def test_disjoint_dashed_reference_does_not_veto_closure(db):
    _add(db, TODO_A, "TODO: a")
    _add(db, TODO_B, "TODO: b")
    _add(db, DONE_1, f"Completed: fixed {TODO_A} - see {TODO_B}", "fact")
    assert close_completed_todos(db) == [(DONE_1, TODO_A)]
    assert _decayed(db) == {TODO_A}


@pytest.mark.parametrize(("legacy", "normalized"), [
    ("renewed passport ({a})", "renewed ({a})"),
    ("updated the May calendar ({a})", "updated ({a})"),
    ("closed {a} (desc) \u2014 see {b}", "closed {a} \u2014 see {b}"),
    ("closed commitments {a}, {b} (dim-mismatch bug). Result: fixed in #130.",
     "closed commitments {a}, {b}"),
    ("fixed {a}. Result: fixed in #130.", "fixed {a}"),
    ("fixed {a} - {b} still pending", "fixed {a}. Still tracked: {b}."),
])
def test_legacy_prose_requires_an_explicit_record(db, legacy, normalized):
    _add(db, TODO_A, "TODO: a")
    _add(db, TODO_B, "TODO: b")
    _add(db, DONE_1, "Completed: " + legacy.format(a=TODO_A, b=TODO_B), "fact")
    assert close_completed_todos(db) == []
    assert _decayed(db) == set()
    assert _audit(db) == []

    _add(db, DONE_2, "Completed: " + normalized.format(a=TODO_A, b=TODO_B), "fact")
    expected = [(DONE_2, TODO_A)]
    if normalized == "closed commitments {a}, {b}":
        expected.append((DONE_2, TODO_B))
    assert close_completed_todos(db) == expected
    assert _decayed(db) == {tid for _, tid in expected}
    assert _audit(db) == [(tid, "completed_todo") for _, tid in expected]


def test_dedup_does_not_erase_lower_ranked_confirmed_completion(db):
    _add(db, TODO_A, "TODO: fix the widget")
    _add(db, DONE_1, f"Completed: may have fixed {TODO_A}", "fact")
    _add(db, DONE_2, f"Completed: fixed {TODO_A}", "fact")
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE thought_nodes SET access_count=20 WHERE id=?", (DONE_1,))
        conn.commit()
        stats = _run_dedup(conn, [DONE_1, DONE_2], np.array([[0, 1]]))
    assert stats["components"] == 0

    assert close_completed_todos(db) == [(DONE_2, TODO_A)]
    assert _decayed(db) == {TODO_A}


@pytest.mark.parametrize("promote", [False, True])
def test_materialized_dream_is_not_completion_evidence(db, promote):
    _add(db, TODO_A, "TODO: fix the widget")
    _add(db, FACT, "The widget needs maintenance.", "fact")
    _add(db, DONE_1, "The widget was inspected.", "fact")
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE thought_nodes SET source_file='maintenance.md' WHERE id=?", (FACT,))
        conn.execute("UPDATE thought_nodes SET source_file='inspection.md' WHERE id=?", (DONE_1,))
        conn.commit()
        marker = f"Completed: fixed {TODO_A}"
        dream_id = _generate_dream(conn, [(FACT, DONE_1, 0.9)], lambda _: marker)
        assert dream_id
        if promote:
            _promote_core_memories(conn, {dream_id: {"fitness": 10}})
        assert conn.execute(
            "SELECT content, node_type, source_file FROM thought_nodes WHERE id=?", (dream_id,)
        ).fetchone() == (marker, "core_memory" if promote else "dream", "sleep_protocol")

    assert close_completed_todos(db, dry_run=True) == []
    assert close_completed_todos(db) == []
    assert _decayed(db) == set()
    assert _audit(db) == []
    _add(db, DONE_2, f"Completed: fixed {TODO_A}", "fact")
    assert close_completed_todos(db) == [(DONE_2, TODO_A)]
    assert _audit(db) == [(TODO_A, "completed_todo")]


def test_id_list_in_leading_parenthetical_closed(db):
    _add(db, TODO_A, "TODO: a")
    _add(db, TODO_B, "TODO: b")
    _add(db, OLD_TODO, "TODO: d")
    _add(db, DONE_1,
         f"Completed: closed commitments ({TODO_A}, {TODO_B}, {OLD_TODO}).", "fact")
    assert close_completed_todos(db) == [
        (DONE_1, TODO_A), (DONE_1, TODO_B), (DONE_1, OLD_TODO)
    ]
