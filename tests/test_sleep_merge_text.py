"""Deduplication retains original content, event time, and indexed embeddings."""

from contextlib import closing
import json
import sqlite3

import numpy as np
import pytest

from core.db import ensure_schema
from core.sleep import _merge_cluster, run_sleep_cycle

MODEL = "all-MiniLM-L6-v2"
OLD = "User has added 17 new postcards to their collection"
NEW = "User has added 25 new postcards to their collection"
EARLY = "2023-08-11T15:58:00"
LATE = "2023-11-30T03:48:00"
ORIGINAL, GENERATED = np.eye(2, 384, dtype=np.float32)
RESPONSES = [
    "I cannot confidently reconcile these notes.",
    {"note": "The two notes cannot be reliably merged into a single fact."},
    {"note": "User collects postcards as a hobby."},
    {"note": "User has added 17 new postcards to their collection, not 25."},
    {"note": "User has added 250 new postcards to their collection, not 17 or 25."},
    {"note": "User has added 25 new postcards to their collection (previously 17)."},
    {"note": "Completed: abcdef123456"},
    {"keep_note": 1},
    {"note": None},
]


def _connect(path):
    sqlite_vec = pytest.importorskip("sqlite_vec")
    conn = sqlite3.connect(path)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


def _db(tmp_path, *, duplicate=False):
    path = tmp_path / "g.db"
    ensure_schema(str(path))
    with closing(_connect(path)) as conn, conn:
        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS vec_embeddings USING vec0("
            "node_id TEXT PRIMARY KEY, embedding float[384] distance_metric=cosine)"
        )
        for nid, text, timestamp in (("old", NEW if duplicate else OLD, EARLY), ("new", NEW, LATE)):
            conn.execute(
                "INSERT INTO thought_nodes (id, content, timestamp, referent_time, node_type) "
                "VALUES (?, ?, ?, ?, 'fact')",
                (nid, text, timestamp, LATE if duplicate else timestamp),
            )
            conn.execute("INSERT INTO embeddings VALUES (?,?,?,?)", (nid, ORIGINAL.tobytes(), MODEL, EARLY))
            conn.execute("INSERT INTO vec_embeddings VALUES (?,?)", (nid, ORIGINAL.tobytes()))
    return path


def _snapshot(conn):
    return tuple(tuple(conn.execute(query)) for query in (
        "SELECT id,content,timestamp,referent_time,decayed FROM thought_nodes ORDER BY id",
        "SELECT node_id,vector,model,updated_at FROM embeddings ORDER BY node_id",
        "SELECT node_id,embedding FROM vec_embeddings ORDER BY node_id",
    ))


@pytest.mark.parametrize("answer", RESPONSES + [TimeoutError("model timed out")])
def test_sleep_never_replaces_conflicting_source_facts(tmp_path, answer):
    path = _db(tmp_path)
    with closing(_connect(path)) as conn:
        before = _snapshot(conn)
    calls, batches = [], []

    def model(prompt):
        calls.append(prompt)
        if isinstance(answer, Exception):
            raise answer
        return json.dumps(answer) if isinstance(answer, dict) else answer

    class Worker:
        def encode(self, texts):
            batches.extend(texts)
            return np.array([GENERATED for _ in texts])

    result = run_sleep_cycle(
        db_path=str(path), model_fn=model, embedding_model=MODEL,
        expected_dimension=384, embedding_client=Worker(), auto_embed=False,
    )
    assert result["status"] == "completed"
    assert result["dedup_candidates"] == 1
    assert result["dedup_components"] == result["dedup_llm_merges"] == 0
    assert not calls and not batches
    with closing(_connect(path)) as conn:
        assert _snapshot(conn) == before
        assert conn.execute("SELECT count(*) FROM decay_audit").fetchone() == (0,)


@pytest.mark.parametrize(("orphan_limit", "background_dream"), [
    (None, False), (0, False), (1, False), (None, True),
])
def test_duplicate_keeps_existing_newest_row_and_both_vectors(tmp_path, orphan_limit, background_dream):
    path = _db(tmp_path, duplicate=True)
    with closing(_connect(path)) as conn:
        before = _snapshot(conn)
    calls, batches = [], []

    class Worker:
        def encode(self, texts):
            batches.extend(texts)
            return np.array([GENERATED for _ in texts])

    result = run_sleep_cycle(
        db_path=str(path), model_fn=lambda prompt: calls.append(prompt),
        embedding_model=MODEL, expected_dimension=384, embedding_client=Worker(),
        auto_embed=False, orphan_limit=orphan_limit, background_dream=background_dream,
    )
    with closing(_connect(path)) as conn:
        after = _snapshot(conn)
        for left, right in zip(before, after):
            assert [row for row in left if row[0] == "new"] == [row for row in right if row[0] == "new"]
        assert [row[0] for row in after[0] if row[-1] == 1] == ["old"]
        assert conn.execute("SELECT node_id,decay_reason FROM decay_audit").fetchall() == [("old", "dedup_loser")]
    assert result["status"] == "completed"
    assert result["dedup_nodes_merged"] == 1 and result["dedup_llm_merges"] == 0
    assert not calls and not batches


@pytest.mark.parametrize(("column", "value"), [
    ("referent_time", EARLY), ("source_file", "other.md"), ("domain", "other"),
    ("tags", '["other"]'), ("node_type", "dream"), ("metadata", '{"confidence":"unknown"}'),
])
def test_identical_text_does_not_make_distinct_source_records_equivalent(tmp_path, column, value):
    path = _db(tmp_path, duplicate=True)
    with closing(_connect(path)) as conn, conn:
        conn.execute(f"UPDATE thought_nodes SET {column}=? WHERE id='old'", (value,))
        before = _snapshot(conn)
        assert _merge_cluster(conn, ["old", "new"]) is None
        assert _snapshot(conn) == before


@pytest.mark.parametrize("marker", [False, True])
def test_protected_evidence_is_not_deduplicated(tmp_path, marker):
    path = _db(tmp_path, duplicate=True)
    with closing(_connect(path)) as conn, conn:
        if marker:
            conn.execute("UPDATE thought_nodes SET content='Completed: abcdef123456'")
        else:
            conn.execute("UPDATE thought_nodes SET permanent=2")
        assert _merge_cluster(conn, ["old", "new"]) is None
        assert conn.execute("SELECT COUNT(*) FROM thought_nodes WHERE decayed=0").fetchone() == (2,)


def test_failed_second_duplicate_cluster_reports_first_commit(tmp_path):
    path = _db(tmp_path, duplicate=True)
    with closing(_connect(path)) as conn, conn:
        for nid in ("a", "b"):
            conn.execute(
                "INSERT INTO thought_nodes(id,content,node_type,timestamp,referent_time) "
                "VALUES (?,'User has 7 stamps.','fact',?,?)", (nid, LATE, LATE),
            )
            conn.execute("INSERT INTO embeddings VALUES (?,?,?,?)", (nid, GENERATED.tobytes(), MODEL, EARLY))
            conn.execute("INSERT INTO vec_embeddings VALUES (?,?)", (nid, GENERATED.tobytes()))
        conn.execute("""
            CREATE TRIGGER abort_second_decay BEFORE UPDATE OF decayed ON thought_nodes
            WHEN EXISTS (SELECT 1 FROM thought_nodes WHERE decayed=1)
            BEGIN SELECT RAISE(ABORT, 'synthetic second cluster failure'); END
        """)
    class Worker:
        def encode(self, texts):
            pytest.fail("the failed dedup cycle must not reach orphan repair")

    result = run_sleep_cycle(
        db_path=str(path), embedding_model=MODEL, expected_dimension=384,
        embedding_client=Worker(), auto_embed=False,
    )
    assert result["status"] == "partial"
    assert result["error"] == "sleep_cycle_failed"
    assert result["dedup_components"] == result["dedup_nodes_merged"] == 1
    assert result["dedup_llm_merges"] == 0
    with closing(_connect(path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM thought_nodes WHERE decayed=1").fetchone() == (1,)
        assert conn.execute("SELECT COUNT(*) FROM decay_audit").fetchone() == (1,)
        # Phase 9 and vec compaction have not run. Neither cluster loses its original vectors.
        ordinary = conn.execute("SELECT node_id,vector FROM embeddings ORDER BY node_id").fetchall()
        index = conn.execute("SELECT node_id,embedding FROM vec_embeddings ORDER BY node_id").fetchall()
        assert ordinary == index and len(ordinary) == 4
