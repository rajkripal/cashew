"""Dedup keeps the newest value of an updated fact.

Without a model the newest node wins the keeper tiebreak. With one, the
keeper's content becomes a merged statement dated to the cluster's newest.
"""

import json
import sqlite3
from unittest.mock import patch

import numpy as np
import pytest

from core.decay_audit import ensure_decay_audit_schema
from core.sleep import MAX_LLM_MERGES_PER_CYCLE, _merge_cluster, _run_dedup, run_sleep_cycle

OLD = ("old", "User has added 17 new postcards to their collection", "2023-08-11T15:58:00")
NEW = ("new", "User has added 25 new postcards to their collection", "2023-11-30T03:48:00")
MERGED = "User has added 25 new postcards to their collection as of 2023-11-30 (17 as of 2023-08-11)"


def _db(tmp_path):
    path = tmp_path / "g.db"
    conn = sqlite3.connect(str(path))
    conn.executescript("""
        CREATE TABLE thought_nodes(id TEXT PRIMARY KEY, content TEXT NOT NULL,
            node_type TEXT NOT NULL DEFAULT 'fact', timestamp TEXT, referent_time TEXT,
            mood_state TEXT, metadata TEXT, source_file TEXT, domain TEXT DEFAULT 'user',
            decayed INTEGER DEFAULT 0, permanent INTEGER DEFAULT 0,
            access_count INTEGER DEFAULT 0, last_accessed TEXT, tags TEXT);
        CREATE TABLE derivation_edges(parent_id TEXT NOT NULL, child_id TEXT NOT NULL,
            weight REAL NOT NULL DEFAULT 1.0, reasoning TEXT,
            PRIMARY KEY (parent_id, child_id));
        CREATE TABLE embeddings(node_id TEXT PRIMARY KEY, vector BLOB NOT NULL,
            model TEXT NOT NULL, updated_at TEXT NOT NULL);
    """)
    ensure_decay_audit_schema(conn)
    for nid, content, ts in (OLD, NEW):
        conn.execute(
            "INSERT INTO thought_nodes(id, content, timestamp, referent_time) VALUES (?, ?, ?, ?)",
            (nid, content, ts, ts),
        )
    conn.executemany(
        "INSERT INTO thought_nodes(id, content, timestamp) VALUES (?, ?, '2023-01-01')",
        [("a", "User started collecting postcards again"), ("b", "User likes antique shops")],
    )
    conn.executemany(
        "INSERT INTO derivation_edges(parent_id, child_id) VALUES (?, ?)",
        [("a", "old"), ("new", "b")],
    )
    conn.commit()
    return path, conn


def _node(conn, nid):
    return conn.execute(
        "SELECT content, timestamp, referent_time, decayed FROM thought_nodes WHERE id=?", (nid,)
    ).fetchone()


def _edges(conn):
    return set(conn.execute("SELECT parent_id, child_id FROM derivation_edges").fetchall())


def test_keeper_tiebreak_prefers_newest(tmp_path):
    _, conn = _db(tmp_path)

    assert _merge_cluster(conn, ["old", "new"]) == "new"
    assert _node(conn, "new") == (NEW[1], NEW[2], NEW[2], 0)
    assert _node(conn, "old")[3] == 1


def test_model_fn_writes_merged_text_into_keeper(tmp_path):
    _, conn = _db(tmp_path)
    # Access makes the older node the keeper, so the merge must carry the new value over.
    conn.execute("UPDATE thought_nodes SET access_count=3 WHERE id='old'")
    prompts = []

    def model_fn(prompt):
        prompts.append(prompt)
        return json.dumps({"note": MERGED})

    stats = {}
    assert _merge_cluster(
        conn, ["old", "new"], model_fn=model_fn, reembed=True, stats=stats,
    ) == "old"

    assert stats == {"llm_merge_calls": 1, "llm_merges": 1}
    assert _node(conn, "old") == (MERGED, NEW[2], NEW[2], 0)
    assert _node(conn, "new")[3] == 1
    assert _edges(conn) == {("a", "old"), ("old", "b")}
    # Notes go oldest first with their dates so the model can tell which is current.
    notes = prompts[0][prompts[0].index("NOTE 1"):]
    assert notes.index("2023-08-11") < notes.index(OLD[1]) < notes.index("2023-11-30") < notes.index(NEW[1])
    meta = conn.execute("SELECT metadata FROM decay_audit WHERE node_id='new'").fetchone()[0]
    assert json.loads(meta) == {"merged_text": True}


@pytest.mark.parametrize("model_fn", [
    lambda p: (_ for _ in ()).throw(TimeoutError("model timed out")),
    lambda p: "",
    lambda p: None,
    lambda p: "## Merged\n- " + "x" * 400,
])
def test_failed_model_fn_falls_back_to_newest_keeper(tmp_path, model_fn):
    _, conn = _db(tmp_path)

    stats = {}
    assert _merge_cluster(
        conn, ["old", "new"], model_fn=model_fn, reembed=True, stats=stats,
    ) == "new"

    assert stats == {"llm_merge_calls": 1}
    assert _node(conn, "new") == (NEW[1], NEW[2], NEW[2], 0)
    assert _node(conn, "old")[3] == 1
    assert _edges(conn) == {("a", "new"), ("new", "b")}
    assert conn.execute("SELECT metadata FROM decay_audit WHERE node_id='old'").fetchone()[0] is None


def test_pinned_keeper_is_not_rewritten(tmp_path):
    _, conn = _db(tmp_path)
    conn.execute("UPDATE thought_nodes SET permanent=2 WHERE id='old'")
    calls = []

    assert _merge_cluster(
        conn, ["old", "new"], reembed=True,
        model_fn=lambda p: calls.append(p) or json.dumps({"note": MERGED}),
    ) == "old"

    assert calls == []
    assert _node(conn, "old") == (OLD[1], OLD[2], OLD[2], 0)
    assert _node(conn, "new")[3] == 1


def test_llm_merges_are_capped_per_cycle(tmp_path):
    _, conn = _db(tmp_path)
    n = MAX_LLM_MERGES_PER_CYCLE + 2
    ids = []
    for i in range(n):
        ids += [f"x{i}", f"y{i}"]
        conn.executemany(
            "INSERT INTO thought_nodes(id, content, timestamp) VALUES (?, ?, ?)",
            [(f"x{i}", f"Duplicate fact number {i}", "2024-01-01"),
             (f"y{i}", f"Duplicate fact number {i}.", "2024-02-01")],
        )
    pairs = np.array([[2 * i, 2 * i + 1] for i in range(n)])
    calls = []

    def merge_fact(prompt):
        calls.append(prompt)
        [first_note, _] = [line for line in prompt.splitlines() if line.startswith("Duplicate fact")]
        return json.dumps({"note": first_note})

    stats = _run_dedup(
        conn, ids, pairs, reembed=True,
        model_fn=merge_fact,
    )

    assert len(calls) == MAX_LLM_MERGES_PER_CYCLE
    assert stats["llm_merges"] == MAX_LLM_MERGES_PER_CYCLE
    assert stats["components"] == n


@pytest.mark.parametrize("failure", [None, RuntimeError, KeyboardInterrupt, sqlite3.IntegrityError])
def test_sleep_cycle_merges_and_invalidates_both_indexes(tmp_path, failure):
    sqlite_vec = pytest.importorskip("sqlite_vec")
    path, conn = _db(tmp_path)
    vec = np.full(384, 384 ** -0.5, dtype=np.float32)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute(
        "CREATE VIRTUAL TABLE vec_embeddings USING vec0("
        "node_id TEXT PRIMARY KEY, embedding float[384] distance_metric=cosine)"
    )
    for nid in ("old", "new"):
        conn.execute(
            "INSERT INTO embeddings VALUES (?, ?, 'all-MiniLM-L6-v2', '2023-01-01')",
            (nid, vec.tobytes()),
        )
        conn.execute("INSERT INTO vec_embeddings VALUES (?, ?)", (nid, vec.tobytes()))
    if failure is sqlite3.IntegrityError:
        conn.execute(
            "CREATE TRIGGER abort_delete BEFORE DELETE ON embeddings "
            "WHEN OLD.node_id='new' BEGIN SELECT RAISE(ABORT, 'synthetic delete failure'); END"
        )
    conn.commit()
    conn.close()
    fresh = np.full(384, 0.5, dtype=np.float32)

    class Worker:
        def encode(self, texts):
            assert MERGED in texts
            if failure is not None:
                raise failure
            return np.array([fresh for _ in texts])

    def run():
        return run_sleep_cycle(
            db_path=str(path),
            model_fn=lambda _: json.dumps({"note": MERGED}),
            embedding_model="all-MiniLM-L6-v2",
            expected_dimension=384,
            embedding_client=Worker(),
            auto_embed=False,
        )

    if failure is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            run()
    else:
        result = run()
        if failure is sqlite3.IntegrityError:
            assert result["dedup_llm_merges"] == 0
            assert result["error"] == "sleep_cycle_failed"
        else:
            assert result["dedup_llm_merges"] == 1
        if failure is RuntimeError:
            assert result["status"] == "partial"
            assert result["error"] == "orphan_write_failed"

    conn = sqlite3.connect(str(path))
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    assert _node(conn, "new")[0] == (NEW[1] if failure is sqlite3.IntegrityError else MERGED)
    ordinary = conn.execute("SELECT vector FROM embeddings WHERE node_id='new'").fetchone()
    vec_index = conn.execute("SELECT embedding FROM vec_embeddings WHERE node_id='new'").fetchone()
    assert ordinary == vec_index
    if failure is sqlite3.IntegrityError:
        assert ordinary == (vec.tobytes(),)
        assert _node(conn, "old") == (OLD[1], OLD[2], OLD[2], 0)
    else:
        assert ordinary == ((fresh.tobytes(),) if failure is None else None)
    conn.close()

    if failure is RuntimeError:
        class RestartedWorker:
            def encode(self, texts):
                assert MERGED in texts
                return np.array([fresh for _ in texts])

        restarted = run_sleep_cycle(
            db_path=str(path), embedding_model="all-MiniLM-L6-v2",
            expected_dimension=384, embedding_client=RestartedWorker(), auto_embed=False,
        )
        assert restarted["status"] == "completed"
        assert restarted["dedup_llm_merges"] == 0
        conn = sqlite3.connect(str(path))
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        assert _node(conn, "new")[0] == MERGED
        assert conn.execute("SELECT vector FROM embeddings WHERE node_id='new'").fetchone() == (fresh.tobytes(),)
        assert conn.execute("SELECT embedding FROM vec_embeddings WHERE node_id='new'").fetchone() == (fresh.tobytes(),)
        conn.close()


def test_cluster_with_a_dream_is_not_llm_merged(tmp_path):
    _, conn = _db(tmp_path)
    conn.execute("UPDATE thought_nodes SET node_type='dream' WHERE id='old'")
    calls = []

    assert _merge_cluster(
        conn, ["old", "new"], reembed=True,
        model_fn=lambda p: calls.append(p) or json.dumps({"note": MERGED}),
    ) == "new"

    assert calls == []
    assert _node(conn, "new")[0] == NEW[1]
    assert _node(conn, "old")[3] == 1


@pytest.mark.parametrize("refusal", [
    "I cannot confidently reconcile these notes.",
    '{"note": "I cannot confidently reconcile these notes."}',
    '{"note": "The two notes cannot be reliably merged into a single fact."}',
    '{"note": "User collects postcards as a hobby."}',
    json.dumps({"note": f"Completed: {MERGED}"}),
    '{"note": null}',
])
def test_refusal_keeps_existing_fact(tmp_path, refusal):
    _, conn = _db(tmp_path)
    stats = {}

    assert _merge_cluster(
        conn, ["old", "new"], model_fn=lambda _: refusal, reembed=True, stats=stats,
    ) == "new"

    assert _node(conn, "new") == (NEW[1], NEW[2], NEW[2], 0)
    assert _node(conn, "old") == (OLD[1], OLD[2], OLD[2], 1)
    assert stats == {"llm_merge_calls": 1}


@pytest.mark.parametrize(("orphan_limit", "background_dream"), [
    (0, False),
    (1, False),
    (None, True),
])
def test_dedup_keeps_indexed_fact_without_guaranteed_refresh(
    tmp_path, orphan_limit, background_dream,
):
    sqlite_vec = pytest.importorskip("sqlite_vec")
    path, conn = _db(tmp_path)
    vec = np.full(384, 384 ** -0.5, dtype=np.float32).tobytes()

    def load_vec(connection):
        connection.enable_load_extension(True)
        sqlite_vec.load(connection)
        connection.enable_load_extension(False)

    load_vec(conn)
    conn.execute(
        "CREATE VIRTUAL TABLE vec_embeddings USING vec0("
        "node_id TEXT PRIMARY KEY, embedding float[384] distance_metric=cosine)"
    )
    for nid in ("old", "new"):
        conn.execute(
            "INSERT INTO embeddings VALUES (?, ?, 'all-MiniLM-L6-v2', '2023-01-01')",
            (nid, vec),
        )
        conn.execute("INSERT INTO vec_embeddings VALUES (?, ?)", (nid, vec))
    conn.commit()
    conn.close()
    calls = []
    batches = []

    class Worker:
        def encode(self, texts):
            batches.append(texts)
            return np.ones((len(texts), 384), dtype=np.float32)

    result = run_sleep_cycle(
        db_path=str(path), model_fn=lambda p: calls.append(p) or json.dumps({"note": MERGED}),
        embedding_model="all-MiniLM-L6-v2", expected_dimension=384,
        embedding_client=Worker(), auto_embed=False,
        orphan_limit=orphan_limit, background_dream=background_dream,
    )

    conn = sqlite3.connect(str(path))
    load_vec(conn)
    assert _node(conn, "new") == (NEW[1], NEW[2], NEW[2], 0), result
    assert _node(conn, "old")[3] == 1
    assert conn.execute("SELECT vector FROM embeddings WHERE node_id='new'").fetchone() == (vec,)
    assert conn.execute("SELECT embedding FROM vec_embeddings WHERE node_id='new'").fetchone() == (vec,)
    conn.close()
    assert result["status"] == "completed"
    assert result["dedup_llm_merges"] == 0
    assert not calls
    if orphan_limit == 0:
        assert not batches


def test_second_dedup_failure_reports_first_commit(tmp_path):
    sqlite_vec = pytest.importorskip("sqlite_vec")
    path, conn = _db(tmp_path)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute(
        "CREATE VIRTUAL TABLE vec_embeddings USING vec0("
        "node_id TEXT PRIMARY KEY, embedding float[384] distance_metric=cosine)"
    )
    conn.execute("UPDATE thought_nodes SET content=? WHERE id='a'", ("User has 7 stamps.",))
    conn.execute("UPDATE thought_nodes SET content=? WHERE id='b'", ("User has 9 stamps.",))
    for axis, pair in enumerate((("old", "new"), ("a", "b"))):
        vec = np.eye(2, 384, dtype=np.float32)[axis].tobytes()
        for nid in pair:
            conn.execute(
                "INSERT INTO embeddings VALUES (?, ?, 'all-MiniLM-L6-v2', '2023-01-01')",
                (nid, vec),
            )
            conn.execute("INSERT INTO vec_embeddings VALUES (?, ?)", (nid, vec))
    conn.executescript("""
        CREATE TRIGGER abort_second_rewrite BEFORE UPDATE OF content ON thought_nodes
        WHEN EXISTS (SELECT 1 FROM thought_nodes WHERE content LIKE '%; previously:%')
        BEGIN SELECT RAISE(ABORT, 'synthetic second rewrite failure'); END
    """)
    conn.close()

    def model(prompt):
        earlier, latest = [line for line in prompt.splitlines() if line.startswith("User has ")]
        return json.dumps({"note": f"{latest}; previously: {earlier}"})

    class Worker:
        def encode(self, texts):
            raise AssertionError("later orphan repair should not run after the SQLite failure")

    result = run_sleep_cycle(
        db_path=str(path), model_fn=model, embedding_model="all-MiniLM-L6-v2",
        expected_dimension=384, embedding_client=Worker(), auto_embed=False,
    )
    assert result["status"] == "partial"
    assert result["error"] == "sleep_cycle_failed"
    assert result["dedup_llm_merges"] == 1
    assert result["dedup_components"] == 1
    assert result["dedup_nodes_merged"] == 1
    conn = sqlite3.connect(str(path))
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    [(rewritten,)] = conn.execute(
        "SELECT id FROM thought_nodes WHERE content LIKE '%; previously:%'"
    ).fetchall()
    for nid in ("old", "new", "a", "b"):
        ordinary = conn.execute("SELECT vector FROM embeddings WHERE node_id=?", (nid,)).fetchone()
        fast = conn.execute("SELECT embedding FROM vec_embeddings WHERE node_id=?", (nid,)).fetchone()
        assert ordinary == fast
        assert (ordinary is None) == (nid == rewritten)
    conn.close()


def test_cycle_without_worker_keeps_fact_and_embedding(tmp_path, monkeypatch):
    path, conn = _db(tmp_path)
    vec = np.full(384, 384 ** -0.5, dtype=np.float32).tobytes()
    for nid in ("old", "new"):
        conn.execute(
            "INSERT INTO embeddings VALUES (?, ?, 'all-MiniLM-L6-v2', '2023-01-01')",
            (nid, vec),
        )
    conn.commit()
    conn.close()
    calls = []
    from core.model_profiles import get_active_profile

    profile = get_active_profile("all-MiniLM-L6-v2")
    monkeypatch.setattr("core.sleep._get_active_profile", lambda _: profile)
    result = run_sleep_cycle(
        db_path=str(path), model_fn=lambda p: calls.append(p) or json.dumps({"note": MERGED}),
        auto_embed=False,
    )

    with sqlite3.connect(path) as conn:
        assert result["dedup_components"] == 1
        assert result["dedup_llm_merges"] == 0
        assert calls == []
        assert _node(conn, "new") == (NEW[1], NEW[2], NEW[2], 0)
        assert conn.execute("SELECT vector FROM embeddings WHERE node_id='new'").fetchone() == (vec,)


def test_unavailable_vec_index_prevents_text_rewrite(tmp_path):
    sqlite_vec = pytest.importorskip("sqlite_vec")
    _, conn = _db(tmp_path)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute(
        "CREATE VIRTUAL TABLE vec_embeddings USING vec0("
        "node_id TEXT PRIMARY KEY, embedding float[384] distance_metric=cosine)"
    )
    vec = np.full(384, 384 ** -0.5, dtype=np.float32).tobytes()
    conn.execute(
        "INSERT INTO embeddings VALUES ('new', ?, 'all-MiniLM-L6-v2', '2023-01-01')",
        (vec,),
    )
    conn.execute("INSERT INTO vec_embeddings VALUES ('new', ?)", (vec,))
    stats = {}

    with patch("core.sleep._vec_write_capability", return_value=False):
        assert _merge_cluster(
            conn, ["old", "new"], model_fn=lambda _: json.dumps({"note": MERGED}),
            reembed=True, stats=stats,
        ) == "new"

    assert _node(conn, "new") == (NEW[1], NEW[2], NEW[2], 0)
    assert stats.get("llm_merges", 0) == 0
    assert conn.execute("SELECT vector FROM embeddings WHERE node_id='new'").fetchone() == (vec,)
    assert conn.execute("SELECT embedding FROM vec_embeddings WHERE node_id='new'").fetchone() == (vec,)
