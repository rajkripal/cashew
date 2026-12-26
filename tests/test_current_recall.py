"""Current-value recall only reorders explicitly verified source evidence."""
import sqlite3

import numpy as np
import pytest

from core import embeddings, retrieval


QUERY = "What is the current postcard count?"
OLD = "2024-02-10T00:00:00+00:00"
NEW = "2024-11-30T00:00:00+00:00"
PERSONAL_COUNT = "personal-postcard-count"


@pytest.fixture
def graph(tmp_path, monkeypatch):
    db = str(tmp_path / "recall.db")
    query = np.array([1, 0, 0, 0], dtype=np.float32)
    monkeypatch.setattr(embeddings, "embed_text", lambda _text: query)
    monkeypatch.setattr(retrieval, "embed_text", lambda _text: query)
    monkeypatch.setattr(retrieval, "is_metrics_enabled", lambda: False)
    monkeypatch.setattr(embeddings, "is_metrics_enabled", lambda: True)
    monkeypatch.setattr(embeddings, "_current_embedding_dim", lambda: 4)
    monkeypatch.setattr(embeddings, "_vec_available", False)
    paths = []
    monkeypatch.setattr(embeddings, "record_metric", lambda *_a, **kwargs: paths.append(kwargs["used_sqlite_vec"]))
    with sqlite3.connect(db) as conn:
        conn.executescript("""
            CREATE TABLE thought_nodes(
                id TEXT PRIMARY KEY, content TEXT, node_type TEXT, metadata TEXT, domain TEXT,
                tags TEXT, decayed INTEGER, referent_time TEXT, source_file TEXT, access_count INTEGER,
                timestamp TEXT, last_updated TEXT, mood_state TEXT
            );
            CREATE TABLE embeddings(node_id TEXT PRIMARY KEY, vector BLOB, model TEXT, updated_at TEXT);
            CREATE TABLE derivation_edges(parent_id TEXT, child_id TEXT, weight REAL, reasoning TEXT);
        """)

    def add(nid, count, date, similarity=1.0, *, subject="postcards", access=1, domain="collecting",
            tags="public", decayed=0, source="verified ledger", node_type="fact",
            fact_group=PERSONAL_COUNT, claim=None):
        text = claim or f"User has added {count} new {subject} to their collection"
        vector = np.array([similarity, np.sqrt(1 - similarity**2), 0, 0], dtype=np.float32)
        with sqlite3.connect(db) as conn:
            conn.execute(
                "INSERT INTO thought_nodes "
                "(id,content,node_type,metadata,domain,tags,decayed,referent_time,source_file,access_count,timestamp) "
                "VALUES (?,?,?,'{}',?,?,?,?,?,?,?)",
                (nid, text, node_type, domain, tags, decayed, date, source, access, "2024-12-01"),
            )
            conn.execute("INSERT INTO embeddings VALUES (?,?,'fixture','2024-12-01')", (nid, vector.tobytes()))
        return text, date, source, fact_group

    def enable_vec():
        pytest.importorskip("sqlite_vec")
        monkeypatch.setattr(embeddings, "_vec_available", True)
        with sqlite3.connect(db) as conn:
            embeddings._load_vec(conn)
            conn.execute("CREATE VIRTUAL TABLE vec_embeddings USING vec0(node_id TEXT PRIMARY KEY, embedding float[4] distance_metric=cosine)")
            conn.execute("INSERT INTO vec_embeddings SELECT node_id,vector FROM embeddings")

    return db, add, enable_vec, paths


def lookup(db, rows, query=QUERY, **kwargs):
    verified = {nid: retrieval.CurrentRecallEvidence(*value[:3], fact_group=value[3]) for nid, value in rows.items()}
    return retrieval.retrieve_recursive_bfs(db, query, trusted_evidence=verified, **kwargs)


@pytest.mark.parametrize("vec", [True, False])
@pytest.mark.parametrize("swapped", [True, False])
@pytest.mark.parametrize("new_similarity", [1.0, .995])
def test_current_keeps_newer_evidence_and_old_history(graph, vec, swapped, new_similarity):
    db, add, enable_vec, paths = graph
    old, new = ("a", "b") if not swapped else ("b", "a")
    rows = {old: add(old, 17, OLD, access=40), new: add(new, 25, NEW, new_similarity)}
    if vec:
        enable_vec()
    with sqlite3.connect(db) as conn:
        if vec:
            embeddings._load_vec(conn)
        before = list(conn.iterdump())
    ranked = lookup(db, rows, top_k=2)
    assert [r.node_id for r in ranked] == [new, old]
    assert [r.score for r in ranked] == pytest.approx([new_similarity, 1.0])
    assert paths == [vec]
    with sqlite3.connect(db) as conn:
        if vec:
            embeddings._load_vec(conn)
        assert list(conn.iterdump()) == before


@pytest.mark.parametrize("vec", [True, False])
def test_verified_candidate_beyond_seed_and_output_cutoffs(graph, vec):
    db, add, enable_vec, paths = graph
    rows = {f"old-{i}": add(f"old-{i}", 17, OLD) for i in range(12)}
    rows["new"] = add("new", 25, NEW, .995)
    if vec:
        enable_vec()
    assert retrieval.retrieve_recursive_bfs(db, QUERY, top_k=1)[0].node_id.startswith("old-")
    assert lookup(db, rows, top_k=1)[0].node_id == "new"
    for i in range(19):
        rows[f"over-{i}"] = rows["old-0"]
    assert lookup(db, rows, top_k=1)[0].node_id == "new"
    rows["overflow"] = rows["old-0"]
    assert lookup(db, rows, top_k=1)[0].node_id.startswith("old-")
    assert paths == [vec] * 4


@pytest.mark.parametrize(
    "query",
    [
        "How many postcards did I have?",
        "What is the current postcard count as of February?",
        "What is the current postcard count and previous value?",
        "What is the current postcard count in November?",
        "What is the current postcard count versus past years?",
        "Tell me about my postcard collection",
    ],
)
def test_historical_and_general_queries_keep_cosine(graph, query):
    db, add, _, _ = graph
    rows = {"old": add("old", 17, OLD), "new": add("new", 25, NEW, .995)}
    assert lookup(db, rows, query, top_k=1)[0].node_id == "old"


@pytest.mark.parametrize(
    "problem",
    [
        "mismatched-date", "changed-text", "changed-source", "missing-date",
        "naive-date", "future-date", "invalid-date", "unverified", "leader-unverified",
        "lower-relevance", "unrelated", "different-domain", "excluded-tag", "decayed",
        "dream", "auto-promoted-dream", "day-without-timezone", "same-utc-day",
    ],
)
def test_unsafe_or_irrelevant_changes_keep_old(graph, problem):
    db, add, _, _ = graph
    date = {
        "missing-date": None, "naive-date": "2024-11-30T00:00:00",
        "future-date": "9999-01-01T00:00:00+00:00", "invalid-date": "2024-02-30T00:00:00Z",
        "day-without-timezone": "2024-11-30", "same-utc-day": "2024-02-11T01:00:00+02:00",
    }.get(problem, NEW)
    rows = {
        "old": add("old", 17, OLD),
        "new": add(
            "new", 25, date, .98 if problem == "lower-relevance" else .995,
            subject="stamps" if problem == "unrelated" else "postcards",
            domain="unrelated" if problem == "different-domain" else "collecting",
            tags="private" if problem == "excluded-tag" else "public",
            decayed=problem == "decayed",
            node_type={"dream": "dream", "auto-promoted-dream": "core_memory"}.get(problem, "fact"),
            source="sleep_protocol" if problem == "auto-promoted-dream" else "verified ledger",
        ),
    }
    mutations = {
        "mismatched-date": ("referent_time", "2024-12-10T00:00:00+00:00"),
        "changed-text": ("content", "User has added 250 postcards"),
        "changed-source": ("source_file", "other ledger"),
    }
    if problem in mutations:
        field, value = mutations[problem]
        with sqlite3.connect(db) as conn:
            conn.execute(f"UPDATE thought_nodes SET {field}=? WHERE id='new'", (value,))
    if problem == "unverified":
        del rows["new"]
    if problem == "leader-unverified":
        del rows["old"]
    assert lookup(db, rows, top_k=1, domain="collecting", exclude_tags=["private"])[0].node_id == "old"
    assert retrieval.retrieve_recursive_bfs(db, QUERY, top_k=1)[0].node_id == "old"


def test_topic_relevance_band_is_anchored_and_tag_filter_is_respected(graph):
    db, add, _, _ = graph
    rows = {
        "old": add("old", 17, OLD),
        "new": add("new", 25, NEW, .995),
        "below-band": add("below-band", 32, "2024-12-10T00:00:00Z", .987),
        "other-tag": add("other-tag", 48, "2024-12-12T00:00:00Z", .997, tags="archive"),
    }
    assert lookup(db, rows, top_k=1, tags=["public"])[0].node_id == "new"


def test_legacy_database_without_source_cannot_verify_current_evidence(graph):
    db, add, _, _ = graph
    rows = {"old": add("old", 17, OLD, source=None), "new": add("new", 25, NEW, .995, source=None)}
    with sqlite3.connect(db) as conn:
        conn.execute("ALTER TABLE thought_nodes DROP COLUMN source_file")
    assert lookup(db, rows, top_k=1)[0].node_id == "old"


@pytest.mark.parametrize("vec", [True, False])
@pytest.mark.parametrize(
    "unrelated_group,claim",
    [
        ("shop-postcard-inventory", "A shop is selling 100 postcards"),
        ("postcard-mailing-plan", "User plans to send 100 postcards next year"),
        ("Personal-Postcard-Count", "User's shop sells 100 postcards"),
        ("personal-postcard-count ", "User's shop sells 100 postcards"),
        (None, "User's shop sells 100 postcards"),
        (" ", "User's shop sells 100 postcards"),
    ],
)
def test_newer_neighbor_must_share_the_verified_winners_exact_group(graph, vec, unrelated_group, claim):
    db, add, enable_vec, paths = graph
    rows = {
        "old": add("old", 17, OLD, access=40),
        "new": add("new", 25, NEW, .995),
        "other": add("other", 100, "2024-12-22T00:00:00Z", .998, fact_group=unrelated_group, claim=claim),
    }
    if vec:
        enable_vec()
    assert lookup(db, rows, top_k=1)[0].node_id == "new"
    assert paths == [vec]


@pytest.mark.parametrize("vec", [True, False])
def test_invalid_sqlite_vector_type_for_nonseed_leaves_ordinary_recall_intact(graph, vec):
    db, add, enable_vec, paths = graph
    rows = {"old": add("old", 17, OLD), "new": add("new", 25, NEW, .995)}
    if vec:
        enable_vec()
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE embeddings SET vector = ? WHERE node_id='new'", ("0" * 16,))
    assert retrieval.retrieve_recursive_bfs(db, QUERY, top_k=1, n_seeds=1)[0].node_id == "old"
    assert lookup(db, rows, top_k=1, n_seeds=1)[0].node_id == "old"
    assert paths == [vec, vec]


@pytest.mark.parametrize("group,winner", [("é" * 64, "new"), ("é" * 65, "old"), ("", "old"), (None, "old")])
def test_fact_group_validation_is_bounded_by_utf8_bytes(graph, group, winner):
    db, add, _, _ = graph
    rows = {
        "old": add("old", 17, OLD, fact_group=group),
        "new": add("new", 25, NEW, .995, fact_group=group),
    }
    assert lookup(db, rows, top_k=1)[0].node_id == winner
