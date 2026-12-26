"""Current-value recall only reorders explicitly verified source evidence."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from contextvars import Context
from pathlib import Path
import sqlite3
from threading import Event

import numpy as np
import pytest

from core import daemon, embedding_service, embeddings, metrics, retrieval


QUERY = "What is the current postcard count?"
OLD = "2024-02-10T00:00:00+00:00"
NEW = "2024-11-30T00:00:00+00:00"
PERSONAL_COUNT = "postcard count"
REAL_EMBED_TEXT = embeddings.embed_text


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
    assert [r.current_recall_verified for r in ranked] == [True, False]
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
            fact_group="stamp count" if problem == "unrelated" else PERSONAL_COUNT,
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
        ("Postcard count", "User's shop sells 100 postcards"),
        ("postcard count ", "User's shop sells 100 postcards"),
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
    query = f"What is the current {group}?" if group else QUERY
    assert lookup(db, rows, query, top_k=1)[0].node_id == winner


@pytest.mark.parametrize("vec", [True, False])
@pytest.mark.parametrize(
    "query,group,winner",
    [
        ("WHAT IS THE CURRENT postcard count?", "postcard count", "new"),
        ("What is my latest Postcard count?", "Postcard count", "new"),
        ("What is the current Postcard count?", "postcard count", "old"),
        ("What is the current postcard count?", "postcard", "old"),
        ("What is the current postcard count?", "postcards count", "old"),
    ],
)
def test_only_question_framing_is_case_insensitive(graph, vec, query, group, winner):
    db, add, enable_vec, paths = graph
    rows = {"old": add("old", 17, OLD, fact_group=group), "new": add("new", 25, NEW, .995, fact_group=group)}
    if vec:
        enable_vec()
    assert lookup(db, rows, query, top_k=1)[0].node_id == winner
    assert paths == [vec]


@pytest.mark.parametrize("vec", [True, False])
def test_requested_topic_does_not_follow_an_ordinary_leader_from_another_measurement(graph, vec):
    db, add, enable_vec, paths = graph
    rows = {
        "postage-old": add("postage-old", 30, OLD, fact_group="postcard postage", claim="The postage for postcards was $30"),
        "postage-new": add("postage-new", 40, NEW, .998, fact_group="postcard postage", claim="The postage for postcards is $40"),
        "count-old": add("count-old", 17, OLD, .999, fact_group="postcard count"),
        "count-new": add("count-new", 25, NEW, .995, fact_group="postcard count"),
    }
    if vec:
        enable_vec()
    assert retrieval.retrieve_recursive_bfs(db, QUERY, top_k=1)[0].node_id == "postage-old"
    assert lookup(db, rows, top_k=1)[0].node_id == "postage-old"
    assert paths == [vec, vec]


@pytest.mark.parametrize("vec", [True, False])
@pytest.mark.parametrize("topic", [
    "postcard count from February", "February postcard count", "postcard count since Monday",
    "postcard count through April", "postcard count versus inventory", "postcard count as of the audit",
    "postcard count this month",
])
def test_time_qualifier_stays_ordinary_even_when_it_matches_the_literal_group(graph, vec, topic):
    db, add, enable_vec, paths = graph
    query = f"What is the latest {topic}?"
    rows = {
        "old": add("old", 17, OLD, fact_group=topic, claim="The postcard count from February was 17"),
        "new": add("new", 25, NEW, .995, fact_group=topic, claim="The postcard count rose from February's 17 to 25 in November"),
    }
    if vec:
        enable_vec()
    assert retrieval.retrieve_recursive_bfs(db, query, top_k=1)[0].node_id == "old"
    assert lookup(db, rows, query, top_k=1)[0].node_id == "old"
    assert paths == [vec, vec]


@pytest.mark.parametrize("vec", [True, False])
@pytest.mark.parametrize("offset", ["+00:60", "-03:60", "+24:00", "-00:00"])
def test_invalid_offset_cannot_be_normalized_into_authoritative_time(graph, vec, offset):
    db, add, enable_vec, paths = graph
    rows = {"old": add("old", 17, OLD), "new": add("new", 25, f"2024-11-30T00:00:00{offset}", .995)}
    if vec:
        enable_vec()
    assert lookup(db, rows, top_k=1)[0].node_id == "old"
    assert paths == [vec]


@pytest.mark.parametrize("vec", [True, False])
@pytest.mark.parametrize("swapped", [True, False])
@pytest.mark.parametrize("second_score", [.995, .975])
def test_conflicting_latest_attestations_do_not_promote_an_arbitrary_value(graph, vec, swapped, second_score):
    db, add, enable_vec, paths = graph
    first, second = ("a", "b") if swapped else ("b", "a")
    rows = {
        "old": add("old", 17, OLD),
        first: add(first, 25, NEW, .995),
        second: add(second, 32, "2024-11-29T19:00:00-05:00", second_score, source="other verified ledger"),
    }
    if vec:
        enable_vec()
    result = lookup(db, rows, top_k=1)[0]
    assert (result.node_id, result.current_recall_verified) == ("old", False)
    assert paths == [vec]


@pytest.mark.parametrize("vec", [True, False])
def test_same_instant_agreement_does_not_suppress_current_evidence(graph, vec):
    db, add, enable_vec, paths = graph
    rows = {
        "old": add("old", 17, OLD),
        "new": add("new", 25, NEW, .995),
        "copy": add("copy", 25, "2024-11-29T19:00:00-05:00", .994, source="other verified ledger"),
    }
    if vec:
        enable_vec()
    assert lookup(db, rows, top_k=1)[0].node_id == "new"
    assert paths == [vec]


@pytest.mark.parametrize("vec", [True, False])
def test_verified_marker_when_current_already_leads_cold_ranking(graph, vec, monkeypatch):
    db, add, enable_vec, _ = graph
    rows = {"old": add("old", 17, OLD, .995), "new": add("new", 25, NEW)}
    if vec:
        enable_vec()

    def query_vector(text):
        return [1, 0, 0, 0] if text == QUERY else [.995, np.sqrt(1 - .995**2), 0, 0]

    monkeypatch.setattr(embeddings, "embed_text", query_vector)
    monkeypatch.setattr(retrieval, "embed_text", query_vector)
    stale_warm = retrieval.retrieve_recursive_bfs(db, "What was the postcard count?", top_k=1)[0]
    ordinary = retrieval.retrieve_recursive_bfs(db, QUERY, top_k=1)[0]
    verified = lookup(db, rows, top_k=1, probe_only=True)[0]
    assert (stale_warm.node_id, stale_warm.current_recall_verified) == ("old", False)
    assert (ordinary.node_id, ordinary.current_recall_verified) == ("new", False)
    assert (verified.node_id, verified.current_recall_verified) == ("new", True)
    assert verified.to_dict() == ordinary.to_dict()

    for partial in ({"new": rows["new"]}, {**rows, "old": ("stale text", *rows["old"][1:])}):
        result = lookup(db, partial, top_k=1, probe_only=True)[0]
        assert (result.node_id, result.current_recall_verified) == ("new", False)


def _use_real_embedding_service(monkeypatch):
    monkeypatch.setattr(embeddings, "embed_text", REAL_EMBED_TEXT)
    monkeypatch.setattr(retrieval, "embed_text", REAL_EMBED_TEXT)
    monkeypatch.setenv("CASHEW_METRICS", "1")
    for module in (embeddings, retrieval):
        monkeypatch.setattr(module, "record_metric", metrics.record_metric)
        monkeypatch.setattr(module, "is_metrics_enabled", metrics.is_metrics_enabled)


class _FixtureBackend:
    dim = 4

    def encode(self, texts):
        return np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (len(texts), 1))


@pytest.mark.parametrize("vec", [True, False])
def test_probe_skips_metrics_lazy_ddl_and_cold_persistent_cache(graph, vec, tmp_path, monkeypatch):
    db, add, enable_vec, _ = graph
    rows = {"old": add("old", 17, OLD), "new": add("new", 25, NEW, .995)}
    if vec:
        enable_vec()
    with sqlite3.connect(db) as conn:
        conn.execute("ALTER TABLE thought_nodes DROP COLUMN last_updated")
    graph_bytes = Path(db).read_bytes()

    _use_real_embedding_service(monkeypatch)
    cache = tmp_path / "unused-cache.db"
    monkeypatch.setenv("CASHEW_EMBD_CACHE", str(cache))
    monkeypatch.setattr(embedding_service, "_default_service", None)
    monkeypatch.setattr(embedding_service, "DaemonBackend", lambda **_kwargs: _FixtureBackend())
    monkeypatch.setattr(embedding_service, "LocalBackend", lambda _model: _FixtureBackend())
    result = lookup(db, rows, top_k=1, probe_only=True)[0]
    assert (result.node_id, result.current_recall_verified) == ("new", True)
    assert not cache.exists()
    assert Path(db).read_bytes() == graph_bytes
    assert embedding_service._default_service is None

    assert retrieval.retrieve_recursive_bfs(db, QUERY, top_k=1)[0].node_id == "old"
    with sqlite3.connect(db) as conn:
        recorded = conn.execute("SELECT metric_type,metadata FROM metrics ORDER BY id").fetchall()
        assert [row[0] for row in recorded] == ["search", "retrieval"]
        assert f'"used_sqlite_vec": {str(vec).lower()}' in recorded[0][1]
        assert "last_updated" in [row[1] for row in conn.execute("PRAGMA table_info(thought_nodes)")]
    with sqlite3.connect(cache) as conn:
        assert conn.execute("SELECT COUNT(*) FROM embedding_cache").fetchone() == (1,)


def test_probe_context_reaches_active_wrapper_and_does_not_affect_another_thread(graph, tmp_path, monkeypatch):
    db, add, _, _ = graph
    rows = {"old": add("old", 17, OLD), "new": add("new", 25, NEW, .995)}
    _use_real_embedding_service(monkeypatch)
    started, finish = Event(), Event()
    seen = []

    class BlockingBackend(_FixtureBackend):
        def encode(self, texts):
            if texts == [QUERY]:
                started.set()
                assert finish.wait(5)
            return super().encode(texts)

    cache = embedding_service.EmbeddingCache(str(tmp_path / "cache.db"))
    service = embedding_service.EmbeddingService(cache=cache, daemon=BlockingBackend(), local=_FixtureBackend())

    class WrappedService:
        def embed(self, text):
            seen.append((text, embedding_service.embedding_probe_active()))
            return service.embed(text)

    monkeypatch.setattr(embedding_service, "_default_service", WrappedService())
    ordinary_query = "What was the postcard count?"
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(lookup, db, rows, top_k=1, probe_only=True)
        try:
            assert started.wait(5)
            assert retrieval.retrieve_recursive_bfs(db, ordinary_query, top_k=1)[0].node_id == "old"
            assert cache.get(service.model, ordinary_query) is not None
        finally:
            finish.set()
        assert pending.result(timeout=5)[0].current_recall_verified
    assert cache.get(service.model, QUERY) is None
    assert seen.count((QUERY, True)) == 2
    assert (ordinary_query, False) in seen
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT metric_type FROM metrics ORDER BY id").fetchall() == [("search",), ("retrieval",)]


def test_probe_context_resets_on_exception(graph, tmp_path, monkeypatch):
    db, add, _, _ = graph
    rows = {"old": add("old", 17, OLD), "new": add("new", 25, NEW, .995)}
    _use_real_embedding_service(monkeypatch)

    class FailingProbeBackend(_FixtureBackend):
        def encode(self, texts):
            if embedding_service.embedding_probe_active():
                raise RuntimeError("synthetic worker failure")
            return super().encode(texts)

    cache = embedding_service.EmbeddingCache(str(tmp_path / "cache.db"))
    raw = embedding_service.EmbeddingService(cache=cache, daemon=FailingProbeBackend(), local=_FixtureBackend())
    monkeypatch.setattr(embedding_service, "_default_service", raw)
    with pytest.raises(RuntimeError, match="synthetic worker failure"):
        lookup(db, rows, top_k=1, probe_only=True)
    assert not embedding_service.embedding_probe_active()
    assert cache.size() == 0
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT name FROM sqlite_master WHERE name='metrics'").fetchall() == []
    assert retrieval.retrieve_recursive_bfs(db, QUERY, top_k=1)[0].node_id == "old"
    assert cache.size() == 1


def test_probe_abstains_without_loading_a_cold_local_model(graph, tmp_path, monkeypatch):
    db, add, _, _ = graph
    rows = {"old": add("old", 17, OLD), "new": add("new", 25, NEW, .995)}
    _use_real_embedding_service(monkeypatch)

    class UnavailableDaemon(_FixtureBackend):
        def encode(self, texts):
            return np.empty((0, 4), dtype=np.float32)

    untouched = Path(db).read_bytes()
    cache_path = tmp_path / "should-not-exist.db"
    monkeypatch.setenv("CASHEW_EMBD_CACHE", str(cache_path))
    monkeypatch.setattr(embedding_service, "_default_service", None)
    monkeypatch.setattr(embedding_service, "DaemonBackend", lambda **_kwargs: UnavailableDaemon())
    local = embedding_service.LocalBackend("thenlper/gte-large")
    monkeypatch.setattr(embedding_service, "LocalBackend", lambda _model: local)
    assert lookup(db, rows, top_k=1, probe_only=True) == []
    assert local._model is None
    assert not cache_path.exists()
    assert Path(db).read_bytes() == untouched


@pytest.mark.parametrize("use_xdg", [False, True])
def test_probe_with_no_daemon_does_not_create_default_socket_parent(graph, tmp_path, monkeypatch, use_xdg):
    db, add, _, _ = graph
    rows = {"old": add("old", 17, OLD), "new": add("new", 25, NEW, .995)}
    _use_real_embedding_service(monkeypatch)
    home, runtime = tmp_path / "home", tmp_path / "runtime"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("CASHEW_SOCKET", raising=False)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    if use_xdg:
        monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime))
    monkeypatch.setenv("CASHEW_EMBD_CACHE", str(tmp_path / "cache.db"))
    monkeypatch.setattr(embedding_service, "_default_service", None)
    assert lookup(db, rows, top_k=1, probe_only=True) == []
    socket_home = runtime if use_xdg else home / ".cashew"
    assert not socket_home.exists()
    assert daemon.default_socket_path() == str(socket_home / "daemon.sock")
    assert socket_home.is_dir()


def test_probe_daemon_req_does_not_warm_a_remote_cold_model(monkeypatch):
    import sentence_transformers

    loads = []

    class Model(_FixtureBackend):
        def __init__(self, name):
            loads.append(name)

        def get_embedding_dimension(self):
            return self.dim

        def encode(self, texts, **kwargs):
            return super().encode(texts)

    service = embedding_service.DaemonBackend(socket_path="synthetic", dim=4)
    backend = embedding_service.LocalBackend("thenlper/gte-large")
    backend._dim = 4
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", Model)
    monkeypatch.setattr(daemon, "_backend", backend)
    # Unix socket servers execute with their own context, not the caller's.
    monkeypatch.setattr(daemon, "client_request", lambda req, **_kwargs: Context().run(daemon._handle, req))
    with embedding_service.transient_query_embeddings():
        assert service.encode([QUERY]).shape == (0, 4)
    assert loads == []
    assert service.encode([QUERY]).shape == (1, 4)
    assert loads == ["thenlper/gte-large"]
    with embedding_service.transient_query_embeddings():
        assert service.encode([QUERY]).shape == (1, 4)
    assert loads == ["thenlper/gte-large"]


def test_legacy_daemon_probe_never_falls_back_to_warming_remote(monkeypatch):
    calls = []

    def legacy_request(req, **kwargs):
        calls.append(req["op"])
        assert req["op"] != "embed_batch"
        return {"ok": False, "error": "unknown op"}

    monkeypatch.setattr(daemon, "client_request", legacy_request)
    with embedding_service.transient_query_embeddings():
        assert embedding_service.DaemonBackend(socket_path="synthetic", dim=4).encode([QUERY]).shape == (0, 4)
    assert calls == ["probe_embed_batch"]


@pytest.mark.parametrize("vec", [True, False])
def test_probe_reads_committed_wal_without_logical_writes(graph, vec, monkeypatch):
    db, add, enable_vec, _ = graph
    rows = {"old": add("old", 17, OLD), "new": add("new", 23, NEW, .995)}
    if vec:
        enable_vec()
    monkeypatch.setenv("CASHEW_METRICS", "1")
    for module in (embeddings, retrieval):
        monkeypatch.setattr(module, "record_metric", metrics.record_metric)
        monkeypatch.setattr(module, "is_metrics_enabled", metrics.is_metrics_enabled)
    with closing(sqlite3.connect(db)) as writer:
        if vec:
            embeddings._load_vec(writer)
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        main_before = Path(db).read_bytes()
        updated = rows["new"][0].replace("23", "25")
        writer.execute("UPDATE thought_nodes SET content=? WHERE id='new'", (updated,))
        writer.commit()
        rows["new"] = (updated, *rows["new"][1:])
        assert Path(db).read_bytes() == main_before
        logical_before = list(writer.iterdump())
        result = lookup(db, rows, top_k=1, probe_only=True)[0]
        assert (result.content, result.current_recall_verified) == (updated, True)
        assert list(writer.iterdump()) == logical_before
        # Do not compare or remove -wal/-shm: live readers may use them.
        assert writer.execute("SELECT name FROM sqlite_master WHERE name='metrics'").fetchall() == []
