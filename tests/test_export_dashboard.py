"""
Privacy filtering in scripts/export_dashboard.py, whose output gets published.
"""

from __future__ import annotations

import json

import pytest

from core import db as cdb
from core.session import _ensure_schema
from scripts.export_dashboard import export


@pytest.fixture
def seeded_db(tmp_path) -> str:
    path = str(tmp_path / "graph.db")
    _ensure_schema(path)
    conn = cdb.connect(path)
    conn.executemany(
        f"INSERT INTO {cdb.NODES_TABLE} (id, content, node_type, timestamp, tags, decayed) "
        "VALUES (?, ?, 'fact', '2024-01-01T00:00:00', ?, ?)",
        [
            ("pub1", "public one", None, 0),
            ("pub2", "public two", "blue", None),
            ("priv", "secret content", "red,vault:private", 0),
            ("priv_null", "secret undecayed", "vault:private", None),
            ("gone", "decayed content", None, 1),
        ],
    )
    conn.executemany(
        f"INSERT INTO {cdb.EDGES_TABLE} (parent_id, child_id, weight, reasoning) "
        "VALUES (?, ?, 1.0, ?)",
        [
            ("pub1", "pub2", "public link"),
            ("priv", "pub1", "secret reasoning from parent"),
            ("pub2", "priv", "secret reasoning from child"),
        ],
    )
    conn.commit()
    conn.close()
    return path


def test_export_excludes_private_nodes_and_edges_by_default(seeded_db, tmp_path):
    out = tmp_path / "graph.json"
    export(seeded_db, str(out))

    data = json.loads(out.read_text())
    assert {n["id"] for n in data["nodes"]} == {"pub1", "pub2"}
    assert [(e["source"], e["target"]) for e in data["edges"]] == [("pub1", "pub2")]
    assert data["statistics"] == {"total_nodes": 2, "total_edges": 1}
    assert "secret" not in out.read_text()


def test_export_can_include_private_nodes(seeded_db, tmp_path):
    data = export(seeded_db, str(tmp_path / "graph.json"), exclude_tags=())

    assert {n["id"] for n in data["nodes"]} == {"pub1", "pub2", "priv", "priv_null"}
    assert len(data["edges"]) == 3
