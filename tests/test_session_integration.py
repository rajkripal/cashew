#!/usr/bin/env python3
"""Tests for integration/session.py"""

import os
import sqlite3
from contextlib import closing

import pytest
from unittest.mock import patch, MagicMock

from core.db import ensure_schema
from core.retrieval import RetrievalResult
from integration.session import (
    generate_session_context,
    extract_from_conversation,
    run_think_cycle,
    run_tension_detection,
    integrate_with_openclaw,
)
from core.session import ExtractionResult, ThinkResult


class TestGenerateSessionContext:
    def test_missing_db(self, tmp_path):
        result = generate_session_context(str(tmp_path / "nonexistent.db"))
        assert result == ""

    def test_with_valid_db(self, temp_db_with_data):
        # May return empty if no embeddings/vec, but should not crash
        result = generate_session_context(temp_db_with_data)
        assert isinstance(result, str)

    def test_with_hints(self, temp_db_with_data):
        result = generate_session_context(temp_db_with_data, hints=["tech", "programming"])
        assert isinstance(result, str)

    def test_with_tags(self, temp_db_with_data):
        result = generate_session_context(temp_db_with_data, tags=["engineering"])
        assert isinstance(result, str)

    def test_with_exclude_tags(self, temp_db_with_data):
        result = generate_session_context(temp_db_with_data, exclude_tags=["vault:private"])
        assert isinstance(result, str)

    @pytest.mark.parametrize("legacy_no_touch", [None, "1"])
    def test_access_tracking_is_call_scoped(self, tmp_path, monkeypatch, legacy_no_touch):
        if legacy_no_touch is None:
            monkeypatch.delenv("CASHEW_NO_TOUCH", raising=False)
        else:
            monkeypatch.setenv("CASHEW_NO_TOUCH", legacy_no_touch)

        automated_db = str(tmp_path / "automated.db")
        interactive_db = str(tmp_path / "interactive.db")
        for path in (automated_db, interactive_db):
            ensure_schema(path)
            with closing(sqlite3.connect(path)) as conn, conn:
                conn.execute(
                    "INSERT INTO thought_nodes (id, content, node_type) VALUES (?, ?, ?)",
                    ("a", "Sample fact", "fact"),
                )

        result = RetrievalResult(
            node_id="a", content="Sample fact", node_type="fact",
            domain="unknown", score=1.0, path=["a"],
        )
        monkeypatch.setattr("core.session.retrieve_recursive_bfs", lambda *a, **kw: [result])

        automated = generate_session_context(automated_db, ["sample"], track_access=False)
        interactive = generate_session_context(
            interactive_db, ["sample"], track_access=None if legacy_no_touch is None else True,
        )
        for context in (automated, interactive):
            assert "=== RELEVANT CONTEXT ===\n1. [FACT] Sample fact" in context
        assert os.environ.get("CASHEW_NO_TOUCH") == legacy_no_touch
        with closing(sqlite3.connect(automated_db)) as conn:
            assert conn.execute("SELECT access_count, last_accessed FROM thought_nodes").fetchone() == (0, None)
        with closing(sqlite3.connect(interactive_db)) as conn:
            count, timestamp = conn.execute("SELECT access_count, last_accessed FROM thought_nodes").fetchone()
            assert count == 1
            assert timestamp is not None


class TestExtractFromConversation:
    def test_missing_db(self, tmp_path):
        result = extract_from_conversation(str(tmp_path / "nonexistent.db"), "some text")
        assert result["success"] is False
        assert "not found" in result["error"]

    def test_no_model_fn(self, temp_db_with_data):
        result = extract_from_conversation(temp_db_with_data, "Testing extraction", model_fn=None)
        assert isinstance(result, dict)
        assert "success" in result

    def test_with_model_fn(self, temp_db_with_data):
        mock_model = MagicMock(return_value='{"nodes": [], "edges": []}')
        result = extract_from_conversation(
            temp_db_with_data, "The sky is blue", model_fn=mock_model
        )
        assert isinstance(result, dict)
        assert "new_nodes" in result

    def test_with_session_id(self, temp_db_with_data):
        result = extract_from_conversation(
            temp_db_with_data, "Hello", session_id="test-session-123"
        )
        assert isinstance(result, dict)


class TestRunThinkCycle:
    def test_missing_db(self, tmp_path):
        result = run_think_cycle(str(tmp_path / "nonexistent.db"))
        assert result["success"] is False

    def test_no_model_fn(self, temp_db_with_data):
        result = run_think_cycle(temp_db_with_data)
        assert result["success"] is False
        assert "no model function" in result["error"].lower() or "No model" in result["error"]

    def test_with_focus_domain(self, temp_db_with_data):
        result = run_think_cycle(temp_db_with_data, focus_domain="tech")
        assert result["success"] is False  # no model_fn


class TestRunTensionDetection:
    def test_missing_db(self, tmp_path):
        result = run_tension_detection(str(tmp_path / "nonexistent.db"))
        assert result["success"] is False

    def test_no_model_fn(self, temp_db_with_data):
        result = run_tension_detection(temp_db_with_data)
        assert result["success"] is False


class TestIntegrateWithOpenclaw:
    def test_context_operation(self, temp_db_with_data):
        result = integrate_with_openclaw(temp_db_with_data, "context")
        assert result["success"] is True
        assert result["operation"] == "context"

    def test_context_with_hints(self, temp_db_with_data):
        result = integrate_with_openclaw(temp_db_with_data, "context", hints=["tech"])
        assert result["success"] is True

    def test_extract_operation(self, temp_db_with_data):
        result = integrate_with_openclaw(
            temp_db_with_data, "extract", conversation_text="Testing"
        )
        assert result["operation"] == "extract"

    def test_think_operation(self, temp_db_with_data):
        result = integrate_with_openclaw(temp_db_with_data, "think")
        assert result["operation"] == "think"

    def test_unknown_operation(self, temp_db_with_data):
        result = integrate_with_openclaw(temp_db_with_data, "foobar")
        assert result["success"] is False
        assert "Unknown" in result["error"]
