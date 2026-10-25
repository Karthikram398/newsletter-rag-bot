"""Offline tests for private uploads and chat persistence boundaries."""
import ast
from dataclasses import dataclass, field
from datetime import datetime
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
import uuid
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hf_privacy import require_private_dataset


def load_persistence(directory, enabled=False, source_path=None):
    """Execute the actual persistence methods, excluding model initialization."""
    tree = ast.parse((source_path or ROOT / "rag_engine.py").read_text())
    session = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ChatSession")
    engine = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RAGEngine")
    helper = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_session_path"]
    flags = [n for n in tree.body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "ENABLE_SESSION_HISTORY" for t in n.targets)]
    methods = [n for n in engine.body if isinstance(n, ast.FunctionDef)
               and n.name in {"list_sessions", "load_session", "save_session", "new_session"}]
    cls = ast.ClassDef(name="RAGEngine", bases=[], keywords=[], body=methods, decorator_list=[])
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, *flags, session, *helper, cls], type_ignores=[]))
    name = "_isolated_security_persistence"
    runtime = types.ModuleType(name)
    runtime.__dict__.update({"dataclass": dataclass, "field": field, "datetime": datetime,
                             "Path": Path, "uuid": uuid, "os": os, "json": json,
                             "SESSIONS_DIR": Path(directory)})
    with patch.dict(os.environ, {"RAG_ENABLE_SESSION_HISTORY": "true" if enabled else "false"}), patch.dict(sys.modules, {name: runtime}):
        exec(compile(module, str(ROOT / "rag_engine.py"), "exec"), runtime.__dict__)
    return runtime.RAGEngine(), runtime.ChatSession, runtime


class PersistenceBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.engine, self.Session, self.runtime = load_persistence(self.directory, enabled=True)

    def test_default_history_blocks_every_disk_entry_point(self):
        engine, Session, runtime = load_persistence(self.directory)
        self.assertFalse(runtime.ENABLE_SESSION_HISTORY)
        with patch("builtins.open", side_effect=AssertionError("Disk history must be disabled")):
            self.assertEqual(engine.list_sessions(), [])
            self.assertIsNone(engine.load_session(str(uuid.uuid4())))
            engine.save_session(Session())
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_enabled_history_preserves_valid_session_roundtrip(self):
        session = self.Session(title="Synthetic", messages=[{"role": "user", "content": "Fixture only"}])
        self.engine.save_session(session)
        loaded = self.engine.load_session(session.id)
        self.assertEqual(loaded.id, session.id)
        self.assertEqual(loaded.messages, session.messages)
        self.assertEqual(self.engine.list_sessions()[0]["id"], session.id)

    def test_traversal_absolute_encoded_and_alternative_ids_are_rejected(self):
        valid = "ab9d90ff-1111-4111-8111-111111111111"
        values = ["../../outside", str(self.directory / "absolute"), "..%2foutside",
                  valid.replace("-", ""), valid.upper(), "{" + valid + "}", "urn:uuid:" + valid, None, 0, []]
        for value in values:
            with self.subTest(value=value):
                self.assertIsNone(self.engine.load_session(value))
                with self.assertRaises((ValueError, TypeError, AttributeError)):
                    self.engine.save_session(self.Session(id=value))
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_loaded_identity_must_match_requested_filename(self):
        requested, other = str(uuid.uuid4()), str(uuid.uuid4())
        (self.directory / (requested + ".json")).write_text(json.dumps({"id": other, "messages": []}))
        self.assertIsNone(self.engine.load_session(requested))
        self.assertEqual(self.engine.list_sessions(), [])

    def test_malformed_json_or_message_shape_is_rejected(self):
        session_id = str(uuid.uuid4())
        path = self.directory / (session_id + ".json")
        for content in ["broken JSON", "[]", json.dumps({"id": session_id, "messages": "invalid"})]:
            with self.subTest(content=content):
                path.write_text(content)
                self.assertIsNone(self.engine.load_session(session_id))

    def test_symlink_cannot_escape_the_session_directory(self):
        session_id = str(uuid.uuid4())
        with tempfile.TemporaryDirectory() as outside:
            target = Path(outside) / "outside.json"
            target.write_text(json.dumps({"id": session_id, "messages": []}))
            (self.directory / (session_id + ".json")).symlink_to(target)
            self.assertIsNone(self.engine.load_session(session_id))
            self.assertEqual(self.engine.list_sessions(), [])
            with self.assertRaises(ValueError):
                self.engine.save_session(self.Session(id=session_id))

    def test_invalid_filename_is_not_listed(self):
        (self.directory / "unvalidated.json").write_text(json.dumps({"id": "unvalidated", "messages": []}))
        self.assertEqual(self.engine.list_sessions(), [])

    def test_ui_history_loading_and_sharing_are_guarded(self):
        tree = ast.parse((ROOT / "app.py").read_text())
        guarded = [n for n in ast.walk(tree) if isinstance(n, ast.If)
                   and "ENABLE_SESSION_HISTORY" in ast.unparse(n.test)]
        self.assertTrue(any("url_session_checked" in ast.unparse(n.test) for n in guarded))
        self.assertTrue(any("Share this chat" in ast.unparse(n.test) for n in guarded))


class PrivateUploadTests(unittest.TestCase):
    def setUp(self):
        self.stdout = contextlib.redirect_stdout(io.StringIO())
        self.stdout.__enter__()
        self.addCleanup(self.stdout.__exit__, None, None, None)

    def exporter(self, api):
        tree = ast.parse((ROOT / "export_to_hf.py").read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "upload_to_hf")
        namespace = {"HfApi": Mock(return_value=api), "HF_TOKEN": "synthetic-token",
                     "HF_DATASET_REPO": "fixture/private-dataset", "require_private_dataset": require_private_dataset}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(ROOT / "export_to_hf.py"), "exec"), namespace)
        return namespace["upload_to_hf"]

    def run_index_uploads(self, api):
        tree = ast.parse((ROOT / "build_and_upload_indices.py").read_text())
        loop = next(n for n in tree.body if isinstance(n, ast.For) and "api.upload_file" in ast.unparse(n))
        namespace = {"api": api, "DATASET_REPO": "fixture/private-dataset", "HF_TOKEN": "synthetic-token",
                     "faiss_path": Path("faiss.index"), "bm25_path": Path("bm25_cache.pkl"),
                     "meta_path": Path("metadata.pkl"), "require_private_dataset": require_private_dataset}
        exec(compile(ast.Module(body=[loop], type_ignores=[]), str(ROOT / "build_and_upload_indices.py"), "exec"), namespace)

    def test_new_dataset_is_created_private_and_uploaded(self):
        api = Mock()
        api.repo_info.return_value = types.SimpleNamespace(private=True)
        self.exporter(api)("synthetic.parquet")
        self.assertIs(api.create_repo.call_args.kwargs["private"], True)
        api.upload_file.assert_called_once()

    def test_public_or_unknown_dataset_blocks_both_upload_entry_points(self):
        for visibility in [False, None, "true", 1]:
            for entry in ["parquet", "indices"]:
                api = Mock()
                api.repo_info.return_value = types.SimpleNamespace(private=visibility)
                with self.subTest(visibility=visibility, entry=entry), self.assertRaises(ValueError):
                    self.exporter(api)("synthetic.parquet") if entry == "parquet" else self.run_index_uploads(api)
                api.upload_file.assert_not_called()

    def test_visibility_lookup_failure_blocks_upload(self):
        for entry in ["parquet", "indices"]:
            api = Mock()
            api.repo_info.side_effect = RuntimeError("Synthetic service failure")
            with self.subTest(entry=entry), self.assertRaises(RuntimeError):
                self.exporter(api)("synthetic.parquet") if entry == "parquet" else self.run_index_uploads(api)
            api.upload_file.assert_not_called()

    def test_private_index_uploads_remain_functional(self):
        api = Mock()
        api.repo_info.return_value = types.SimpleNamespace(private=True)
        self.run_index_uploads(api)
        self.assertEqual(api.upload_file.call_count, 3)
        self.assertEqual(api.repo_info.call_count, 3)

    def test_visibility_is_rechecked_before_each_index_upload(self):
        api = Mock()
        api.repo_info.side_effect = [types.SimpleNamespace(private=True), types.SimpleNamespace(private=False)]
        with self.assertRaises(ValueError):
            self.run_index_uploads(api)
        self.assertEqual(api.upload_file.call_count, 1)


if __name__ == "__main__":
    unittest.main()
