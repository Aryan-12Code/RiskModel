"""
Pytest configuration and shared isolation/protection fixtures.
"""
import hashlib
import logging
import os
import pytest

# Prevent automatic .env loading before application/config modules are imported.
os.environ.setdefault("RISKMODEL_SKIP_DOTENV", "1")

PROTECTED_ARTIFACT_DIRS = ("models", "reports", "static/shap")


def _sha256_file(path):
    """Compute the SHA-256 hex digest of a file without modifying it."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_artifacts(root_dir, rel_dirs=PROTECTED_ARTIFACT_DIRS):
    """
    Recursively snapshot all files under the protected artifact directories.

    Returns a dict mapping normalized relative path -> {size, mtime_ns, sha256}.
    Strictly read-only.
    """
    root_abs = os.path.abspath(root_dir)
    records = {}
    for rel_dir in rel_dirs:
        target_dir = os.path.join(root_abs, rel_dir)
        if not os.path.isdir(target_dir):
            continue
        for dirpath, _dirnames, filenames in os.walk(target_dir):
            for filename in filenames:
                full_path = os.path.join(dirpath, filename)
                if not os.path.isfile(full_path):
                    continue
                stat = os.stat(full_path)
                rel_path = os.path.relpath(full_path, root_abs).replace(os.sep, "/")
                records[rel_path] = {
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "sha256": _sha256_file(full_path),
                }
    return records


def compare_artifact_snapshots(before, after):
    """Compare two artifact snapshots and return human-readable change messages."""
    changes = []
    for rel_path, before_meta in sorted(before.items()):
        if rel_path not in after:
            changes.append(f"Deleted: {rel_path}")
            continue
        after_meta = after[rel_path]
        if after_meta != before_meta:
            diffs = [
                field
                for field in ("size", "mtime_ns", "sha256")
                if before_meta[field] != after_meta[field]
            ]
            changes.append(f"Modified: {rel_path} ({', '.join(diffs)} changed)")

    for rel_path in sorted(after):
        if rel_path not in before:
            changes.append(f"Created: {rel_path}")

    return changes


@pytest.fixture(scope="session", autouse=True)
def guard_models_and_reports():
    """Verify models/, reports/, and static/shap/ are completely unchanged during tests."""
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    before = snapshot_artifacts(project_root)

    yield

    after = snapshot_artifacts(project_root)
    changed = compare_artifact_snapshots(before, after)
    assert not changed, (
        "Tests modified protected artifact directories "
        f"({', '.join(PROTECTED_ARTIFACT_DIRS)}): {changed}"
    )


@pytest.fixture(autouse=True)
def isolate_test_paths(tmp_path, monkeypatch):
    """
    Isolate TestingConfig database, log, and metrics paths under each test's tmp_path.

    Ensures create_app('testing') never touches riskmodel.db, test_riskmodel.db,
    riskmodel.log, or reports/. Closes testing log handlers on teardown.
    """
    from config import TestingConfig

    db_path = str(tmp_path / "test_riskmodel.db")
    log_path = str(tmp_path / "riskmodel.log")
    metrics_path = str(tmp_path / "metrics.json")
    eval_report_path = str(tmp_path / "model_evaluation.txt")

    monkeypatch.setattr(TestingConfig, "DATABASE_URI", db_path)
    monkeypatch.setattr(TestingConfig, "LOG_FILE", log_path)
    monkeypatch.setattr(TestingConfig, "METRICS_PATH", metrics_path)
    monkeypatch.setattr(TestingConfig, "EVALUATION_REPORT_PATH", eval_report_path)

    root_logger = logging.getLogger()
    original_level = root_logger.level

    yield

    for handler in list(root_logger.handlers):
        if getattr(handler, "_riskmodel_testing", False):
            root_logger.removeHandler(handler)
            handler.close()
    root_logger.setLevel(original_level)


@pytest.fixture
def test_db_path(tmp_path):
    """Return an isolated per-test SQLite database path under tmp_path."""
    return str(tmp_path / "test_riskmodel.db")


@pytest.fixture
def app_factory(tmp_path):
    """Return a factory that creates testing Flask apps with isolated temp paths."""
    from app import create_app

    def _create(config_name="testing", config_overrides=None):
        defaults = {
            "DATABASE_URI": str(tmp_path / "test_riskmodel.db"),
            "LOG_FILE": str(tmp_path / "riskmodel.log"),
            "METRICS_PATH": str(tmp_path / "metrics.json"),
            "EVALUATION_REPORT_PATH": str(tmp_path / "model_evaluation.txt"),
        }
        if config_overrides:
            defaults.update(config_overrides)
        return create_app(config_name, config_overrides=defaults)

    return _create
