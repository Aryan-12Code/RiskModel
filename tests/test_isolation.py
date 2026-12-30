"""
Regression tests for test isolation, silent fixture failures, artifact guard,
logging handler hygiene, and import-time side effects.

All artifact mutation tests use tmp_path exclusively and never touch real
models/, reports/, static/shap/, application databases, or riskmodel.log.
"""
import importlib
import inspect
import logging
import os
import sys
import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


class TestDatabaseIsolation:
    """Tests 1-4: Per-test isolated temporary SQLite databases."""

    def test_independent_tests_receive_separate_temp_databases(self, tmp_path):
        """A testing app's database path must live outside the project root."""
        from app import create_app

        app = create_app('testing')
        db_path = os.path.abspath(app.config['DATABASE_URI'])
        assert db_path != os.path.abspath(os.path.join(PROJECT_ROOT, 'riskmodel.db'))
        assert db_path != os.path.abspath(os.path.join(PROJECT_ROOT, 'test_riskmodel.db'))
        assert not db_path.startswith(PROJECT_ROOT + os.sep)

    def test_user_created_in_one_db_does_not_exist_in_another(self, tmp_path):
        """Users created in one isolated testing app DB must not leak into another."""
        from app import create_app
        from auth import create_user, _get_user

        db_a = str(tmp_path / 'a.db')
        db_b = str(tmp_path / 'b.db')
        app_a = create_app('testing', config_overrides={'DATABASE_URI': db_a})
        app_b = create_app('testing', config_overrides={'DATABASE_URI': db_b})

        assert app_a.config['DATABASE_URI'] == db_a
        assert app_b.config['DATABASE_URI'] == db_b

        create_user(db_a, 'isolated_user', 'pass1234', 'analyst')
        assert _get_user(db_a, 'isolated_user') is not None
        assert _get_user(db_b, 'isolated_user') is None

    def test_predictions_logged_in_one_db_do_not_appear_in_another(self, tmp_path):
        """Predictions logged in one isolated DB must not appear in another."""
        from app import create_app
        from database import log_prediction, get_prediction_history

        db_a = str(tmp_path / 'pred_a.db')
        db_b = str(tmp_path / 'pred_b.db')
        create_app('testing', config_overrides={'DATABASE_URI': db_a})
        create_app('testing', config_overrides={'DATABASE_URI': db_b})

        log_prediction(db_a, {'age': 30}, 0.25, 'low')
        assert len(get_prediction_history(db_a)) == 1
        assert len(get_prediction_history(db_b)) == 0

    def test_db_initialization_uses_temp_path_before_create_tables(self, tmp_path, monkeypatch):
        """create_tables must be called with the configured temp DB path, not overridden afterward."""
        import app as app_module

        recorded_paths = []
        real_create_tables = app_module.create_tables

        def spy_create_tables(db_path):
            recorded_paths.append(os.path.abspath(db_path))
            return real_create_tables(db_path)

        monkeypatch.setattr(app_module, 'create_tables', spy_create_tables)

        temp_db = str(tmp_path / 'init_check.db')
        created = app_module.create_app('testing', config_overrides={'DATABASE_URI': temp_db})
        assert created.config['DATABASE_URI'] == temp_db
        assert recorded_paths == [os.path.abspath(temp_db)]


class TestNoSilentFixtureFailures:
    """Test 5: Client fixtures must not swallow create_user exceptions."""

    def test_client_fixtures_do_not_swallow_create_user_value_error(self):
        """test_api and test_security_fixes client fixtures must not have except ValueError: pass."""
        import tests.test_api as test_api
        import tests.test_security_fixes as test_security_fixes

        for mod in (test_api, test_security_fixes):
            source = inspect.getsource(mod.client)
            assert 'except ValueError' not in source, (
                f"{mod.__name__}.client still catches ValueError silently"
            )
            assert 'pass' not in source, (
                f"{mod.__name__}.client still contains a silent pass"
            )


class TestArtifactGuard:
    """Tests 6-11: Synthetic tmp_path tests for the recursive SHA-256 artifact guard."""

    def _make_synthetic_project(self, tmp_path):
        for rel in ('models', 'reports', 'static/shap'):
            d = tmp_path / rel
            d.mkdir(parents=True, exist_ok=True)
        (tmp_path / 'models' / 'model.pkl').write_bytes(b'model-bytes-1234')
        (tmp_path / 'reports' / 'metrics.json').write_text('{"accuracy": 0.9}', encoding='utf-8')
        (tmp_path / 'static' / 'shap' / 'nested').mkdir(parents=True, exist_ok=True)
        (tmp_path / 'static' / 'shap' / 'nested' / 'plot.png').write_bytes(b'PNG-DATA-ABCD')
        return tmp_path

    def test_guard_detects_added_file(self, tmp_path):
        from tests.conftest import snapshot_artifacts, compare_artifact_snapshots

        root = self._make_synthetic_project(tmp_path)
        before = snapshot_artifacts(str(root))
        (root / 'models' / 'extra.bin').write_bytes(b'new-file')
        after = snapshot_artifacts(str(root))
        changes = compare_artifact_snapshots(before, after)
        assert any('extra.bin' in c and 'Created' in c for c in changes), changes

    def test_guard_detects_deleted_file(self, tmp_path):
        from tests.conftest import snapshot_artifacts, compare_artifact_snapshots

        root = self._make_synthetic_project(tmp_path)
        before = snapshot_artifacts(str(root))
        (root / 'reports' / 'metrics.json').unlink()
        after = snapshot_artifacts(str(root))
        changes = compare_artifact_snapshots(before, after)
        assert any('metrics.json' in c and 'Deleted' in c for c in changes), changes

    def test_guard_detects_modified_file(self, tmp_path):
        from tests.conftest import snapshot_artifacts, compare_artifact_snapshots

        root = self._make_synthetic_project(tmp_path)
        before = snapshot_artifacts(str(root))
        (root / 'reports' / 'metrics.json').write_text('{"accuracy": 0.50}', encoding='utf-8')
        after = snapshot_artifacts(str(root))
        changes = compare_artifact_snapshots(before, after)
        assert any('metrics.json' in c and 'Modified' in c for c in changes), changes

    def test_guard_detects_content_change_with_same_size_and_mtime(self, tmp_path):
        from tests.conftest import snapshot_artifacts, compare_artifact_snapshots

        root = self._make_synthetic_project(tmp_path)
        target = root / 'models' / 'model.pkl'
        orig_stat = target.stat()
        before = snapshot_artifacts(str(root))

        # Same exact length (16 bytes), different content, restored timestamps
        target.write_bytes(b'model-bytes-9999')
        os.utime(target, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
        new_stat = target.stat()
        assert new_stat.st_size == orig_stat.st_size
        assert new_stat.st_mtime_ns == orig_stat.st_mtime_ns

        after = snapshot_artifacts(str(root))
        changes = compare_artifact_snapshots(before, after)
        assert any('model.pkl' in c and 'Modified' in c for c in changes), changes

    def test_guard_detects_nested_static_shap_changes(self, tmp_path):
        from tests.conftest import snapshot_artifacts, compare_artifact_snapshots

        root = self._make_synthetic_project(tmp_path)
        before = snapshot_artifacts(str(root))
        (root / 'static' / 'shap' / 'nested' / 'plot.png').write_bytes(b'CHANGED-PNG')
        after = snapshot_artifacts(str(root))
        changes = compare_artifact_snapshots(before, after)
        assert any('static/shap/nested/plot.png' in c and 'Modified' in c for c in changes), changes

    def test_guard_accepts_unchanged_temp_directories(self, tmp_path):
        from tests.conftest import snapshot_artifacts, compare_artifact_snapshots

        root = self._make_synthetic_project(tmp_path)
        before = snapshot_artifacts(str(root))
        after = snapshot_artifacts(str(root))
        assert compare_artifact_snapshots(before, after) == []


class TestLogsMetricsAndHandlers:
    """Tests 12-13: Temp log/metrics paths and no logging handler accumulation."""

    def test_testing_config_uses_temp_log_and_metrics_paths(self):
        from app import create_app

        app = create_app('testing')
        log_path = os.path.abspath(app.config['LOG_FILE'])
        metrics_path = os.path.abspath(app.config['METRICS_PATH'])
        assert log_path != os.path.abspath(os.path.join(PROJECT_ROOT, 'riskmodel.log'))
        assert not log_path.startswith(PROJECT_ROOT + os.sep)
        assert not metrics_path.startswith(PROJECT_ROOT + os.sep)

    def test_repeated_testing_app_creation_does_not_accumulate_handlers(self):
        from app import create_app

        root_logger = logging.getLogger()
        create_app('testing')
        count_after_first = len(root_logger.handlers)

        create_app('testing')
        create_app('testing')
        count_after_more = len(root_logger.handlers)

        assert count_after_more == count_after_first


class TestImportSideEffects:
    """Test 14: Importing run.py must not initialize production DB or logs."""

    def test_importing_run_get_run_config_does_not_call_create_app(self, monkeypatch):
        import app as app_module

        called = []

        def fail_create_app(*args, **kwargs):
            called.append((args, kwargs))
            raise AssertionError("create_app must not be called when importing run.py")

        monkeypatch.setattr(app_module, 'create_app', fail_create_app)
        saved_run = sys.modules.pop('run', None)
        try:
            run_mod = importlib.import_module('run')
            cfg = run_mod.get_run_config()
            assert 'host' in cfg and 'port' in cfg and 'debug' in cfg
            assert called == []
        finally:
            if saved_run is not None:
                sys.modules['run'] = saved_run
            else:
                sys.modules.pop('run', None)


class TestPreprocessorOutputIsolation:
    """Task 9b Part 1: train_model.main() must direct preprocessor.pkl to models_dir."""

    def test_train_model_main_saves_preprocessor_inside_temp_models_dir(self, tmp_path, monkeypatch):
        """Exercise real preprocessing save-path selection without writing to real models/."""
        import joblib
        import numpy as np
        import train_model
        import src.explainability
        from sklearn.dummy import DummyClassifier

        temp_models_dir = tmp_path / "models"
        temp_reports_dir = tmp_path / "reports"
        temp_shap_dir = tmp_path / "shap"
        real_models_dir = os.path.abspath(os.path.join(PROJECT_ROOT, "models"))

        dump_destinations = []

        def recording_dump(obj, filename, *args, **kwargs):
            dump_destinations.append(os.path.abspath(str(filename)))
            return None

        monkeypatch.setattr(joblib, "dump", recording_dump)

        dummy = DummyClassifier(strategy="prior").fit([[0], [1]], [0, 1])
        monkeypatch.setattr("src.model_training.train_xgboost", lambda *args, **kwargs: (dummy, 0.8, {}))
        monkeypatch.setattr("src.model_training.train_lightgbm", lambda *args, **kwargs: (dummy, 0.8, {}))
        monkeypatch.setattr("src.model_training.train_ensemble", lambda *args, **kwargs: dummy)
        monkeypatch.setattr("sklearn.model_selection.cross_val_score", lambda *args, **kwargs: np.array([0.8]))
        monkeypatch.setattr("src.model_training.save_model", lambda *args, **kwargs: None)
        monkeypatch.setattr(src.explainability, "generate_shap_plots", lambda *args, **kwargs: None)

        train_model.main(
            models_dir=str(temp_models_dir),
            reports_dir=str(temp_reports_dir),
            shap_dir=str(temp_shap_dir),
        )

        preprocessor_dumps = [p for p in dump_destinations if os.path.basename(p) == "preprocessor.pkl"]
        assert len(preprocessor_dumps) == 1, f"Expected exactly 1 preprocessor save, got {dump_destinations}"
        dest = preprocessor_dumps[0]
        assert not dest.startswith(real_models_dir + os.sep), (
            f"preprocessor.pkl would have been written to real models dir: {dest}"
        )
        assert dest == os.path.abspath(os.path.join(str(temp_models_dir), "preprocessor.pkl"))


class TestLazyRunAppCompatibility:
    """Task 9b Part 2: Verify lazy cached run.app and AttributeError handling."""

    def test_lazy_run_app_creation_caching_and_unknown_attr(self, monkeypatch, tmp_path):
        import app as app_module

        monkeypatch.setenv('FLASK_ENV', 'testing')
        created_apps = []
        real_create_app = app_module.create_app

        def spy_create_app(*args, **kwargs):
            created = real_create_app(*args, **kwargs)
            created_apps.append(created)
            return created

        monkeypatch.setattr(app_module, 'create_app', spy_create_app)
        saved_run = sys.modules.pop('run', None)
        try:
            run_mod = importlib.import_module('run')
            # 1. Importing run does not create a Flask app
            assert created_apps == []

            # 2. Importing get_run_config does not create an app or touch DB/logs
            from run import get_run_config
            cfg = get_run_config()
            assert 'host' in cfg and 'port' in cfg and 'debug' in cfg
            assert created_apps == []

            # 3. Accessing run.app creates a Flask app exactly once
            first_app = run_mod.app
            assert len(created_apps) == 1

            # 4. Repeated access returns the same instance
            second_app = run_mod.app
            assert second_app is first_app
            assert len(created_apps) == 1

            # 5. from run import app returns the same instance
            from run import app as imported_app
            assert imported_app is first_app
            assert len(created_apps) == 1

            # 6. Unknown attributes raise AttributeError
            with pytest.raises(AttributeError):
                getattr(run_mod, 'nonexistent_attribute_xyz')
        finally:
            if saved_run is not None:
                sys.modules['run'] = saved_run
            else:
                sys.modules.pop('run', None)


class TestLoggingIsolationTeardown:
    """Task 9b Part 3: Verify logging handlers, root level restoration, and caplog."""

    def test_preserves_pytest_handlers_and_caplog_error(self, caplog):
        from app import create_app

        root_logger = logging.getLogger()
        non_testing_handlers_before = [
            h for h in root_logger.handlers if not getattr(h, '_riskmodel_testing', False)
        ]

        app = create_app('testing')
        testing_handlers = [
            h for h in root_logger.handlers if getattr(h, '_riskmodel_testing', False)
        ]
        assert len(testing_handlers) == 1

        # Existing pytest handlers must still be present
        for h in non_testing_handlers_before:
            assert h in root_logger.handlers

        # caplog must still capture ERROR logs
        with caplog.at_level(logging.ERROR, logger='api.routes'):
            logging.getLogger('api.routes').error('task9b-error-check')
        assert any(
            r.levelno == logging.ERROR and 'task9b-error-check' in r.getMessage()
            for r in caplog.records
        )

        # Handler must close on repeated create_app('testing')
        first_handler = testing_handlers[0]
        create_app('testing')
        assert first_handler.stream is None or first_handler.stream.closed
        assert len([
            h for h in root_logger.handlers if getattr(h, '_riskmodel_testing', False)
        ]) == 1
        assert app is not None

    def test_root_logger_level_restored_after_teardown(self, tmp_path, monkeypatch):
        """isolate_test_paths teardown must restore root logger level after create_app('testing')."""
        from tests.conftest import isolate_test_paths
        from app import create_app

        root_logger = logging.getLogger()
        original_level = root_logger.level
        target_level = logging.CRITICAL if original_level != logging.CRITICAL else logging.WARNING
        root_logger.setLevel(target_level)
        try:
            gen = isolate_test_paths.__wrapped__(tmp_path, monkeypatch)
            next(gen)
            create_app('testing')
            assert root_logger.level == logging.DEBUG
            with pytest.raises(StopIteration):
                next(gen)
            assert root_logger.level == target_level
        finally:
            root_logger.setLevel(original_level)
